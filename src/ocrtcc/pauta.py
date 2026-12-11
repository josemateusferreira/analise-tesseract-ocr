"""Detecção das linhas da pauta do caderno e recorte em faixas."""

from typing import NamedTuple

import cv2
import numpy as np

MIN_LINHAS = 3  # abaixo disso a segmentação `pauta` volta para `psm6`


class Faixa(NamedTuple):
    y0: int
    y1: int
    imagem: np.ndarray  # img[y0:y1]


def _impar(n: float) -> int:
    n = max(3, int(round(n)))
    return n if n % 2 else n + 1


def _mascara_horizontal(img_cinza: np.ndarray) -> np.ndarray:
    """Traços horizontais longos (pauta): tinta por limiar adaptativo + abertura horizontal."""
    h, w = img_cinza.shape
    tinta = cv2.adaptiveThreshold(
        img_cinza, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, _impar(h / 40), 10
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(2, w // 40), 1))
    return cv2.morphologyEx(tinta, cv2.MORPH_OPEN, kernel)


def _angulo(mascara: np.ndarray) -> float:
    """Ângulo médio (graus, y para baixo) dos segmentos da pauta, via Hough, ponderado pelo
    comprimento. Positivo = a linha desce para a direita."""
    w = mascara.shape[1]
    seg = cv2.HoughLinesP(
        mascara, 1, np.pi / 180, threshold=w // 4, minLineLength=w // 4, maxLineGap=w // 50
    )
    if seg is None:
        return 0.0
    x1, y1, x2, y2 = seg[:, 0, :].T.astype(float)
    ang = np.degrees(np.arctan2(y2 - y1, x2 - x1))
    comp = np.hypot(x2 - x1, y2 - y1)
    ok = np.abs(ang) < 10
    if not ok.any():
        return 0.0
    return float(np.average(ang[ok], weights=comp[ok]))


def _girar(img: np.ndarray, angulo: float, fundo: int) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angulo, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=fundo)


def inclinacao(img_cinza: np.ndarray) -> float:
    """Inclinação da pauta em graus; girar a imagem desse ângulo (OpenCV, anti-horário)
    deixa as linhas horizontais."""
    return _angulo(_mascara_horizontal(img_cinza))


def detectar_linhas(img_cinza: np.ndarray) -> list[int]:
    """Altura (y na coluna central) de cada linha da pauta, de cima para baixo.

    Morfologia horizontal → correção da inclinação da máscara → projeção horizontal
    suavizada (a folha curva espalha cada linha por algumas linhas de pixel) → máximos
    locais → supressão de picos a menos de 0,5× o espaçamento mediano. Devolve `[]` com
    < 3 linhas.
    """
    mascara = _mascara_horizontal(img_cinza)
    mascara = _girar(mascara, _angulo(mascara), 0)
    w = mascara.shape[1]
    # Só a faixa central (1/4 da largura): a folha curva inclina as linhas de modo diferente
    # em cada região, e uma projeção da largura toda espalha cada linha por dezenas de px.
    centro = mascara[:, 3 * w // 8 : 5 * w // 8] > 0
    perfil = centro.sum(axis=1, dtype=np.float64)
    # Conta só a borda de cima de cada traço: uma faixa grossa (sombra, borda da folha)
    # pesa o mesmo que uma linha fina da pauta, por coluna.
    borda = centro.copy()
    borda[1:] &= ~centro[:-1]
    r = max(1, len(perfil) // 300)  # janela ~ H/150, bem menor que o espaçamento (~H/35)
    suave = np.convolve(borda.sum(axis=1, dtype=np.float64), np.ones(2 * r + 1), mode="same")
    if suave.max() == 0:
        return []
    picos = []  # (y, força)
    for y in np.flatnonzero(suave >= 0.25 * suave.max()):
        ini, fim = max(0, y - r), min(len(suave), y + r + 1)
        if suave[y] == suave[ini:fim].max() and (y == ini or suave[y - 1] < suave[y]):
            pesos = perfil[ini:fim]
            picos.append((float(np.average(np.arange(ini, fim), weights=pesos)), suave[y]))
    if len(picos) < MIN_LINHAS:
        return []
    mediana = float(np.median(np.diff([p[0] for p in picos])))
    mantidos: list[tuple[float, float]] = []
    for pico in sorted(picos, key=lambda p: -p[1]):
        if all(abs(pico[0] - m[0]) >= 0.5 * mediana for m in mantidos):
            mantidos.append(pico)
    linhas = sorted(int(round(p[0])) for p in mantidos)
    if len(linhas) < MIN_LINHAS:
        return []
    # A pauta é equidistante: um vão de k espaçamentos (linha coberta pela escrita no
    # centro) recebe k-1 linhas interpoladas.
    mediana = float(np.median(np.diff(linhas)))
    completas = [linhas[0]]
    for b in linhas[1:]:
        a = completas[-1]
        k = int(round((b - a) / mediana))
        completas += [int(round(a + i * (b - a) / k)) for i in range(1, k)]
        completas.append(b)
    return completas


def faixas(img: np.ndarray, linhas: list[int], margem: float = 0.35) -> list[Faixa]:
    """Uma faixa por linha do caderno (entre duas linhas consecutivas da pauta), com
    `margem` × espaçamento mediano para cima e para baixo, cortada nas bordas."""
    if len(linhas) < 2:
        return []
    extra = margem * float(np.median(np.diff(linhas)))
    h = img.shape[0]
    resultado = []
    for a, b in zip(linhas, linhas[1:]):
        y0, y1 = max(0, int(round(a - extra))), min(h, int(round(b + extra)))
        resultado.append(Faixa(y0, y1, img[y0:y1]))
    return resultado
