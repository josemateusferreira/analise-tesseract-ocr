"""Pré-processamento `none`/`bin`/`full`, escala e máscara."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

import cv2
import numpy as np
import pytesseract

from ocrtcc import pauta
from ocrtcc.catalogo import PaginaId

Modo = Literal["none", "bin", "full"]
DPI_ORIGINAL = 392  # resolução embutida nas fotos dos PDFs
C_ADAPTATIVO = 15
CANAIS = "BGR"  # ordem do OpenCV


class Caixa(NamedTuple):
    """Região excluída, em coordenadas normalizadas (0–1) da imagem original."""

    x0: float
    y0: float
    x1: float
    y1: float
    motivo: str = ""


class MascaraAusente(Exception):
    """`regioes_excluidas.json` ausente ou sem a chave da página pedida."""


@dataclass
class ImagemProcessada:
    imagem: np.ndarray  # entrada do Tesseract
    cinza: np.ndarray  # mesma geometria, ainda com a pauta (para detectar as linhas)
    meta: dict


def carregar_mascara(caminho: Path, pagina: PaginaId) -> list[Caixa]:
    """Caixas da página `"<slug>/pNN"` em `regioes_excluidas.json`."""
    chave = f"{pagina.atividade}/p{pagina.numero:02d}"
    if not Path(caminho).is_file():
        raise MascaraAusente(f"{caminho} não existe; a máscara de {chave} é necessária")
    regioes = json.loads(Path(caminho).read_text(encoding="utf-8"))
    if chave not in regioes:
        raise MascaraAusente(f"{caminho} não tem a chave {chave}")
    return [Caixa(r["x0"], r["y0"], r["x1"], r["y1"], r.get("motivo", "")) for r in regioes[chave]]


def _mascarar(img: np.ndarray, caixas: list[Caixa]) -> np.ndarray:
    img = img.copy()
    h, w = img.shape[:2]
    for c in caixas:
        img[round(c.y0 * h) : round(c.y1 * h), round(c.x0 * w) : round(c.x1 * w)] = 255
    return img


def _canal_contraste(img: np.ndarray) -> int:
    """Canal com maior separação tinta/papel (diferença das médias das classes de Otsu),
    medida no centro da página para não pesar a mesa e a espiral."""
    h, w = img.shape[:2]
    centro = img[h // 5 : 4 * h // 5, w // 5 : 4 * w // 5]
    separacao = []
    for i in range(3):
        canal = centro[:, :, i]
        t, _ = cv2.threshold(canal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        escuro, claro = canal[canal <= t], canal[canal > t]
        separacao.append(claro.mean() - escuro.mean() if escuro.size and claro.size else 0.0)
    return int(np.argmax(separacao))


def _bloco(cinza: np.ndarray) -> int:
    """Bloco da binarização adaptativa: ~1,5× a altura da letra, estimada como metade do
    espaçamento da pauta (ou H/35 sem pauta detectada); sempre ímpar."""
    linhas = pauta.detectar_linhas(cinza)
    espacamento = float(np.median(np.diff(linhas))) if linhas else cinza.shape[0] / 35
    return pauta._impar(1.5 * 0.5 * espacamento)


def _binarizar(cinza: np.ndarray, bloco: int) -> np.ndarray:
    return cv2.adaptiveThreshold(
        cinza, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, bloco, C_ADAPTATIVO
    )


def _tinta_e_pauta(cinza: np.ndarray, bloco: int) -> tuple[np.ndarray, np.ndarray]:
    """Máscara de tinta e, dentro dela, os pixels da pauta (abertura horizontal com kernel
    de 1/8 da largura). A tinta é engrossada na vertical antes da abertura para que as
    linhas levemente inclinadas pela curvatura da folha formem corridas longas."""
    h, w = cinza.shape
    tinta = 255 - _binarizar(cinza, bloco)
    grossa = cv2.dilate(tinta, np.ones((pauta._impar(h / 450), 1), np.uint8))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(2, w // 8), 1))
    linhas = cv2.morphologyEx(grossa, cv2.MORPH_OPEN, kernel)
    linhas &= cv2.dilate(tinta, np.ones((3, 3), np.uint8))  # traço da pauta + 1 px de borda
    return tinta, linhas


def _osd(cinza: np.ndarray, dpi: int) -> dict:
    """OSD do Tesseract (`--psm 0`) com o `osd.traineddata` do sistema."""
    try:
        r = pytesseract.image_to_osd(
            cinza, config=f"--psm 0 --dpi {dpi}", output_type=pytesseract.Output.DICT, timeout=60
        )
        return {"rotacao": int(r["rotate"]), "confianca": float(r["orientation_conf"])}
    except (pytesseract.TesseractError, RuntimeError) as erro:
        return {"erro": str(erro).strip()}


def _orientacao_pauta(cinza: np.ndarray, bloco: int) -> int:
    """0 se a escrita se apoia na linha de baixo de cada vão da pauta (página em pé), 180 se
    pende da linha de cima (de cabeça para baixo). Sem pauta detectada, 0."""
    linhas = pauta.detectar_linhas(cinza)
    if not linhas:
        return 0
    tinta, linhas_pauta = _tinta_e_pauta(cinza, bloco)
    tinta[linhas_pauta > 0] = 0
    perfil = tinta.sum(axis=1, dtype=np.float64)
    cima = baixo = 0.0
    for a, b in zip(linhas, linhas[1:]):
        meio = (a + b) // 2
        cima += perfil[a:meio].sum()
        baixo += perfil[meio:b].sum()
    return 180 if baixo < cima else 0


def corrigir_inclinacao(cinza: np.ndarray) -> tuple[np.ndarray, float]:
    """Gira a imagem pelo ângulo médio da pauta (Hough); devolve a imagem e o ângulo."""
    angulo = pauta.inclinacao(cinza)
    return pauta._girar(cinza, angulo, 255), angulo


def _full(img: np.ndarray, dpi: int) -> tuple[dict[str, np.ndarray], dict]:
    canal = _canal_contraste(img)
    cinza = img[:, :, canal]
    bloco = _bloco(cinza)
    osd = _osd(cinza, dpi)
    # A rotação aplicada vem da posição da escrita em relação à pauta (caso da foto
    # girada); o OSD só é registrado no meta, para comparação: nas fotos em pé ele indica
    # 180° na maioria delas, e aplicá-lo viraria as páginas.
    rotacao = _orientacao_pauta(cinza, bloco)
    girada = cv2.rotate(cinza, cv2.ROTATE_180) if rotacao == 180 else cinza
    endireitada, inclinacao = corrigir_inclinacao(girada)
    _, linhas_pauta = _tinta_e_pauta(endireitada, bloco)
    sem_pauta = endireitada.copy()
    sem_pauta[linhas_pauta > 0] = 255
    etapas = {
        "cinza": cinza,
        "rotacao": girada,
        "deskew": endireitada,
        "sem_pauta": sem_pauta,
        "binarizada": _binarizar(sem_pauta, bloco),
    }
    meta = {
        "canal": CANAIS[canal],
        "bloco": bloco,
        "rotacao": rotacao,
        "osd_rotacao": osd.get("rotacao"),
        "osd_confianca": osd.get("confianca"),
        "osd_erro": osd.get("erro"),
        "inclinacao": round(inclinacao, 3),
    }
    return etapas, meta


def etapas_full(img: np.ndarray, dpi: int = DPI_ORIGINAL) -> dict[str, np.ndarray]:
    """Imagens intermediárias do modo `full`, em ordem."""
    return _full(img, dpi)[0]


def aplicar(
    img: np.ndarray, modo: Modo, escala: float, mascara: list[Caixa] | None
) -> ImagemProcessada:
    """Escala → máscara (caixas normalizadas pintadas de branco) → modo.

    `none` devolve a foto colorida; `bin`, cinza + binarização adaptativa gaussiana;
    `full`, cinza → rotação → deskew → remoção da pauta → binarização.
    """
    if escala != 1.0:
        h, w = img.shape[:2]
        img = cv2.resize(img, (round(w * escala), round(h * escala)), interpolation=cv2.INTER_AREA)
    if mascara:
        img = _mascarar(img, mascara)
    meta: dict = {"modo": modo, "escala": escala}
    if modo == "full":
        etapas, extra = _full(img, round(DPI_ORIGINAL * escala))
        return ImagemProcessada(etapas["binarizada"], etapas["deskew"], {**meta, **extra})
    canal = _canal_contraste(img)
    cinza = img[:, :, canal]
    meta["canal"] = CANAIS[canal]
    if modo == "none":
        return ImagemProcessada(img, cinza, meta)
    if modo == "bin":
        meta["bloco"] = _bloco(cinza)
        return ImagemProcessada(_binarizar(cinza, meta["bloco"]), cinza, meta)
    raise ValueError(f"modo de pré-processamento desconhecido: {modo}")
