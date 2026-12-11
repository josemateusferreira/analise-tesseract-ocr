"""Preparação das entradas: imagens, manifesto e modelos."""

import csv
import hashlib
import importlib.metadata
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import astuple, dataclass, fields
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

from ocrtcc.catalogo import ATIVIDADES, MODELOS, PaginaId


class EntradaInvalida(Exception):
    """PDF ausente, com nº de páginas errado ou com página sem exatamente 1 imagem."""


class ModeloInvalido(Exception):
    """`por.traineddata` ausente ou com SHA-256 diferente do fixado no catálogo."""


@dataclass(frozen=True)
class RegistroManifesto:
    atividade: str
    pagina: int
    arquivo_pdf: str
    arquivo_imagem: str
    largura: int
    altura: int
    sha256: str


def _executar(args: list[str]) -> str:
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def _contar_paginas(pdf: Path) -> int:
    return int(re.search(r"^Pages:\s+(\d+)", _executar(["pdfinfo", str(pdf)]), re.M).group(1))


def mapear_imagens(saida_list: str, pdf: str, n_paginas: int) -> dict[int, int]:
    """Lê a saída de `pdfimages -list` e devolve {página: nº da imagem}.

    Usa a coluna `page` (não a ordem dos arquivos) e exige 1 imagem por página.
    """
    por_pagina: dict[int, list[int]] = defaultdict(list)
    for linha in saida_list.splitlines()[2:]:  # cabeçalho + linha de traços
        col = linha.split()
        if len(col) >= 3 and col[2] == "image":
            por_pagina[int(col[0])].append(int(col[1]))
    for pagina in range(1, n_paginas + 1):
        qtd = len(por_pagina[pagina])
        if qtd != 1:
            raise EntradaInvalida(
                f"{pdf}: página {pagina} tem {qtd} imagens embutidas (esperada 1)"
            )
    return {pagina: por_pagina[pagina][0] for pagina in range(1, n_paginas + 1)}


def extrair_imagens(dir_pdfs: Path, dir_saida: Path) -> list[RegistroManifesto]:
    """Extrai sem perda a foto de cada página para `<dir_saida>/imagens/<slug>/pNN.jpg`
    e grava `<dir_saida>/manifesto.csv`. Valida todos os PDFs antes de extrair."""
    mapas = {}
    for a in ATIVIDADES:
        pdf = dir_pdfs / a.pdf
        if not pdf.is_file():
            raise EntradaInvalida(
                f"PDF ausente: {pdf} (esperadas {a.paginas} páginas, encontradas 0)"
            )
        encontradas = _contar_paginas(pdf)
        if encontradas != a.paginas:
            raise EntradaInvalida(
                f"{pdf}: esperadas {a.paginas} páginas, encontradas {encontradas}"
            )
        mapas[a.slug] = mapear_imagens(
            _executar(["pdfimages", "-list", str(pdf)]), a.pdf, a.paginas
        )

    registros = []
    for a in ATIVIDADES:
        pdf = dir_pdfs / a.pdf
        destino = dir_saida / "imagens" / a.slug
        destino.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            _executar(["pdfimages", "-j", str(pdf), str(Path(tmp) / "img")])
            for pagina, num in mapas[a.slug].items():
                imagem = destino / f"p{pagina:02d}.jpg"
                shutil.copyfile(Path(tmp) / f"img-{num:03d}.jpg", imagem)
                with Image.open(imagem) as im:
                    largura, altura = im.size
                registros.append(
                    RegistroManifesto(
                        atividade=a.slug,
                        pagina=pagina,
                        arquivo_pdf=f"{dir_pdfs.name}/{a.pdf}",
                        arquivo_imagem=imagem.relative_to(dir_saida.parent).as_posix(),
                        largura=largura,
                        altura=altura,
                        sha256=hashlib.sha256(imagem.read_bytes()).hexdigest(),
                    )
                )

    with open(dir_saida / "manifesto.csv", "w", encoding="utf-8", newline="") as f:
        escritor = csv.writer(f)
        escritor.writerow([c.name for c in fields(RegistroManifesto)])
        escritor.writerows(astuple(r) for r in registros)
    return registros


def _sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def baixar_modelos(dir_tessdata: Path, force: bool = False) -> None:
    """Baixa `por.traineddata` de cada modelo, no commit fixado, para
    `<dir_tessdata>/<modelo>/` e confere o SHA-256. Pula os que já estão corretos."""
    for nome, modelo in MODELOS.items():
        destino = dir_tessdata / nome / "por.traineddata"
        if not force and destino.is_file() and _sha256(destino) == modelo.sha256:
            continue
        destino.parent.mkdir(parents=True, exist_ok=True)
        parcial = destino.with_suffix(".part")
        h = hashlib.sha256()
        with urlopen(modelo.url, timeout=120) as resposta, open(parcial, "wb") as f:
            for bloco in iter(lambda: resposta.read(1 << 20), b""):
                h.update(bloco)
                f.write(bloco)
        if h.hexdigest() != modelo.sha256:
            parcial.unlink()
            raise ModeloInvalido(
                f"Modelo {nome}: SHA-256 baixado {h.hexdigest()} difere do esperado "
                f"{modelo.sha256} ({modelo.url})"
            )
        parcial.replace(destino)


def verificar_modelos(dir_tessdata: Path) -> None:
    """Aborta com `ModeloInvalido` se algum modelo faltar ou tiver o hash errado."""
    for nome, modelo in MODELOS.items():
        caminho = dir_tessdata / nome / "por.traineddata"
        encontrado = _sha256(caminho) if caminho.is_file() else "arquivo ausente"
        if encontrado != modelo.sha256:
            raise ModeloInvalido(
                f"Modelo {nome} ({caminho}): esperado SHA-256 {modelo.sha256}, "
                f"encontrado {encontrado}. Rode `python -m ocrtcc modelos --force`."
            )


def _numero(valor: str) -> int | float:
    try:
        return int(valor)
    except ValueError:
        return float(valor)


def analisar_rede(saida: str) -> dict:
    """Interpreta a saída de `combine_tessdata -l`: VGSL, hiperparâmetros de treino
    gravados no modelo e a taxa de aprendizado de cada camada."""
    lstm = re.search(r"^LSTM: network=(\[[^\]]*\]), (.*)$", saida, re.M)
    rede: dict = {"rede": lstm.group(1)}
    for chave, valor in re.findall(r"(\w+)=([^,\s]+)", lstm.group(2)):
        rede[chave] = _numero(valor)
    camadas = re.search(r"^Layer Learning Rates: (.*)$", saida, re.M).group(1)
    rede["lr_por_camada"] = {}
    for item in camadas.split(", "):
        camada, valor = item.rsplit("=", 1)
        rede["lr_por_camada"][camada.lstrip(":")] = float(valor)
    return rede


def _combine_tessdata() -> str:
    return shutil.which("combine_tessdata") or str(
        Path(shutil.which("tesseract")).parent / "combine_tessdata.exe"
    )


def registrar_ambiente(caminho: Path, dir_tessdata: Path) -> dict:
    """Grava em `caminho` (JSON) as versões do Tesseract, do Python e das bibliotecas,
    e a origem, o hash e a rede VGSL de cada modelo."""
    import cv2  # import tardio: OpenCV é pesado e só é preciso aqui

    verificar_modelos(dir_tessdata)
    saida_version = _executar(["tesseract", "--version"])
    ambiente = {
        "tesseract": {
            "versao": re.search(r"tesseract v?(\S+)", saida_version).group(1),
            "saida_version": saida_version,
        },
        "python": sys.version,
        "bibliotecas": {
            "pytesseract": importlib.metadata.version("pytesseract"),
            "opencv": cv2.__version__,
            "numpy": importlib.metadata.version("numpy"),
            "Pillow": importlib.metadata.version("Pillow"),
            "pandas": importlib.metadata.version("pandas"),
        },
        "modelos": {},
    }
    for nome, modelo in MODELOS.items():
        arquivo = dir_tessdata / nome / "por.traineddata"
        ambiente["modelos"][nome] = {
            "repo": modelo.repo,
            "commit": modelo.commit,
            "url": modelo.url,
            "sha256": _sha256(arquivo),
            "rede": analisar_rede(_executar([_combine_tessdata(), "-l", str(arquivo)])),
        }
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps(ambiente, ensure_ascii=False, indent=2), encoding="utf-8")
    return ambiente


def previa_mascaras(
    caminho_regioes: Path, dir_imagens: Path, dir_saida: Path, paginas: list[PaginaId]
) -> list[Path]:
    """Desenha as regiões excluídas em vermelho (com o motivo) sobre cada foto, para o aluno
    conferir que nenhuma caixa cobre texto manuscrito. Grava
    `<dir_saida>/<slug>_pNN.jpg` e devolve os caminhos."""
    import cv2

    from ocrtcc.preprocess import carregar_mascara

    dir_saida = Path(dir_saida)
    dir_saida.mkdir(parents=True, exist_ok=True)
    saidas = []
    for pagina in paginas:
        caixas = carregar_mascara(caminho_regioes, pagina)
        img = cv2.imread(str(Path(dir_imagens) / pagina.atividade / f"p{pagina.numero:02d}.jpg"))
        h, w = img.shape[:2]
        camada = img.copy()
        for c in caixas:
            p0 = (round(c.x0 * w), round(c.y0 * h))
            p1 = (round(c.x1 * w), round(c.y1 * h))
            cv2.rectangle(camada, p0, p1, (0, 0, 255), thickness=-1)
        img = cv2.addWeighted(camada, 0.6, img, 0.4, 0)
        for c in caixas:
            x, y = round(c.x0 * w) + 10, round(c.y0 * h) + max(30, h // 60)
            cv2.putText(
                img,
                c.motivo,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.4, w / 2500),
                (255, 255, 255),
                max(1, w // 1500),
                cv2.LINE_AA,
            )
        destino = dir_saida / f"{pagina.atividade}_p{pagina.numero:02d}.jpg"
        cv2.imwrite(str(destino), img)
        saidas.append(destino)
    return saidas
