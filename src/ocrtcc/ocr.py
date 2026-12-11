"""Execução do Tesseract por configuração nomeada."""

import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ocrtcc import pauta, preprocess
from ocrtcc.catalogo import MODELOS, PaginaId
from ocrtcc.preparar import EntradaInvalida, verificar_modelos
from ocrtcc.preprocess import DPI_ORIGINAL

TIMEOUT = 300  # segundos por página
COLUNAS_TSV = [
    "level", "page_num", "block_num", "par_num", "line_num", "word_num",
    "left", "top", "width", "height", "conf", "text",
]  # fmt: skip

SEGMENTACOES = ("psm3", "psm4", "psm6", "pauta")
PRES = ("none", "bin", "full")


@dataclass(frozen=True)
class ConfigOCR:
    modelo: str  # best | fast | standard
    oem: int  # 0 (motor legado, só no standard) | 1 (LSTM)
    segmentacao: str  # psm3 | psm4 | psm6 | pauta (faixas da pauta + --psm 7)
    pre: str  # none | bin | full
    escala: float

    def __post_init__(self):
        if self.modelo not in MODELOS:
            raise ValueError(f"modelo desconhecido: {self.modelo}")
        if self.oem not in (0, 1):
            raise ValueError(f"oem inválido: {self.oem}")
        if self.oem == 0 and self.modelo != "standard":
            raise ValueError(f"oem 0 (legado) só existe no modelo standard, não em {self.modelo}")
        if self.segmentacao not in SEGMENTACOES:
            raise ValueError(f"segmentação desconhecida: {self.segmentacao}")
        if self.pre not in PRES:
            raise ValueError(f"pré-processamento desconhecido: {self.pre}")
        if not self.escala > 0:
            raise ValueError(f"escala inválida: {self.escala}")

    @classmethod
    def de_nome(cls, nome: str) -> "ConfigOCR":
        """Inverso de `nome` (ex.: `standard-oem1-psm3-pre_none-x1.0`)."""
        m = re.fullmatch(r"(\w+)-oem(\d)-(\w+)-pre_(\w+)-x([\d.]+)", nome)
        if not m:
            raise ValueError(f"nome de configuração inválido: {nome}")
        cfg = cls(m[1], int(m[2]), m[3], m[4], float(m[5]))
        if cfg.nome != nome:
            raise ValueError(f"nome de configuração inválido: {nome} (forma canônica: {cfg.nome})")
        return cfg

    @property
    def nome(self) -> str:
        return f"{self.modelo}-oem{self.oem}-{self.segmentacao}-pre_{self.pre}-x{self.escala}"

    @property
    def psm(self) -> int:
        return 7 if self.segmentacao == "pauta" else int(self.segmentacao[3:])

    @property
    def dpi(self) -> int:
        return round(DPI_ORIGINAL * self.escala)

    def args_tesseract(self, dir_tessdata: Path) -> list[str]:
        """Argumentos do `tesseract` depois de `entrada saida`."""
        return [
            "--tessdata-dir", str(Path(dir_tessdata) / self.modelo),
            "-l", "por",
            "--oem", str(self.oem),
            "--psm", str(self.psm),
            "--dpi", str(self.dpi),
            "-c", "preserve_interword_spaces=1",
            # saídas por variável: o `--tessdata-dir` do projeto não tem `configs/txt|tsv`
            "-c", "tessedit_create_txt=1",
            "-c", "tessedit_create_tsv=1",
        ]  # fmt: skip

    def comando_cli(self, entrada: str, saida: str) -> str:
        """Linha `tesseract` equivalente, a partir da raiz do projeto (gera .txt e .tsv)."""
        args = self.args_tesseract(Path("tessdata"))
        args[1] = f"tessdata/{self.modelo}"
        return " ".join(["tesseract", entrada, saida, *args])


@dataclass
class ResultadoOCR:
    pagina: PaginaId
    cfg: ConfigOCR
    mascarado: bool
    texto: str
    palavras: pd.DataFrame  # TSV do Tesseract, em pixels da imagem pré-processada
    segundos: float
    erro: str | None
    meta: dict = field(default_factory=dict)


def _tesseract(img: np.ndarray, args: list[str], timeout: float) -> tuple[str, str]:
    """`tesseract entrada saida <args>`; devolve (texto, TSV).

    O reconhecimento chama o binário direto, com a mesma lista de argumentos do
    `comando_cli` gravado no config.json, porque o pytesseract não gera txt e TSV numa chamada só com `config`, e no Windows
    quebra o `config` com shlex não-POSIX (caminhos com espaço). O OSD usa o pytesseract.
    """
    with tempfile.TemporaryDirectory(prefix="ocrtcc_") as d:
        entrada, saida = Path(d) / "entrada.png", Path(d) / "saida"
        entrada.write_bytes(cv2.imencode(".png", img)[1].tobytes())
        r = subprocess.run(
            ["tesseract", str(entrada), str(saida), *args],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )  # fmt: skip
        if r.returncode != 0:
            raise RuntimeError(f"tesseract saiu com código {r.returncode}: {r.stderr.strip()}")
        return (
            saida.with_suffix(".txt").read_text(encoding="utf-8"),
            saida.with_suffix(".tsv").read_text(encoding="utf-8"),
        )


def _ler_tsv(tsv: str) -> pd.DataFrame:
    if not tsv.strip():
        return pd.DataFrame(columns=COLUNAS_TSV)
    return pd.read_csv(
        io.StringIO(tsv), sep="\t", quoting=3, dtype={"text": str}, keep_default_na=False
    )


def _sha256(dados: bytes) -> str:
    return hashlib.sha256(dados).hexdigest()


def _reconhecer(
    proc: preprocess.ImagemProcessada, cfg: ConfigOCR, dir_tessdata: Path
) -> tuple[str, pd.DataFrame, dict]:
    """Segmenta (página inteira ou faixas da pauta) e reconhece, com prazo total de 300 s."""
    prazo = time.monotonic() + TIMEOUT
    args = cfg.args_tesseract(dir_tessdata)
    linhas = pauta.detectar_linhas(proc.cinza) if cfg.segmentacao == "pauta" else []
    if cfg.segmentacao != "pauta" or not linhas:
        fallback = cfg.segmentacao == "pauta"
        if fallback:
            args[args.index("--psm") + 1] = "6"
        texto, tsv = _tesseract(proc.imagem, args, TIMEOUT)
        return texto, _ler_tsv(tsv), {"fallback": fallback, "n_faixas": None}
    textos, tabelas = [], []
    for i, faixa in enumerate(pauta.faixas(proc.imagem, linhas)):
        restante = prazo - time.monotonic()
        if restante <= 0:
            raise subprocess.TimeoutExpired(["tesseract"], TIMEOUT)
        texto, tsv = _tesseract(faixa.imagem, args, restante)
        textos.append(" ".join(texto.split()))  # uma linha por faixa
        df = _ler_tsv(tsv)
        df["top"] = df["top"].astype(int) + faixa.y0
        df["block_num"] = i + 1
        tabelas.append(df)
    palavras = pd.concat(tabelas, ignore_index=True)
    return "\n".join(textos), palavras, {"fallback": False, "n_faixas": len(textos)}


def _gravar_config(dir_cfg: Path, cfg: ConfigOCR) -> None:
    dir_cfg.mkdir(parents=True, exist_ok=True)
    dados = {
        "nome": cfg.nome,
        **asdict(cfg),
        "psm": cfg.psm,
        "lingua": "por",
        "dpi": cfg.dpi,
        "tessdata_dir": f"tessdata/{cfg.modelo}",
        "comando_cli": cfg.comando_cli("<imagem>", "<saida>"),
    }
    if cfg.segmentacao == "pauta":
        dados["observacao"] = "comando aplicado a cada faixa da pauta; < 3 linhas → --psm 6"
    (dir_cfg / "config.json").write_text(
        json.dumps(dados, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def executar(
    pagina: PaginaId,
    cfg: ConfigOCR,
    mascarar: bool,
    force: bool = False,
    raiz: Path | None = None,
) -> ResultadoOCR:
    """OCR de uma página com cache por SHA-256. Falha ou timeout do Tesseract vira
    `erro` + linha em `erros.log`, sem exceção."""
    raiz = Path.cwd() if raiz is None else Path(raiz)
    foto = raiz / "dados" / "imagens" / pagina.atividade / f"p{pagina.numero:02d}.jpg"
    if not foto.is_file():
        raise EntradaInvalida(f"{foto} não existe; rode `python -m ocrtcc preparar`")
    caixas = (
        preprocess.carregar_mascara(raiz / "dados" / "regioes_excluidas.json", pagina)
        if mascarar
        else None
    )
    dados = foto.read_bytes()
    chave = {
        "sha256_imagem": _sha256(dados),
        "config": cfg.nome,
        "mascarado": mascarar,
        "sha256_regioes": _sha256(json.dumps([c._asdict() for c in caixas]).encode())
        if caixas is not None
        else None,
    }
    dir_cfg = raiz / "saidas" / "ocr" / cfg.nome
    base = dir_cfg / ("mascara" if mascarar else "sem_mascara") / pagina.atividade
    base = base / f"p{pagina.numero:02d}"
    txt, tsv, arq_meta = (base.with_name(base.name + ext) for ext in (".txt", ".tsv", ".meta.json"))

    if not force and arq_meta.is_file() and txt.is_file() and tsv.is_file():
        meta = json.loads(arq_meta.read_text(encoding="utf-8"))
        if meta.get("chave") == chave and meta.get("erro") is None:
            return ResultadoOCR(
                pagina, cfg, mascarar, txt.read_text(encoding="utf-8"),
                _ler_tsv(tsv.read_text(encoding="utf-8")), meta["segundos"], None, meta,
            )  # fmt: skip

    verificar_modelos(raiz / "tessdata")
    _gravar_config(dir_cfg, cfg)
    base.parent.mkdir(parents=True, exist_ok=True)
    inicio = time.perf_counter()
    meta: dict = {"chave": chave, "dpi": cfg.dpi, "psm": cfg.psm}
    texto, palavras, erro = "", pd.DataFrame(columns=COLUNAS_TSV), None
    try:
        img = cv2.imdecode(np.frombuffer(dados, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"imagem ilegível: {foto}")
        proc = preprocess.aplicar(img, cfg.pre, cfg.escala, caixas)
        meta.update(proc.meta, altura=proc.imagem.shape[0], largura=proc.imagem.shape[1])
        texto, palavras, extra = _reconhecer(proc, cfg, raiz / "tessdata")
        meta.update(extra)
        if extra["fallback"]:
            meta["psm"] = 6
    except subprocess.TimeoutExpired:
        erro = f"timeout: o Tesseract passou de {TIMEOUT} s"
    except (RuntimeError, OSError, cv2.error) as e:
        erro = str(e)
    segundos = round(time.perf_counter() - inicio, 3)
    meta.update(segundos=segundos, erro=erro)
    if erro is None:
        txt.write_text(texto, encoding="utf-8", newline="")
        palavras.to_csv(tsv, sep="\t", index=False, quoting=3)
    else:
        with open(dir_cfg / "erros.log", "a", encoding="utf-8") as log:
            log.write(
                f"{datetime.now().isoformat(timespec='seconds')}\t{pagina.atividade}\t"
                f"p{pagina.numero:02d}\t{'mascara' if mascarar else 'sem_mascara'}\t"
                f"{' | '.join(erro.splitlines())}\n"
            )
    arq_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return ResultadoOCR(pagina, cfg, mascarar, texto, palavras, segundos, erro, meta)


def n_workers(workers: int | None = None) -> int:
    """Processos usados por `executar_lote`: o pedido ou, sem pedido, núcleos − 2 (mín. 1)."""
    return max(1, (os.cpu_count() or 3) - 2) if workers is None else workers


def executar_lote(
    paginas: list[PaginaId],
    cfgs: list[ConfigOCR],
    mascarar: bool,
    workers: int | None = None,
    force: bool = False,
    raiz: Path | None = None,
) -> list[ResultadoOCR]:
    """`executar` para cada (config, página), em processos paralelos; resultados na ordem
    da entrada. Modelos e máscaras são conferidos antes de começar."""
    raiz = Path.cwd() if raiz is None else Path(raiz)
    verificar_modelos(raiz / "tessdata")
    if mascarar:
        for p in paginas:
            preprocess.carregar_mascara(raiz / "dados" / "regioes_excluidas.json", p)
    tarefas = [(p, c) for c in cfgs for p in paginas]
    workers = n_workers(workers)
    if workers == 1 or len(tarefas) == 1:
        return [executar(p, c, mascarar, force, raiz) for p, c in tarefas]
    with ProcessPoolExecutor(max_workers=min(workers, len(tarefas))) as pool:
        futuros = [pool.submit(executar, p, c, mascarar, force, raiz) for p, c in tarefas]
        return [f.result() for f in futuros]
