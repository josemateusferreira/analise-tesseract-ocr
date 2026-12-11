"""Normalização, alinhamento de Levenshtein, CER/WER e tabela de métricas."""

import re
import unicodedata
import warnings
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd

from ocrtcc.catalogo import ATIVIDADE_REFERENCIA, PaginaId, paginas_referencia

Nivel = Literal["estrita", "normalizada"]
NIVEIS: tuple[Nivel, ...] = ("estrita", "normalizada")

_ESPACOS = re.compile(r"\s+")


def _colapsar(texto: str) -> str:
    return _ESPACOS.sub(" ", texto).strip()


def normalizar(texto: str, nivel: Nivel) -> str:
    """Normaliza o texto antes da comparação.

    - `estrita`: NFC, `|` vira espaço, espaços/indentação/quebras de linha colapsados num
      único espaço, sem espaços nas pontas. Maiúsculas, acentos e pontuação ficam.
    - `normalizada`: estrita + NFKC (`①` → `1`) + minúsculas + sem acentos + sem pontuação
      (caracteres das categorias Unicode `P*` são apagados).

    A hifenização de fim de linha não é desfeita: `mate-\\nmática` vira `mate- mática`.
    """
    if nivel not in NIVEIS:
        raise ValueError(f"nivel desconhecido: {nivel!r} (use {NIVEIS})")
    texto = _colapsar(unicodedata.normalize("NFC", texto).replace("|", " "))
    if nivel == "estrita":
        return texto
    texto = unicodedata.normalize("NFKC", texto).lower()
    texto = "".join(
        c
        for c in unicodedata.normalize("NFD", texto)
        if not unicodedata.category(c).startswith(("M", "P"))
    )
    return _colapsar(unicodedata.normalize("NFC", texto))


class Op(NamedTuple):
    """Uma operação do alinhamento. `ref`/`i_ref` são None numa inserção; `hip`/`i_hip`, numa deleção."""

    tipo: Literal["C", "S", "D", "I"]
    ref: Hashable | None
    hip: Hashable | None
    i_ref: int | None
    i_hip: int | None


class Contagem(NamedTuple):
    N: int
    S: int
    D: int
    I: int  # noqa: E741
    taxa: float  # (S + D + I) / N; inf quando N = 0


def _matriz(ref: Sequence, hip: Sequence) -> np.ndarray:
    """Matriz de distâncias de Levenshtein (custo unitário), uma linha da DP por vez em numpy."""
    codigos: dict = {}
    r = np.array([codigos.setdefault(x, len(codigos)) for x in ref], dtype=np.int64)
    h = np.array([codigos.setdefault(x, len(codigos)) for x in hip], dtype=np.int64)
    n, m = len(r), len(h)
    cols = np.arange(m + 1)
    dist = np.empty((n + 1, m + 1), dtype=np.int32)
    dist[0] = cols
    for i in range(1, n + 1):
        ant = dist[i - 1]
        # melhor chegada sem usar a própria linha (deleção ou diagonal)
        parcial = np.empty(m + 1, dtype=np.int64)
        parcial[0] = i
        parcial[1:] = np.minimum(ant[1:] + 1, ant[:-1] + (h != r[i - 1]))
        # inserções em sequência na linha: dist[i][j] = min_k<=j parcial[k] + (j - k)
        dist[i] = np.minimum.accumulate(parcial - cols) + cols
    return dist


def alinhar(ref: Sequence, hip: Sequence) -> list[Op]:
    """Alinhamento de custo mínimo (DP + backtrace) entre duas sequências (caracteres ou palavras).

    Em empates, o backtrace prefere a diagonal (C/S), depois a deleção e por fim a inserção.
    """
    dist = _matriz(ref, hip)
    i, j = len(ref), len(hip)
    ops: list[Op] = []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dist[i, j] == dist[i - 1, j - 1] + (ref[i - 1] != hip[j - 1]):
            tipo = "C" if ref[i - 1] == hip[j - 1] else "S"
            ops.append(Op(tipo, ref[i - 1], hip[j - 1], i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and dist[i, j] == dist[i - 1, j] + 1:
            ops.append(Op("D", ref[i - 1], None, i - 1, None))
            i -= 1
        else:
            ops.append(Op("I", None, hip[j - 1], None, j - 1))
            j -= 1
    ops.reverse()
    return ops


def contar(ops: Sequence[Op], n: int) -> Contagem:
    """Soma S, D e I das operações; com N = 0 a taxa é inf e um aviso é emitido."""
    s = sum(o.tipo == "S" for o in ops)
    d = sum(o.tipo == "D" for o in ops)
    i = sum(o.tipo == "I" for o in ops)
    if n == 0:
        warnings.warn("referência vazia (N=0): taxa registrada como inf", stacklevel=2)
        taxa = float("inf")
    else:
        taxa = (s + d + i) / n
    return Contagem(n, s, d, i, taxa)


def cer(ref: str, hip: str, nivel: Nivel = "estrita") -> Contagem:
    """CER = (S + D + I) / N_caracteres da referência, depois de `normalizar`."""
    r, h = normalizar(ref, nivel), normalizar(hip, nivel)
    return contar(alinhar(r, h), len(r))


def wer(ref: str, hip: str, nivel: Nivel = "estrita") -> Contagem:
    """WER = (S + D + I) / N_palavras da referência, depois de `normalizar`."""
    r, h = normalizar(ref, nivel).split(), normalizar(hip, nivel).split()
    return contar(alinhar(r, h), len(r))


# --- referência em markdown ---

Categoria = Literal["texto", "lista"]

_REVISADO = re.compile(r"<!--\s*revisado:\s*(sim|nao)\s*-->")
_PAGINA = re.compile(r"##\s+Página\s+(\d+)")
ILEGIVEL = "[?]"


class ReferenciaInvalida(ValueError):
    """Arquivo de referência fora do formato esperado (seções `## Página N`)."""


class Linha(NamedTuple):
    texto: str  # sem indentação e sem `[?]`; linhas `lista` mantêm o `-`
    categoria: Categoria


@dataclass(frozen=True)
class Referencia:
    pagina: int
    revisado: bool
    linhas: list[Linha]
    ilegiveis_removidos: int

    @property
    def texto(self) -> str:
        """Linhas do caderno unidas por quebra de linha (a normalização as colapsa)."""
        return "\n".join(lin.texto for lin in self.linhas)


def ler_referencias(caminho_md: Path | str) -> dict[int, Referencia]:
    """Lê `dados/referencias/<slug>.md` e devolve uma `Referencia` por `## Página N`, na ordem.

    Formato: `<!-- revisado: sim|nao -->` antes de qualquer conteúdo; seções `## Página N`;
    uma linha do caderno por linha; linhas em branco ignoradas; `[?]` removido e contado;
    linha cujo primeiro caractere não branco é `-` é da categoria `lista`.
    """
    caminho = Path(caminho_md)
    conteudo = [unicodedata.normalize("NFC", s) for s in caminho.read_text("utf-8").splitlines()]
    conteudo = [s.strip() for s in conteudo if s.strip()]
    marca = _REVISADO.fullmatch(conteudo[0]) if conteudo else None
    if marca is None:
        raise ReferenciaInvalida(
            f"{caminho.name}: falta o comentário '<!-- revisado: sim|nao -->' no topo"
        )
    revisado = marca.group(1) == "sim"

    secoes: dict[int, list[str]] = {}
    atual: list[str] | None = None
    for s in conteudo[1:]:
        cabecalho = _PAGINA.fullmatch(s)
        if cabecalho:
            n = int(cabecalho.group(1))
            if n in secoes:
                raise ReferenciaInvalida(f"'## Página {n}' repetida em {caminho.name}")
            atual = secoes[n] = []
        elif atual is None:
            raise ReferenciaInvalida(
                f"{caminho.name}: texto fora de uma seção '## Página N': {s!r}"
            )
        else:
            atual.append(s)

    refs = {}
    for n, brutas in secoes.items():
        linhas, ilegiveis = [], 0
        for s in brutas:
            ilegiveis += s.count(ILEGIVEL)
            s = s.replace(ILEGIVEL, "").strip()
            if s:
                linhas.append(Linha(s, "lista" if s.startswith("-") else "texto"))
        refs[n] = Referencia(n, revisado, linhas, ilegiveis)
    return refs


# --- tabela de métricas ---

_METRICAS = {"CER": cer, "WER": wer}


def tabela_metricas(resultados: Iterable, referencias: Mapping[int, Referencia]) -> pd.DataFrame:
    """CER e WER por página de referência e nível, mais o total (`pagina="*"`, micro-média).

    `resultados`: objetos com `pagina: PaginaId`, `texto: str` e `erro: str | None`
    (o `ResultadoOCR` do módulo `ocr`). `referencias`: saída de `ler_referencias` da
    atividade de referência, por número de página. Cada página de
    `catalogo.paginas_referencia()` vira linhas; resultados de outras páginas são ignorados.
    Página com `erro` ou sem resultado conta como hipótese vazia (CER 1,0, todas deleções)
    e `falhou=True`. Taxas acima de 1 são mantidas.
    """
    por_pagina: dict[PaginaId, object] = {r.pagina: r for r in resultados}
    linhas = []
    for pid in paginas_referencia():
        ref = referencias[pid.numero]
        res = por_pagina.get(pid)
        falhou = res is None or res.erro is not None
        hip = "" if falhou else res.texto
        for nivel in NIVEIS:
            for metrica, funcao in _METRICAS.items():
                c = funcao(ref.texto, hip, nivel)
                linhas.append(
                    {
                        "atividade": pid.atividade,
                        "pagina": pid.numero,
                        "nivel": nivel,
                        "metrica": metrica,
                        **c._asdict(),
                        "revisado": ref.revisado,
                        "ilegiveis_removidos": ref.ilegiveis_removidos,
                        "falhou": falhou,
                    }
                )
    df = pd.DataFrame(linhas)
    totais = []
    for (nivel, metrica), g in df.groupby(["nivel", "metrica"], sort=False):
        n, erros = int(g.N.sum()), int(g.S.sum() + g.D.sum() + g.I.sum())
        totais.append(
            {
                "atividade": ATIVIDADE_REFERENCIA,
                "pagina": "*",
                "nivel": nivel,
                "metrica": metrica,
                "N": n,
                "S": int(g.S.sum()),
                "D": int(g.D.sum()),
                "I": int(g.I.sum()),
                "taxa": erros / n if n else float("inf"),
                "revisado": bool(g.revisado.all()),
                "ilegiveis_removidos": int(g.ilegiveis_removidos.sum()),
                "falhou": bool(g.falhou.any()),
            }
        )
    return pd.concat([df, pd.DataFrame(totais)], ignore_index=True)


def gravar_metricas(df: pd.DataFrame, dir_metricas: Path, cfg_nome: str, mascarado: bool) -> Path:
    """Grava `<dir_metricas>/<cfg>__<mascara|sem_mascara>.csv` (UTF-8) e devolve o caminho."""
    caminho = Path(dir_metricas) / f"{cfg_nome}__{'mascara' if mascarado else 'sem_mascara'}.csv"
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False, encoding="utf-8")
    return caminho


# --- CER por tipo de conteúdo ---


def cer_por_categoria(ref: Referencia, hip: str, nivel: Nivel) -> dict[Categoria, Contagem]:
    """CER da página separado por categoria da linha de referência (`texto`/`lista`).

    O alinhamento é o da página inteira. Cada caractere da referência normalizada herda a
    categoria da sua linha (o espaço que separa duas linhas fica com a linha anterior);
    S e D vão para a categoria do caractere de referência, e I para a do caractere de
    referência anterior (no início da página, para a do primeiro caractere).
    Só aparecem as categorias presentes na referência.
    """
    partes = [(normalizar(lin.texto, nivel), lin.categoria) for lin in ref.linhas]
    partes = [(t, c) for t, c in partes if t]
    texto = " ".join(t for t, _ in partes)
    cats: list[Categoria] = []
    for k, (t, c) in enumerate(partes):
        cats += [c] * (len(t) + (k < len(partes) - 1))
    ops_por_cat: dict[Categoria, list[Op]] = {c: [] for c in dict.fromkeys(cats)}
    anterior = 0
    for op in alinhar(texto, normalizar(hip, nivel)):
        if op.i_ref is not None:
            anterior = op.i_ref
        ops_por_cat[cats[anterior]].append(op)
    return {c: contar(ops, cats.count(c)) for c, ops in ops_por_cat.items()}
