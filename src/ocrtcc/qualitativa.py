"""Análise qualitativa: confusões de caracteres, confiança × acerto e candidatos a exemplos."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ocrtcc.catalogo import ATIVIDADE_REFERENCIA, PaginaId, paginas, paginas_referencia
from ocrtcc.metricas import Referencia, alinhar, ler_referencias, normalizar
from ocrtcc.ocr import ConfigOCR, ResultadoOCR, executar


def _referencias(raiz: Path) -> dict:
    return ler_referencias(raiz / "dados" / "referencias" / f"{ATIVIDADE_REFERENCIA}.md")


def _resultados(cfg: ConfigOCR, raiz: Path | None) -> list[ResultadoOCR]:
    """OCR com máscara das páginas de referência (do cache, quando existe)."""
    return [executar(p, cfg, True, raiz=raiz) for p in paginas_referencia()]


def palavras_tsv(palavras: pd.DataFrame) -> pd.DataFrame:
    """Só as palavras reconhecidas: nível 5, `conf` ≠ -1 e texto não vazio."""
    df = palavras[(palavras["level"] == 5) & (palavras["conf"].astype(float) != -1)]
    return df[df["text"].astype(str).str.strip() != ""].reset_index(drop=True)


# --- confusões ---


def contar_confusoes(pares: Iterable[tuple[str, str]], top: int = 15) -> pd.DataFrame:
    """Pares (referência → OCR) das substituições de caractere no nível estrito, somados
    sobre os pares de textos (`ref`, `hip`) dados; os `top` mais frequentes, com empates
    em ordem alfabética. Colunas: ref, hip, n."""
    contagem: Counter = Counter()
    for ref, hip in pares:
        ops = alinhar(normalizar(ref, "estrita"), normalizar(hip, "estrita"))
        contagem.update((o.ref, o.hip) for o in ops if o.tipo == "S")
    ordem = sorted(contagem.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[:top]
    return pd.DataFrame([(r, h, n) for (r, h), n in ordem], columns=["ref", "hip", "n"])


def confusoes(cfg: ConfigOCR, top: int = 15, raiz: Path | None = None) -> pd.DataFrame:
    """Confusões de caracteres da `cfg` (com máscara) nas 3 páginas de referência."""
    raiz = Path.cwd() if raiz is None else Path(raiz)
    refs = _referencias(raiz)
    pares = [(refs[r.pagina.numero].texto, r.texto) for r in _resultados(cfg, raiz)]
    return contar_confusoes(pares, top)


# --- confiança × acerto ---


def acerto_palavras(ref_texto: str, palavras: pd.DataFrame) -> pd.DataFrame:
    """Acerto de cada palavra do TSV contra a referência da página, no nível normalizado.

    A sequência de palavras do TSV (na ordem do arquivo) é alinhada, palavra a palavra, à
    referência normalizada; a palavra está correta quando todos os seus tokens normalizados
    caem em operações C. Palavras que somem na normalização (só pontuação) ficam de fora.
    Devolve as palavras mantidas com a coluna `correta`."""
    df = palavras_tsv(palavras)
    tokens, dono = [], []
    for k, texto in enumerate(df["text"].astype(str)):
        for t in normalizar(texto, "normalizada").split():
            tokens.append(t)
            dono.append(k)
    ops = alinhar(normalizar(ref_texto, "normalizada").split(), tokens)
    certos: dict[int, list[bool]] = {}
    for o in ops:
        if o.i_hip is not None:
            certos.setdefault(dono[o.i_hip], []).append(o.tipo == "C")
    mantidas = sorted(certos)
    out = df.iloc[mantidas].copy()
    out["correta"] = [all(certos[k]) for k in mantidas]
    return out.reset_index(drop=True)


def faixas_confianca(df: pd.DataFrame) -> pd.DataFrame:
    """Taxa de acerto por faixa de confiança de 10 em 10 (100 entra na faixa 90–100).
    Colunas: faixa_inicio, faixa, n, corretas, acerto (NaN numa faixa vazia)."""
    inicio = np.minimum((df["conf"].astype(float) // 10) * 10, 90).astype(int)
    saida = []
    for f in range(0, 100, 10):
        sel = df["correta"][inicio == f].astype(bool)
        n = int(sel.size)
        saida.append({
            "faixa_inicio": f, "faixa": f"{f}–{f + 10}", "n": n, "corretas": int(sel.sum()),
            "acerto": float(sel.mean()) if n else float("nan"),
        })  # fmt: skip
    return pd.DataFrame(saida)


def confianca_vs_acerto(cfg: ConfigOCR, raiz: Path | None = None) -> pd.DataFrame:
    """Confiança × acerto das palavras da `cfg` (com máscara) nas 3 páginas de referência."""
    raiz = Path.cwd() if raiz is None else Path(raiz)
    refs = _referencias(raiz)
    partes = [
        acerto_palavras(refs[r.pagina.numero].texto, r.palavras) for r in _resultados(cfg, raiz)
    ]
    return faixas_confianca(pd.concat(partes, ignore_index=True))


# --- orientação da página: OSD do Tesseract × pauta (caso da foto girada) ---

ESCALAS_OSD = (0.5, 1.0)


def orientacao_paginas(raiz: Path | None = None, force: bool = False,
                       lista: list[PaginaId] | None = None) -> pd.DataFrame:  # fmt: skip
    """Rotação sugerida pelo OSD do Tesseract (`--psm 0`) e pela posição da tinta em relação à
    pauta (`preprocess._orientacao_pauta`) em cada foto, sem máscara, nas `ESCALAS_OSD`.

    O OSD e a pauta recebem o mesmo canal de cinza que o pré-processamento `full` usa. O
    resultado fica em `saidas/qualitativa/osd.csv` e é reaproveitado sem `force`."""
    import cv2

    from ocrtcc import preprocess

    raiz = Path.cwd() if raiz is None else Path(raiz)
    arq = raiz / "saidas" / "qualitativa" / "osd.csv"
    if arq.is_file() and not force:
        return pd.read_csv(arq)
    linhas = []
    for p in lista or paginas():
        foto = raiz / "dados" / "imagens" / p.atividade / f"p{p.numero:02d}.jpg"
        original = cv2.imdecode(np.fromfile(str(foto), np.uint8), cv2.IMREAD_COLOR)
        for escala in ESCALAS_OSD:
            img = original
            if escala != 1.0:
                h, w = img.shape[:2]
                img = cv2.resize(img, (round(w * escala), round(h * escala)),
                                 interpolation=cv2.INTER_AREA)  # fmt: skip
            cinza = img[:, :, preprocess._canal_contraste(img)]
            osd = preprocess._osd(cinza, round(preprocess.DPI_ORIGINAL * escala))
            linhas.append({
                "atividade": p.atividade, "pagina": p.numero, "escala": escala,
                "osd_rotacao": osd.get("rotacao"), "osd_confianca": osd.get("confianca"),
                "osd_erro": osd.get("erro"),
                "rotacao_pauta": preprocess._orientacao_pauta(cinza, preprocess._bloco(cinza)),
            })  # fmt: skip
    df = pd.DataFrame(linhas)
    arq.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(arq, index=False, encoding="utf-8")
    return df


# --- candidatos a exemplos ---

CATEGORIAS = (
    "substituicao", "omissao", "insercao", "fusao_quebra", "lista", "layout", "foto",
)  # fmt: skip
BORDA = (0.07, 0.10, 0.95, 0.90)  # x0, y0, x1, y1: fora disso a linha está na borda da foto


@dataclass
class Candidato:
    categoria: str  # uma de CATEGORIAS, ou "sem_referencia"
    atividade: str
    pagina: int
    linha: int | None  # nº da linha na referência (1 = primeira) ou da linha do TSV
    ref: str
    ocr: str
    pontuacao: float  # maior = exemplo mais forte da categoria
    detalhe: str
    caixa: tuple[float, float, float, float] | None  # x0, y0, x1, y1 normalizados
    conf_media: float | None


def _caixa(palavras: pd.DataFrame, dims: tuple[int, int], rotacao: int):
    """União das caixas das palavras, normalizada pela imagem processada; com rotação de
    180° no pré-processamento, volta para a orientação da foto original."""
    if palavras.empty:
        return None
    h, w = dims
    x0 = palavras["left"].astype(float).min() / w
    y0 = palavras["top"].astype(float).min() / h
    x1 = (palavras["left"].astype(float) + palavras["width"].astype(float)).max() / w
    y1 = (palavras["top"].astype(float) + palavras["height"].astype(float)).max() / h
    if rotacao == 180:
        x0, y0, x1, y1 = 1 - x1, 1 - y1, 1 - x0, 1 - y0
    return tuple(round(v, 4) for v in (x0, y0, x1, y1))


def _na_borda(caixa) -> bool:
    return caixa is not None and (
        caixa[0] < BORDA[0] or caixa[1] < BORDA[1] or caixa[2] > BORDA[2] or caixa[3] > BORDA[3]
    )


def candidatos_pagina(
    ref: Referencia,
    palavras: pd.DataFrame,
    pagina: PaginaId,
    dims: tuple[int, int],
    rotacao: int = 0,
) -> list[Candidato]:
    """Candidatos por linha da referência, a partir do alinhamento de caracteres (nível
    estrito) da página inteira contra as palavras do TSV na ordem do arquivo.

    Cada caractere da referência herda a linha de origem (o espaço entre linhas fica com a
    anterior); uma inserção vai para a linha do caractere de referência anterior. Por linha:
    - substituicao: ≥ 2 trocas entre caracteres que não são espaço (S / n);
    - omissao: ≥ 2 deleções (D / n); insercao: ≥ 2 inserções (I / n);
    - fusao_quebra: espaço apagado, inserido ou trocado, numa linha que não sumiu;
    - lista: linha da categoria `lista` com algum erro ((S + D + I) / n);
    - layout: linha que sumiu (≥ 90% deletada) ou cujo texto veio de ≥ 2 linhas do TSV;
    - foto: linha com erro cuja caixa encosta na borda da foto (fora de `BORDA`).
    """
    pal = palavras_tsv(palavras)
    partes = [(normalizar(lin.texto, "estrita"), k) for k, lin in enumerate(ref.linhas, 1)]
    partes = [(t, k) for t, k in partes if t]
    texto_ref = " ".join(t for t, _ in partes)
    linha_de: list[int] = []
    for j, (t, k) in enumerate(partes):
        linha_de += [k] * (len(t) + (j < len(partes) - 1))
    hip, dono = [], []
    for i, t in enumerate(normalizar(str(x), "estrita") for x in pal["text"]):
        if not t:
            continue
        if hip:
            hip.append(" ")
            dono.append(None)
        hip += list(t)
        dono += [i] * len(t)

    ops_linha: dict[int, list] = {k: [] for _, k in partes}
    anterior = 0
    for o in alinhar(texto_ref, "".join(hip)):
        if o.i_ref is not None:
            anterior = o.i_ref
        if linha_de:
            ops_linha[linha_de[anterior]].append(o)

    saida = []
    for texto, k in partes:
        ops = ops_linha[k]
        n = len(texto)
        s = sum(o.tipo == "S" and " " not in (o.ref, o.hip) for o in ops)
        d = sum(o.tipo == "D" for o in ops)
        i = sum(o.tipo == "I" for o in ops)
        esp = sum(o.tipo != "C" and " " in (o.ref, o.hip) for o in ops)
        erros = sum(o.tipo != "C" for o in ops)
        if erros == 0:
            continue
        idx = sorted({dono[o.i_hip] for o in ops if o.i_hip is not None} - {None})
        sel = pal.iloc[idx]
        caixa = _caixa(sel, dims, rotacao)
        linhas_tsv = len(sel[["block_num", "par_num", "line_num"]].drop_duplicates())
        ocr = "".join(o.hip for o in ops if o.hip is not None).strip()
        conf = float(sel["conf"].astype(float).mean()) if len(sel) else None
        detalhe = f"S={s} D={d} I={i} espaços={esp} n={n}"
        sumiu = d / n >= 0.9
        pontos = {
            "substituicao": s / n if s >= 2 else 0,
            "omissao": d / n if d >= 2 else 0,
            "insercao": i / n if i >= 2 else 0,
            "fusao_quebra": esp / (texto.count(" ") + 1) if esp and d / n < 0.5 else 0,
            "lista": erros / n if ref.linhas[k - 1].categoria == "lista" else 0,
            "layout": d / n if sumiu else (0.5 * (linhas_tsv - 1) if linhas_tsv >= 2 else 0),
            "foto": erros / n if _na_borda(caixa) else 0,
        }
        for cat in CATEGORIAS:
            if pontos[cat] > 0:
                saida.append(Candidato(
                    cat, pagina.atividade, pagina.numero, k, ref.linhas[k - 1].texto, ocr,
                    round(pontos[cat], 4), detalhe, caixa, conf,
                ))  # fmt: skip
    return saida


def linhas_sem_referencia(
    palavras: pd.DataFrame, pagina: PaginaId, dims: tuple[int, int], rotacao: int = 0
) -> list[Candidato]:
    """Linhas do TSV de uma página sem referência, da menor para a maior confiança média."""
    pal = palavras_tsv(palavras)
    saida = []
    for n, (_, g) in enumerate(pal.groupby(["block_num", "par_num", "line_num"], sort=False), 1):
        conf = float(g["conf"].astype(float).mean())
        saida.append(Candidato(
            "sem_referencia", pagina.atividade, pagina.numero, n, "",
            " ".join(g["text"].astype(str)), round(100 - conf, 4), f"{len(g)} palavras",
            _caixa(g, dims, rotacao), conf,
        ))  # fmt: skip
    return sorted(saida, key=lambda c: (c.conf_media, c.linha))


def ranking(cands: list[Candidato]) -> list[Candidato]:
    """Do exemplo mais forte para o mais fraco (pontuação decrescente; empate pela página
    e pela linha)."""
    return sorted(cands, key=lambda c: (-c.pontuacao, c.atividade, c.pagina, c.linha or 0))


def _celula(texto) -> str:
    return str(texto).replace("|", "\\|").replace("\n", " ")


def _fmt_caixa(caixa) -> str:
    return "" if caixa is None else "[" + ", ".join(f"{v:.3f}" for v in caixa) + "]"


def escrever_candidatos(
    cands: list[Candidato], caminho: Path, cfg_nome: str, top: int = 10, top_sem_ref: int = 8
) -> Path:
    """Grava o ranking em Markdown: uma seção por categoria (páginas de referência) e as
    linhas de menor confiança de cada página sem referência."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    linhas = [
        "# Candidatos a exemplos de erro",
        "",
        f"Configuração: `{cfg_nome}` (com máscara nas páginas de referência, sem máscara nas "
        "outras). Caixas normalizadas `[x0, y0, x1, y1]` em relação à foto original.",
        "",
    ]
    cab = "| página | linha | pontuação | referência | OCR | detalhe | caixa | conf |"
    for cat in CATEGORIAS:
        linhas += [f"## {cat}", "", cab, "|---|---|---|---|---|---|---|---|"]
        for c in ranking([c for c in cands if c.categoria == cat])[:top]:
            conf = "" if c.conf_media is None else f"{c.conf_media:.0f}"
            linhas.append(
                f"| {c.atividade} p{c.pagina:02d} | {c.linha} | {c.pontuacao:.3f} | "
                f"{_celula(c.ref)} | {_celula(c.ocr)} | {c.detalhe} | {_fmt_caixa(c.caixa)} "
                f"| {conf} |"
            )
        linhas.append("")
    linhas += ["## Páginas sem referência", ""]
    sem_ref = [c for c in cands if c.categoria == "sem_referencia"]
    for chave in dict.fromkeys((c.atividade, c.pagina) for c in sem_ref):
        linhas += [f"### {chave[0]} p{chave[1]:02d}", "",
                   "| linha TSV | conf média | OCR | caixa |", "|---|---|---|---|"]  # fmt: skip
        doc = [c for c in sem_ref if (c.atividade, c.pagina) == chave][:top_sem_ref]
        for c in doc:
            linhas.append(
                f"| {c.linha} | {c.conf_media:.0f} | {_celula(c.ocr)} | {_fmt_caixa(c.caixa)} |"
            )
        linhas.append("")
    caminho.write_text("\n".join(linhas), encoding="utf-8")
    return caminho


def _dims(r: ResultadoOCR) -> tuple[int, int]:
    return int(r.meta["altura"]), int(r.meta["largura"])


def candidatos(cfg: ConfigOCR, raiz: Path | None = None, top: int = 10) -> list[Candidato]:
    """Candidatos das 3 páginas de referência (com máscara) e linhas de menor confiança das
    outras 12 (sem máscara); grava `saidas/qualitativa/candidatos.md`."""
    raiz = Path.cwd() if raiz is None else Path(raiz)
    refs = _referencias(raiz)
    cands: list[Candidato] = []
    for r in _resultados(cfg, raiz):
        rot = int(r.meta.get("rotacao", 0) or 0)
        cands += candidatos_pagina(refs[r.pagina.numero], r.palavras, r.pagina, _dims(r), rot)
    for p in [p for p in paginas() if p.atividade != ATIVIDADE_REFERENCIA]:
        r = executar(p, cfg, False, raiz=raiz)
        rot = int(r.meta.get("rotacao", 0) or 0)
        cands += linhas_sem_referencia(r.palavras, p, _dims(r), rot)
    escrever_candidatos(cands, raiz / "saidas" / "qualitativa" / "candidatos.md", cfg.nome, top)
    return cands
