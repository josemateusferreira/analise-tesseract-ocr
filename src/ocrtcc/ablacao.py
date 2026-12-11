"""Ablação: grade de 96 configurações, seleção por páginas e efeitos marginais."""

import json
from collections.abc import Iterable
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from ocrtcc.catalogo import ATIVIDADE_REFERENCIA, PaginaId, dobras, paginas_referencia
from ocrtcc.metricas import ler_referencias, tabela_metricas
from ocrtcc.ocr import PRES, SEGMENTACOES, ConfigOCR, executar_lote

# modelo × motor: o legado (--oem 0) só existe no `standard`
MODELOS_OEM = (("best", 1), ("fast", 1), ("standard", 1), ("standard", 0))
ESCALAS = (1.0, 0.5)
FATORES = ("modelo", "segmentacao", "pre", "escala")
BASELINE = ConfigOCR("standard", 1, "psm3", "none", 1.0)  # padrão do Tesseract
COLUNAS_TAXA = ("cer_estrita", "cer_normalizada", "wer_estrita", "wer_normalizada")


def grade() -> list[ConfigOCR]:
    """As 96 configurações da ablação: modelo/motor × segmentação × pré-processamento × escala."""
    return [
        ConfigOCR(modelo, oem, seg, pre, escala)
        for (modelo, oem), seg, pre, escala in product(MODELOS_OEM, SEGMENTACOES, PRES, ESCALAS)
    ]


def _chave(atividade: str, pagina) -> str:
    return f"{atividade}/p{int(pagina):02d}"


def _filtrar(df: pd.DataFrame, paginas: Iterable[PaginaId] | None) -> pd.DataFrame:
    """Só as linhas por página (sem o total `*`), e só das `paginas`, se dadas."""
    df = df[df["pagina"].astype(str) != "*"]
    if paginas is None:
        return df
    chaves = [_chave(p.atividade, p.numero) for p in paginas]
    linhas = df[[_chave(a, n) in chaves for a, n in zip(df["atividade"], df["pagina"])]]
    presentes = {_chave(a, n) for a, n in zip(linhas["atividade"], linhas["pagina"])}
    faltando = [c for c in chaves if c not in presentes]
    if faltando:
        raise ValueError(f"sem métricas das páginas: {', '.join(faltando)}")
    return linhas


def resumo(df: pd.DataFrame, paginas: Iterable[PaginaId] | None = None) -> pd.DataFrame:
    """Micro-média (Σ erros / Σ N) de cada config nas `paginas` (todas, se None).

    Uma coluna por `<metrica>_<nivel>` (ex.: `cer_normalizada`), mais `com_falha`. Página
    com `falhou=True` conta com todos os N como erro, ou seja, CER 1,0.
    O filtro pelas páginas vem antes de qualquer cálculo (evita vazamento entre as dobras).
    """
    df = _filtrar(df, paginas)
    falhou = df["falhou"].astype(bool)
    erros = np.where(falhou, df["N"], df["S"] + df["D"] + df["I"])
    df = df.assign(_erros=erros, _falhou=falhou)
    agg = df.groupby(["config", "metrica", "nivel"]).agg(N=("N", "sum"), erros=("_erros", "sum"))
    agg["taxa"] = agg["erros"] / agg["N"]
    tabela = agg["taxa"].unstack(["metrica", "nivel"])
    tabela.columns = [f"{m.lower()}_{n}" for m, n in tabela.columns]
    tabela["com_falha"] = df.groupby("config")["_falhou"].any()
    return tabela.reset_index()


def escolher(df: pd.DataFrame, paginas: Iterable[PaginaId]) -> ConfigOCR:
    """Config de menor CER normalizado (micro-média) só nas `paginas`; desempate pelo CER
    estrito e, por fim, pelo nome (determinístico). Nenhum dado de outras páginas é usado."""
    r = resumo(df, list(paginas))
    melhor = r.sort_values(["cer_normalizada", "cer_estrita", "config"]).iloc[0]
    return ConfigOCR.de_nome(melhor["config"])


def _valor_fator(cfg: ConfigOCR, fator: str) -> str:
    if fator == "modelo":
        return f"{cfg.modelo}-oem{cfg.oem}"
    return str(getattr(cfg, fator))


def efeitos_marginais(df: pd.DataFrame) -> pd.DataFrame:
    """Média, entre as configs de cada nível de cada fator, da micro-média da config nas
    páginas do `df`. Colunas: fator, valor, nivel, metrica, media, n_configs."""
    r = resumo(df)
    cfgs = [ConfigOCR.de_nome(n) for n in r["config"]]
    saida = []
    for fator in FATORES:
        valores = pd.Series([_valor_fator(c, fator) for c in cfgs], index=r.index)
        for col in [c for c in r.columns if c.startswith(("cer_", "wer_"))]:
            metrica, nivel = col.split("_", 1)
            for valor, grupo in r[col].groupby(valores, sort=False):
                saida.append({
                    "fator": fator, "valor": valor, "nivel": nivel, "metrica": metrica.upper(),
                    "media": float(grupo.mean()), "n_configs": int(grupo.size),
                })  # fmt: skip
    return pd.DataFrame(saida)


# --- avaliação da grade, validação cruzada e config final ---


def avaliar_grade(
    cfgs: list[ConfigOCR] | None = None,
    workers: int | None = None,
    force: bool = False,
    raiz: Path | None = None,
) -> pd.DataFrame:
    """OCR com máscara das páginas de referência para cada config (todas as 96 por padrão)
    e métricas em formato longo, só por página (sem o total). Além das colunas de
    `tabela_metricas`, tem `config`, os fatores, `segundos` e `erro` (1ª linha da
    mensagem; vazio sem falha)."""
    raiz = Path.cwd() if raiz is None else Path(raiz)
    cfgs = grade() if cfgs is None else cfgs
    refs = ler_referencias(raiz / "dados" / "referencias" / f"{ATIVIDADE_REFERENCIA}.md")
    paginas = paginas_referencia()
    resultados = executar_lote(paginas, cfgs, True, workers=workers, force=force, raiz=raiz)
    partes = []
    for k, cfg in enumerate(cfgs):
        res = resultados[k * len(paginas) : (k + 1) * len(paginas)]
        df = tabela_metricas(res, refs)
        df = df[df["pagina"].astype(str) != "*"].copy()
        por_pag = {r.pagina.numero: r for r in res}
        df["segundos"] = [por_pag[int(n)].segundos for n in df["pagina"]]
        # só a 1ª linha do stderr; o texto completo fica em saidas/ocr/<cfg>/erros.log
        df["erro"] = [(por_pag[int(n)].erro or "").split("\n")[0] for n in df["pagina"]]
        fatores = {"config": cfg.nome, "modelo": cfg.modelo, "oem": cfg.oem,
                   "segmentacao": cfg.segmentacao, "pre": cfg.pre, "escala": cfg.escala}  # fmt: skip
        for i, (col, valor) in enumerate(fatores.items()):
            df.insert(i, col, valor)
        partes.append(df)
    return pd.concat(partes, ignore_index=True)


def _taxas(r: pd.Series, prefixo: str = "") -> dict:
    return {f"{prefixo}{c}": float(r[c]) for c in COLUNAS_TAXA}


def validacao_cruzada(df: pd.DataFrame, baseline: ConfigOCR = BASELINE) -> pd.DataFrame:
    """Validação cruzada deixando uma página de fora (3 dobras de `catalogo.dobras()`).

    Linhas `dobra_pNN` (config escolhida só nas 2 outras páginas, avaliada na página
    deixada de fora), `total` (micro-média das 3 páginas avaliadas: a estimativa
    honesta) e `baseline` (micro-média do baseline nas mesmas páginas). Cada linha traz
    também as taxas do baseline nas mesmas páginas (`baseline_*`) e a coluna `concordam`
    diz se as 3 dobras escolheram a mesma config."""
    df = _filtrar(df, None)
    escolhas, avaliadas = [], []
    for dobra in dobras():
        cfg = escolher(df, dobra.escolha)
        p = dobra.avaliada
        linhas_pag = df[(df["atividade"] == p.atividade) & (df["pagina"].astype(int) == p.numero)]
        avaliadas.append(linhas_pag[linhas_pag["config"] == cfg.nome])
        escolhas.append((dobra, cfg))
    concordam = len({cfg.nome for _, cfg in escolhas}) == 1
    base = df[df["config"] == baseline.nome]
    if base.empty:
        raise ValueError(f"o baseline {baseline.nome} não está entre as configs avaliadas")

    saida = []
    for (dobra, cfg), linhas_pag in zip(escolhas, avaliadas):
        p = dobra.avaliada
        r = resumo(linhas_pag).iloc[0]
        b = resumo(base, [p]).iloc[0]
        saida.append({
            "linha": f"dobra_p{p.numero:02d}", "pagina_avaliada": _chave(*p),
            "paginas_escolha": " ".join(_chave(*q) for q in dobra.escolha),
            "config": cfg.nome, **_taxas(r), "com_falha": bool(r["com_falha"]),
            **_taxas(b, "baseline_"),
        })  # fmt: skip
    todas = " ".join(_chave(*d.avaliada) for d, _ in escolhas)
    juntas = pd.concat(avaliadas).assign(config="validacao_cruzada")
    r = resumo(juntas).iloc[0]
    b = resumo(base).iloc[0]
    saida.append({
        "linha": "total", "pagina_avaliada": todas, "paginas_escolha": "",
        "config": " ".join(dict.fromkeys(cfg.nome for _, cfg in escolhas)),
        **_taxas(r), "com_falha": bool(r["com_falha"]), **_taxas(b, "baseline_"),
    })  # fmt: skip
    saida.append({
        "linha": "baseline", "pagina_avaliada": todas, "paginas_escolha": "",
        "config": baseline.nome, **_taxas(b), "com_falha": bool(b["com_falha"]),
        **_taxas(b, "baseline_"),
    })  # fmt: skip
    return pd.DataFrame(saida).assign(concordam=concordam)


def config_final(df: pd.DataFrame) -> ConfigOCR:
    """Config da execução das 15 páginas: a escolhida com as 3 páginas de referência.
    Seu desempenho é estimado pela `validacao_cruzada`, não por esta média."""
    return escolher(df, paginas_referencia())


def gravar_resultados(
    df: pd.DataFrame, baseline: ConfigOCR, raiz: Path, log: dict
) -> tuple[ConfigOCR, pd.DataFrame]:
    """Grava `saidas/metricas/{ablacao,validacao_cruzada}.csv`, `saidas/config_final.json` e
    `saidas/ablacao_log.json` (tempo e falhas)."""
    dir_metricas = raiz / "saidas" / "metricas"
    dir_metricas.mkdir(parents=True, exist_ok=True)
    df.to_csv(dir_metricas / "ablacao.csv", index=False, encoding="utf-8")
    vc = validacao_cruzada(df, baseline)
    vc.to_csv(dir_metricas / "validacao_cruzada.csv", index=False, encoding="utf-8")
    final = config_final(df)
    descritiva = resumo(df, paginas_referencia()).set_index("config").loc[final.nome]
    dados = {
        "config": final.nome,
        **asdict(final),
        "criterio": "menor CER normalizado (micro-média) nas 3 páginas de referência, com "
        "máscara; desempate pelo CER estrito",
        "paginas": [_chave(*p) for p in paginas_referencia()],
        "media_descritiva": {c: float(descritiva[c]) for c in COLUNAS_TAXA},
        "observacao": "a média acima é descritiva (escolha e medida nas mesmas páginas); o "
        "desempenho estimado é o da validação cruzada (saidas/metricas/validacao_cruzada.csv)",
    }
    (raiz / "saidas" / "config_final.json").write_text(
        json.dumps(dados, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    falhas = df[df["falhou"].astype(bool)].drop_duplicates(["config", "atividade", "pagina"])
    log = {
        **log,
        "n_configs": int(df["config"].nunique()),
        "n_paginas": int(df[["atividade", "pagina"]].drop_duplicates().shape[0]),
        "n_execucoes": int(df[["config", "atividade", "pagina"]].drop_duplicates().shape[0]),
        "soma_segundos_ocr": round(
            float(df.drop_duplicates(["config", "atividade", "pagina"])["segundos"].sum()), 1
        ),
        "n_falhas": int(len(falhas)),
        "falhas": [
            {"config": c, "pagina": _chave(a, n), "erro": e}
            for c, a, n, e in falhas[["config", "atividade", "pagina", "erro"]].itertuples(
                index=False
            )
        ],
    }
    (raiz / "saidas" / "ablacao_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return final, vc
