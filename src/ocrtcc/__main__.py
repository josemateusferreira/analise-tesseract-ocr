"""Ponto único de execução: `python -m ocrtcc <subcomando>` (rodar na raiz do projeto)."""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from ocrtcc import ablacao, catalogo, ocr, preparar, qualitativa
from ocrtcc.metricas import ReferenciaInvalida, gravar_metricas, ler_referencias, tabela_metricas
from ocrtcc.preprocess import MascaraAusente


def _config_final(raiz: Path) -> ocr.ConfigOCR:
    arq = raiz / "saidas" / "config_final.json"
    if not arq.is_file():
        raise FileNotFoundError(f"{arq} não existe; rode `python -m ocrtcc ablacao`")
    return ocr.ConfigOCR.de_nome(json.loads(arq.read_text(encoding="utf-8"))["config"])


def _gravar_metricas(raiz: Path, cfg: ocr.ConfigOCR, mascarado: bool, resultados) -> None:
    """CER/WER das páginas de referência presentes em `resultados`, por página e com o total
    em micro-média, em `saidas/metricas/<cfg>__<mascara|sem_mascara>.csv`. Sem a
    transcrição de referência ou sem as páginas de referência no lote, não grava nada."""
    arq_ref = raiz / "dados" / "referencias" / f"{catalogo.ATIVIDADE_REFERENCIA}.md"
    feitas = {r.pagina for r in resultados}
    if not arq_ref.is_file() or not set(catalogo.paginas_referencia()) <= feitas:
        return
    df = tabela_metricas(resultados, ler_referencias(arq_ref))
    caminho = gravar_metricas(df, raiz / "saidas" / "metricas", cfg.nome, mascarado)
    total = df[(df["pagina"] == "*") & (df["metrica"] == "CER") & (df["nivel"] == "normalizada")]
    print(
        f"métricas em {caminho.relative_to(raiz).as_posix()} "
        f"(CER normalizado total {float(total['taxa'].iloc[0]):.3f})"
    )


def _ablacao(cfgs, baseline, workers, force, raiz: Path) -> ocr.ConfigOCR:
    """Avalia a grade, faz a validação cruzada e grava a config final."""
    if baseline.nome not in {c.nome for c in cfgs}:
        raise ValueError(f"o baseline {baseline.nome} precisa estar na grade avaliada")
    inicio = datetime.now()
    t0 = time.perf_counter()
    df = ablacao.avaliar_grade(cfgs, workers=workers, force=force, raiz=raiz)
    log = {
        "inicio": inicio.isoformat(timespec="seconds"),
        "tempo_total_s": round(time.perf_counter() - t0, 1),
        "workers": ocr.n_workers(workers),  # o efetivo, também quando não foi pedido
        "force": force,
    }
    final, vc = ablacao.gravar_resultados(df, baseline, raiz, log)
    total = vc.set_index("linha")
    print(
        f"{len(cfgs)} configs × {len(catalogo.paginas_referencia())} páginas; "
        f"config final: {final.nome}"
    )
    print(
        f"validação cruzada: CER normalizado {total.loc['total', 'cer_normalizada']:.3f}"
        f" (baseline {total.loc['baseline', 'cer_normalizada']:.3f}); "
        f"dobras {'concordam' if bool(total['concordam'].iloc[0]) else 'discordam'}"
    )
    return final


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ocrtcc", description="Análise do Tesseract OCR.")
    sub = parser.add_subparsers(dest="comando", required=True)
    p_preparar = sub.add_parser("preparar", help="extrai as fotos dos PDFs e grava o manifesto")
    p_preparar.add_argument(
        "--previa-mascaras",
        action="store_true",
        help="só desenha as regiões excluídas das páginas de referência em saidas/previa_mascaras",
    )
    p_modelos = sub.add_parser(
        "modelos", help="baixa e verifica os modelos por e registra o ambiente"
    )
    p_modelos.add_argument("--force", action="store_true", help="baixa de novo os modelos")
    p_ocr = sub.add_parser("ocr", help="roda o Tesseract com uma configuração nomeada")
    p_ocr.add_argument("--config", required=True, help="ex.: standard-oem1-psm3-pre_none-x1.0")
    p_ocr.add_argument(
        "--mascara",
        action="store_true",
        help="mascara as regiões excluídas (só as 3 páginas de referência, que têm regiões)",
    )
    p_ocr.add_argument("--force", action="store_true", help="ignora o cache")
    p_ocr.add_argument("--workers", type=int, default=None, help="processos em paralelo")
    p_abl = sub.add_parser(
        "ablacao",
        help="avalia a grade nas páginas de referência (com máscara), faz a validação cruzada "
        "e grava a configuração final",
    )
    p_abl.add_argument(
        "--configs",
        default=None,
        help="nomes separados por vírgula para uma grade reduzida (padrão: as 96)",
    )
    p_abl.add_argument("--baseline", default=ablacao.BASELINE.nome, help="config de referência")
    p_abl.add_argument("--force", action="store_true", help="ignora o cache do OCR")
    p_abl.add_argument("--workers", type=int, default=None, help="processos em paralelo")
    sub.add_parser(
        "qualitativa", help="ranqueia candidatos a exemplos de erro (saidas/qualitativa)"
    )
    p_tudo = sub.add_parser(
        "tudo", help="pipeline completo: preparar, modelos, ablação, OCR e análise qualitativa"
    )
    p_tudo.add_argument("--force", action="store_true", help="ignora o cache do OCR")
    p_tudo.add_argument("--workers", type=int, default=None, help="processos em paralelo")
    args = parser.parse_args(argv)

    raiz = Path.cwd()
    try:
        if args.comando == "preparar" and args.previa_mascaras:
            saidas = preparar.previa_mascaras(
                raiz / "dados" / "regioes_excluidas.json",
                raiz / "dados" / "imagens",
                raiz / "saidas" / "previa_mascaras",
                catalogo.paginas_referencia(),
            )
            print(f"{len(saidas)} prévias em saidas/previa_mascaras")
        elif args.comando == "preparar":
            registros = preparar.extrair_imagens(raiz / "atividades", raiz / "dados")
            print(f"{len(registros)} imagens extraídas; manifesto em dados/manifesto.csv")
        elif args.comando == "modelos":
            preparar.baixar_modelos(raiz / "tessdata", force=args.force)
            preparar.registrar_ambiente(raiz / "saidas" / "ambiente.json", raiz / "tessdata")
            print("modelos verificados; ambiente em saidas/ambiente.json")
        elif args.comando == "ocr":
            cfg = ocr.ConfigOCR.de_nome(args.config)
            paginas = catalogo.paginas_referencia() if args.mascara else catalogo.paginas()
            resultados = ocr.executar_lote(
                paginas, [cfg], args.mascara, workers=args.workers, force=args.force, raiz=raiz
            )
            falhas = [r for r in resultados if r.erro]
            pasta = f"saidas/ocr/{cfg.nome}/{'mascara' if args.mascara else 'sem_mascara'}"
            print(f"{len(resultados)} páginas, {len(falhas)} com erro; saída em {pasta}")
            for r in falhas:
                print(f"  {r.pagina.atividade}/p{r.pagina.numero:02d}: {r.erro}", file=sys.stderr)
            _gravar_metricas(raiz, cfg, args.mascara, resultados)
        elif args.comando == "ablacao":
            cfgs = (
                [ocr.ConfigOCR.de_nome(n.strip()) for n in args.configs.split(",")]
                if args.configs
                else ablacao.grade()
            )
            baseline = ocr.ConfigOCR.de_nome(args.baseline)
            _ablacao(cfgs, baseline, args.workers, args.force, raiz)
        elif args.comando == "qualitativa":
            final = _config_final(raiz)
            cands = qualitativa.candidatos(final, raiz=raiz)
            print(f"{len(cands)} candidatos em saidas/qualitativa/candidatos.md ({final.nome})")
        elif args.comando == "tudo":
            registros = preparar.extrair_imagens(raiz / "atividades", raiz / "dados")
            print(f"{len(registros)} imagens extraídas")
            preparar.baixar_modelos(raiz / "tessdata", force=False)
            preparar.registrar_ambiente(raiz / "saidas" / "ambiente.json", raiz / "tessdata")
            final = _ablacao(ablacao.grade(), ablacao.BASELINE, args.workers, args.force, raiz)
            for cfg in (final, ablacao.BASELINE):  # as 15 fotos como estão
                res = ocr.executar_lote(catalogo.paginas(), [cfg], False, workers=args.workers,
                                        force=args.force, raiz=raiz)  # fmt: skip
                print(f"OCR {cfg.nome}: {len(res)} páginas, {sum(bool(r.erro) for r in res)} "
                      "com erro")  # fmt: skip
                _gravar_metricas(raiz, cfg, False, res)
                # com máscara, só as páginas de referência (já no cache da ablação)
                res = ocr.executar_lote(catalogo.paginas_referencia(), [cfg], True,
                                        workers=args.workers, force=False, raiz=raiz)  # fmt: skip
                _gravar_metricas(raiz, cfg, True, res)
            qualitativa.candidatos(final, raiz=raiz)
            qualitativa.orientacao_paginas(raiz, force=True)  # OSD × pauta
    except (
        preparar.EntradaInvalida,
        preparar.ModeloInvalido,
        MascaraAusente,
        ReferenciaInvalida,
        ValueError,
        FileNotFoundError,
    ) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
