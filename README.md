# Análise do Tesseract OCR

Código usado para rodar o Tesseract nas fotos das atividades manuscritas, medir CER e WER
contra a transcrição de referência e comparar 96 configurações (modelo, motor, segmentação,
pré-processamento e escala) com validação cruzada.

## Requisitos

- Python 3.11 ou mais novo
- Tesseract 5 no PATH
- `pdfimages` (Poppler), para extrair as fotos dos PDFs

## Instalação

```
python -m venv .venv
.venv\Scripts\activate          # no Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Uso

Rodar na raiz do projeto. As entradas já estão no repositório:

- `atividades/`: os 5 PDFs com as fotos das atividades;
- `dados/referencias/hiperparametrizacao.md`: a transcrição de referência das 3 páginas
  da Atividade - Hiperparametrização, usada no CER e no WER;
- `dados/regioes_excluidas.json`: as regiões dessas páginas que não são texto manuscrito
  (espiral, rodapé impresso, fundo da mesa) e ficam cobertas na avaliação.

```
python -m ocrtcc tudo          # executa todas as etapas abaixo em sequência

python -m ocrtcc preparar      # extrai as fotos dos PDFs para dados/imagens
python -m ocrtcc modelos       # baixa os modelos best, fast e standard (por) e confere o SHA-256
python -m ocrtcc ablacao       # avalia as 96 configurações e faz a validação cruzada
python -m ocrtcc ocr --config fast-oem1-psm3-pre_bin-x0.5   # OCR das 15 fotos com uma configuração
python -m ocrtcc qualitativa   # lista candidatos a exemplos de erro
```

As saídas ficam em `saidas/`: o texto e o TSV de cada página, as métricas em CSV e a
configuração escolhida em `saidas/config_final.json`.

## Módulos

| Módulo | O que faz |
|---|---|
| `catalogo.py` | atividades, páginas e modelos usados |
| `preparar.py` | extrai as fotos dos PDFs, baixa e confere os modelos |
| `pauta.py` | detecta as linhas da pauta do caderno |
| `preprocess.py` | binarização, pré-processamento completo, escala e máscara |
| `ocr.py` | chama o Tesseract com cada configuração e guarda o resultado em cache |
| `metricas.py` | normalização, alinhamento de Levenshtein, CER e WER |
| `ablacao.py` | grade de configurações, validação cruzada e efeito de cada fator |
| `qualitativa.py` | confusões de caracteres, confiança × acerto, exemplos de erro |
