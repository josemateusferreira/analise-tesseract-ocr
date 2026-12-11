"""Fonte única das atividades, páginas, referência, dobras da validação cruzada e modelos."""

from dataclasses import dataclass
from typing import NamedTuple


@dataclass(frozen=True)
class Atividade:
    nome: str  # nome no enunciado
    slug: str  # ASCII, usado nas pastas de saída
    pdf: str  # nome do arquivo em atividades/
    paginas: int


class PaginaId(NamedTuple):
    atividade: str  # slug
    numero: int  # página no PDF, a partir de 1


@dataclass(frozen=True)
class Modelo:
    repo: str
    commit: str
    sha256: str

    @property
    def url(self) -> str:
        return (
            f"https://raw.githubusercontent.com/tesseract-ocr/{self.repo}/{self.commit}"
            "/por.traineddata"
        )


ATIVIDADES: list[Atividade] = [
    Atividade("Atividade - Introdução", "introducao", "introdução.pdf", 4),
    Atividade("Atividade - Playground", "playground", "playground.pdf", 3),
    Atividade(
        "Atividade - Hiperparametrização", "hiperparametrizacao", "Hiperparametrização.pdf", 3
    ),
    Atividade("Atividade - Convolução", "convolucao", "Convolução.pdf", 3),
    Atividade("Atividade - Redes Recorrentes", "redes_recorrentes", "redes recorrentes.pdf", 2),
]

# Única atividade com transcrição de referência.
ATIVIDADE_REFERENCIA = "hiperparametrizacao"

MODELOS: dict[str, Modelo] = {
    "best": Modelo(
        "tessdata_best",
        "9ddc24e750eec0994223a9edc3fcb434a2244f3b",
        "711de9dbb8052067bd42f16b9119967f30bada80d57e2ef24f65d09f531adb04",
    ),
    "fast": Modelo(
        "tessdata_fast",
        "923915d4ced2a7235221788285785a29c4a42d4a",
        "c4932b937207a9514b7514d518b931a99938c02a28a5a5a553f8599ed58b7deb",
    ),
    "standard": Modelo(
        "tessdata",
        "d87b3cbc75555bd3282e0cadab5e159e2d468396",
        "016c6a371bb1e4c48fe521908cf3ba3d751fade0ab846ad5d4086b563f5c528c",
    ),
}


def paginas() -> list[PaginaId]:
    """Todas as 15 páginas, na ordem do catálogo."""
    return [PaginaId(a.slug, n) for a in ATIVIDADES for n in range(1, a.paginas + 1)]


def paginas_referencia() -> list[PaginaId]:
    """Páginas da atividade de referência, as únicas com CER/WER."""
    return [p for p in paginas() if p.atividade == ATIVIDADE_REFERENCIA]


class Dobra(NamedTuple):
    avaliada: PaginaId  # página deixada de fora da escolha
    escolha: tuple[PaginaId, PaginaId]  # páginas usadas para escolher a configuração


def dobras() -> list[Dobra]:
    """Validação cruzada deixando uma página de referência de fora."""
    refs = paginas_referencia()
    return [Dobra(p, tuple(q for q in refs if q != p)) for p in refs]
