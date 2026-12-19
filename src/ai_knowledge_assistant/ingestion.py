"""Ingestão: carregar documentos do disco e quebrá-los em chunks.

Por que chunking? O modelo responde melhor com poucos trechos relevantes do que com documentos
inteiros, e a busca vetorial funciona melhor com textos curtos e focados. O tamanho do chunk é
um dos parâmetros que mais afetam a qualidade de um RAG: vale experimentar.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SUPPORTED_SUFFIXES = {".md", ".txt"}  # TODO(estudo): suportar PDF, HTML, ...


@dataclass(frozen=True)
class Document:
    source: str  # caminho do arquivo (vira a "fonte" citada na resposta)
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str  # ex.: "docs/faq.md#3"
    source: str
    text: str


def load_documents(root: str | Path) -> list[Document]:
    """Lê todos os arquivos suportados dentro de `root` (recursivamente)."""
    root = Path(root)
    docs = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                docs.append(Document(source=path.as_posix(), text=text))
    return docs


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Janela deslizante de tamanho fixo (em caracteres) com sobreposição.

    É a estratégia mais simples possível. Ela corta frases e parágrafos ao meio, e a
    sobreposição existe justamente para reduzir esse problema.

    Exemplo do resultado esperado (size=4, overlap=1, ou seja, a janela anda 3 por vez):

        "abcdefghij"  →  ["abcd", "defg", "ghij"]
         ^^^^               0..4
            ^^^^            3..7   ← "d" se repete: é a sobreposição
               ^^^^         6..10

    Outros casos que os testes cobrem:
        - texto menor que `size` → um único chunk: chunk_text("olá", 100, 10) == ["olá"]
        - pedaços vazios (só espaços) não entram na lista
        - o último pedaço pode ser menor que `size`, e o loop para quando a janela chega ao fim
    """
    if size <= 0:
        raise ValueError("size deve ser > 0")
    if not 0 <= overlap < size:
        raise ValueError("overlap deve estar entre 0 e size - 1")

    # TODO(estudo): implemente a janela deslizante.
    #   - O passo da janela é `size - overlap`.
    #   - Fatiar string em Python: text[inicio:fim] (não dá erro se `fim` passar do tamanho).
    #   - Use `.strip()` em cada pedaço e descarte os vazios.
    #   - Depois de funcionar: remova os `skip` em tests/test_ingestion.py e rode `pytest`.
    #   - Depois, compare com chunking por parágrafo/título do Markdown (Fase 1 do roadmap).
    raise NotImplementedError("TODO(estudo): implemente chunk_text em ingestion.py")


def chunk_documents(docs: list[Document], size: int, overlap: int) -> list[Chunk]:
    return [
        Chunk(id=f"{doc.source}#{i}", source=doc.source, text=piece)
        for doc in docs
        for i, piece in enumerate(chunk_text(doc.text, size, overlap))
    ]
