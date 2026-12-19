"""Vector store em memória: guarda (chunk, vetor) e busca os mais parecidos por cosseno.

Feito "à mão" de propósito: são poucas linhas e mostram o que um banco vetorial faz por baixo.
A busca é linear (compara a pergunta com todos os chunks), o que é ótimo até alguns milhares
de chunks. TODO(estudo): trocar por Chroma, Qdrant ou pgvector e entender índices ANN (HNSW).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .ingestion import Chunk


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float  # similaridade de cosseno: 1.0 = idêntico, 0.0 = nada em comum


class InMemoryVectorStore:
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._vectors: list[list[float]] = []

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks e vectors precisam ter o mesmo tamanho")
        self._chunks.extend(chunks)
        self._vectors.extend(vectors)

    def search(self, query_vector: list[float], top_k: int) -> list[SearchHit]:
        """Retorna os `top_k` chunks mais parecidos com a pergunta, do maior score ao menor.

        Exemplo do resultado esperado, com 3 chunks guardados e top_k=2:

            score de cada chunk:  férias=0.10   VPN=0.82   reembolso=0.00
            retorno:              [SearchHit(VPN, 0.82), SearchHit(férias, 0.10)]

        Chunks com score 0 (nenhuma palavra em comum) não devem aparecer, mesmo que caibam no
        top_k: são irrelevantes e só gastariam tokens no prompt.
        """
        # TODO(estudo): implemente a busca.
        #   1. Para cada par (chunk, vetor), calcule o score com `_cosine` (já pronto, logo abaixo).
        #   2. Ordene do maior score para o menor.
        #   3. Fique com os `top_k` primeiros, descartando os de score 0.
        #   - Dica: `zip(self._chunks, self._vectors)` percorre os dois juntos.
        #   - Depois de funcionar: remova os `skip` em tests/test_retrieval.py e rode `pytest`.
        raise NotImplementedError("TODO(estudo): implemente InMemoryVectorStore.search em vector_store.py")

    # ------------------------------------------------------------------
    # Persistência simples em JSON (o índice pode ser recriado a qualquer momento)
    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = [{"chunk": asdict(c), "vector": v} for c, v in zip(self._chunks, self._vectors, strict=True)]
        path.write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> InMemoryVectorStore:
        store = cls()
        for item in json.loads(Path(path).read_text(encoding="utf-8")):
            store.add([Chunk(**item["chunk"])], [item["vector"]])
        return store


def _cosine(a: list[float], b: list[float]) -> float:
    """Similaridade de cosseno: o quanto dois vetores apontam para a mesma direção.

    Esta já vem pronta, como exemplo para a `search`. A fórmula é:

        cos(a, b) = (a · b) / (|a| * |b|)

        a · b = soma de a[i] * b[i]       (produto escalar)
        |a|   = raiz da soma de a[i]²     (tamanho do vetor)

    Exemplo com números pequenos:
        _cosine([1, 0], [1, 0]) == 1.0    mesma direção: idênticos
        _cosine([1, 0], [0, 1]) == 0.0    perpendiculares: nada em comum
        _cosine([1, 1], [1, 0]) ≈ 0.707   parecidos, mas não iguais
    """
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0
