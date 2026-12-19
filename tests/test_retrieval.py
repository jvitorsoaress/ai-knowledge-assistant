"""Testes de embeddings, vector store e recuperação. Não chamam a API."""

import pytest

from ai_knowledge_assistant.embeddings import HashingEmbedder
from ai_knowledge_assistant.ingestion import Chunk
from ai_knowledge_assistant.rag import KnowledgeAssistant
from ai_knowledge_assistant.vector_store import InMemoryVectorStore, _cosine

TODO_SEARCH = pytest.mark.skip(reason="TODO(estudo): implemente InMemoryVectorStore.search e remova este skip")


def _store_with(*texts: str) -> InMemoryVectorStore:
    embedder = HashingEmbedder()
    chunks = [Chunk(id=f"doc#{i}", source="doc", text=t) for i, t in enumerate(texts)]
    store = InMemoryVectorStore()
    store.add(chunks, embedder.embed(list(texts)))
    return store


# Exemplo pronto: `_cosine` já está implementada. Use estes testes como modelo para os seus.
@pytest.mark.parametrize(
    "a, b, expected",
    [
        ([1, 0], [1, 0], 1.0),  # mesma direção
        ([1, 0], [0, 1], 0.0),  # perpendiculares
        ([1, 1], [1, 0], 0.7071),  # parecidos
        ([0, 0], [1, 0], 0.0),  # vetor zerado não quebra
    ],
)
def test_cosine(a, b, expected):
    assert _cosine(a, b) == pytest.approx(expected, abs=1e-4)


def test_hashing_embedder_is_deterministic_and_normalized():
    [a] = HashingEmbedder().embed(["férias e reembolso"])
    [b] = HashingEmbedder().embed(["férias e reembolso"])
    assert a == b
    assert sum(v * v for v in a) == pytest.approx(1.0)


@TODO_SEARCH
def test_retrieve_returns_most_similar_chunk_first():
    store = _store_with("política de férias da empresa", "como configurar a VPN")
    hits = KnowledgeAssistant(store=store).retrieve("como acessar a VPN?", top_k=2)
    assert hits[0].chunk.text == "como configurar a VPN"
    assert hits[0].score >= hits[-1].score


@TODO_SEARCH
def test_retrieve_respects_top_k():
    store = _store_with("a VPN", "VPN de novo", "mais VPN")
    assert len(KnowledgeAssistant(store=store).retrieve("VPN", top_k=2)) == 2


@TODO_SEARCH
def test_retrieve_ignores_chunks_with_zero_similarity():
    store = _store_with("política de férias")
    assert KnowledgeAssistant(store=store).retrieve("kubernetes", top_k=5) == []


def test_store_round_trip(tmp_path):
    store = _store_with("um", "dois")
    path = tmp_path / "index.json"
    store.save(path)
    assert len(InMemoryVectorStore.load(path)) == 2
