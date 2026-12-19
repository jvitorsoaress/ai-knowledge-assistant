"""Testes de ingestão. Não chamam a API."""

import pytest

from ai_knowledge_assistant.ingestion import chunk_documents, chunk_text, load_documents

TODO_CHUNK = pytest.mark.skip(reason="TODO(estudo): implemente chunk_text e remova este skip")


@TODO_CHUNK
def test_chunk_text_respects_size_and_overlap():
    chunks = chunk_text("abcdefghij", size=4, overlap=1)
    assert chunks == ["abcd", "defg", "ghij"]


@TODO_CHUNK
def test_chunk_text_short_text_is_one_chunk():
    assert chunk_text("olá", size=100, overlap=10) == ["olá"]


@TODO_CHUNK
def test_chunk_text_skips_blank_pieces():
    assert chunk_text("abc" + " " * 10, size=4, overlap=0) == ["abc"]


@pytest.mark.parametrize("size, overlap", [(0, 0), (10, 10), (10, -1)])
def test_chunk_text_rejects_invalid_params(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("texto", size=size, overlap=overlap)


def test_load_documents(tmp_path):
    (tmp_path / "a.md").write_text("# Título\nConteúdo", encoding="utf-8")
    (tmp_path / "ignorado.bin").write_bytes(b"\x00\x01")
    (tmp_path / "vazio.txt").write_text("   ", encoding="utf-8")

    docs = load_documents(tmp_path)
    assert [d.source.endswith("a.md") for d in docs] == [True]


@TODO_CHUNK
def test_chunk_documents_builds_ids(tmp_path):
    (tmp_path / "a.md").write_text("# Título\nConteúdo", encoding="utf-8")
    chunks = chunk_documents(load_documents(tmp_path), size=100, overlap=0)
    assert len(chunks) == 1
    assert chunks[0].id.endswith("a.md#0")
