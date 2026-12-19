"""Embeddings: transformar texto em vetores, para que "parecido" vire "próximo".

A Claude API não tem endpoint de embeddings, então o embedder é uma peça separada e
intercambiável. Para começar sem dependências nem custo, há um `HashingEmbedder`: ele só conta
palavras (bag-of-words com hashing), então entende *termos iguais*, não *significado*.
Trocar por um modelo de embeddings de verdade é um dos primeiros passos do roadmap.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

_WORD = re.compile(r"\w+", re.UNICODE)


class Embedder(Protocol):
    """Qualquer objeto com este método serve como embedder."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Embedder "de brinquedo": determinístico, offline e grátis. Ótimo para testes."""

    def __init__(self, dimensions: int = 512) -> None:
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in _WORD.findall(text.lower()):
            # md5 (e não `hash()`) para o resultado ser igual entre execuções do Python.
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions
            vector[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


# TODO(estudo): implementar um embedder semântico, por exemplo:
#   - local, com `sentence-transformers` (ex.: "all-MiniLM-L6-v2"), sem custo de API;
#   - via API, com Voyage AI (`voyageai`), recomendado na documentação da Anthropic.
# Depois, compare os dois com o HashingEmbedder usando as perguntas de avaliação (roadmap).
