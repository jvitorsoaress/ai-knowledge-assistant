"""Configuração, lida de variáveis de ambiente (ou de um arquivo .env)."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    model: str = os.getenv("KB_MODEL", "claude-opus-5-5")
    effort: str = os.getenv("KB_EFFORT", "medium")
    index_path: str = os.getenv("KB_INDEX_PATH", ".index/index.json")
    chunk_size: int = int(os.getenv("KB_CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("KB_CHUNK_OVERLAP", "100"))
    top_k: int = int(os.getenv("KB_TOP_K", "4"))
    max_tokens: int = 16000


settings = Settings()
