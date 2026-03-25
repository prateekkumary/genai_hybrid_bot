from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass(frozen=True)
class Settings:
    telegram_bot_token: str
    bot_name: str
    kb_dir: Path
    db_path: Path
    top_k: int
    max_history: int
    embed_model: str
    llm_backend: str
    ollama_base_url: str
    ollama_model: str
    openai_api_key: str | None
    openai_model: str
    caption_backend: str
    caption_model: str
    force_reindex: bool

    @classmethod
    def load(cls) -> "Settings":
        load_dotenv()
        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        return cls(
            telegram_bot_token=token,
            bot_name=os.getenv("BOT_NAME", "Hybrid RAG + Vision Bot"),
            kb_dir=Path(os.getenv("KB_DIR", "docs/kb")),
            db_path=Path(os.getenv("DB_PATH", "data/bot.db")),
            top_k=int(os.getenv("TOP_K", "3")),
            max_history=int(os.getenv("MAX_HISTORY", "3")),
            embed_model=os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
            llm_backend=os.getenv("LLM_BACKEND", "extractive").strip().lower(),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            caption_backend=os.getenv("CAPTION_BACKEND", "blip").strip().lower(),
            caption_model=os.getenv("CAPTION_MODEL", "Salesforce/blip-image-captioning-base"),
            force_reindex=_as_bool(os.getenv("FORCE_REINDEX"), False),
        )
