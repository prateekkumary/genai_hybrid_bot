from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .utils import ensure_parent_dir


@dataclass
class StoredChunk:
    doc_id: str
    doc_name: str
    chunk_index: int
    chunk_text: str
    embedding: list[float]


class SQLiteStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        ensure_parent_dir(db_path)
        self._init_db()

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    doc_id TEXT PRIMARY KEY,
                    doc_name TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    chunk_text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS query_cache (
                    query TEXT PRIMARY KEY,
                    answer TEXT NOT NULL,
                    sources_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS image_cache (
                    image_hash TEXT PRIMARY KEY,
                    caption TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_history (
                    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def clear_embeddings(self) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM embeddings")

    def put_embeddings(self, chunks: list[StoredChunk]) -> None:
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO embeddings
                (doc_id, doc_name, chunk_index, chunk_text, embedding_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.doc_id,
                        chunk.doc_name,
                        chunk.chunk_index,
                        chunk.chunk_text,
                        json.dumps(chunk.embedding),
                    )
                    for chunk in chunks
                ],
            )

    def get_embeddings(self) -> list[StoredChunk]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT doc_id, doc_name, chunk_index, chunk_text, embedding_json
                FROM embeddings
                ORDER BY doc_name, chunk_index
                """
            ).fetchall()
        return [
            StoredChunk(
                doc_id=row["doc_id"],
                doc_name=row["doc_name"],
                chunk_index=row["chunk_index"],
                chunk_text=row["chunk_text"],
                embedding=json.loads(row["embedding_json"]),
            )
            for row in rows
        ]

    def get_query_cache(self, query: str) -> tuple[str, list[dict[str, Any]]] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT answer, sources_json FROM query_cache WHERE query = ?",
                (query,),
            ).fetchone()
        if row is None:
            return None
        return row["answer"], json.loads(row["sources_json"])

    def set_query_cache(self, query: str, answer: str, sources: list[dict[str, Any]]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO query_cache
                (query, answer, sources_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (query, answer, json.dumps(sources), _now()),
            )

    def get_image_cache(self, image_hash: str) -> tuple[str, list[str]] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT caption, tags_json FROM image_cache WHERE image_hash = ?",
                (image_hash,),
            ).fetchone()
        if row is None:
            return None
        return row["caption"], json.loads(row["tags_json"])

    def set_image_cache(self, image_hash: str, caption: str, tags: list[str]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO image_cache
                (image_hash, caption, tags_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (image_hash, caption, json.dumps(tags), _now()),
            )

    def add_history(self, user_id: int, kind: str, content: str, max_history: int = 3) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO user_history (user_id, kind, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (user_id, kind, content, _now()),
            )
            rows = conn.execute(
                """
                SELECT row_id FROM user_history
                WHERE user_id = ?
                ORDER BY row_id DESC
                """,
                (user_id,),
            ).fetchall()
            overflow = rows[max_history:]
            if overflow:
                conn.executemany(
                    "DELETE FROM user_history WHERE row_id = ?",
                    [(row["row_id"],) for row in overflow],
                )

    def get_history(self, user_id: int, limit: int = 3) -> list[dict[str, str]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT kind, content, created_at
                FROM user_history
                WHERE user_id = ?
                ORDER BY row_id DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        result = [{"kind": row["kind"], "content": row["content"], "created_at": row["created_at"]} for row in rows]
        result.reverse()
        return result

    def set_meta(self, key: str, value: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                (key, value),
            )

    def get_meta(self, key: str) -> str | None:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
