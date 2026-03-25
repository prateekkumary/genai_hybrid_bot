from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def chunk_text(text: str, chunk_size: int = 550, overlap: int = 80) -> list[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []

    words = clean.split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(words):
            break
        start = max(0, end - overlap)
    return chunks


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    denom = (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


_STOPWORDS = {
    "a", "an", "and", "the", "to", "is", "are", "of", "in", "on", "with", "for", "at",
    "by", "this", "that", "these", "those", "image", "photo", "shows", "showing",
    "there", "appears", "appearing", "some", "many", "few", "from", "into", "over",
    "under", "it", "its", "be", "as", "or", "caption", "contains", "near"
}


def extract_keywords(text: str, limit: int = 3) -> list[str]:
    tokens = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", text.lower())
    ranked: list[str] = []
    seen = set()
    for token in tokens:
        if token in _STOPWORDS or token in seen:
            continue
        seen.add(token)
        ranked.append(token)
        if len(ranked) >= limit:
            break
    if not ranked:
        return ["general", "image", "scene"][:limit]
    return ranked


def compact_snippet(text: str, limit: int = 180) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def recent_items(items: Iterable[str], limit: int) -> list[str]:
    seq = list(items)
    return seq[-limit:]
