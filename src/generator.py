from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Protocol

import requests


@dataclass
class GenerationContext:
    question: str
    history: list[dict[str, str]]
    retrieved_chunks: list[dict[str, str]]


class Generator(Protocol):
    def generate(self, context: GenerationContext) -> str:
        ...


class ExtractiveGenerator:
    """Offline-safe generator used for tests and local fallback."""

    def generate(self, context: GenerationContext) -> str:
        if not context.retrieved_chunks:
            return "I could not find a confident answer in the local knowledge base."

        keywords = _question_terms(context.question)
        candidates: list[tuple[float, str]] = []

        for chunk_rank, chunk in enumerate(context.retrieved_chunks):
            base_score = float(chunk.get("score", 0.0)) - (chunk_rank * 0.05)
            for sentence_index, sentence in enumerate(_sentences(chunk["text"])):
                token_matches = len(_sentence_terms(sentence) & keywords)
                score = base_score + (token_matches * 0.35) - (sentence_index * 0.02)
                candidates.append((score, sentence))

        ranked_sentences = [sentence for _, sentence in sorted(candidates, reverse=True)]
        selected = _pick_best_sentences(ranked_sentences)
        if not selected:
            selected = _pick_best_sentences(_sentences(context.retrieved_chunks[0]["text"]))

        body = " ".join(selected[:2]).strip()
        if not body:
            return "I could not find a confident answer in the local knowledge base."
        return f"Based on the knowledge base, {body}"


class OllamaGenerator:
    def __init__(self, base_url: str, model: str, timeout: int = 90) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def generate(self, context: GenerationContext) -> str:
        history_block = "\n".join(
            f"{item['kind'].upper()}: {item['content']}" for item in context.history
        )
        retrieved = "\n\n".join(
            f"[{chunk['doc_name']}] {chunk['text']}" for chunk in context.retrieved_chunks
        )
        prompt = f"""You are a concise Telegram bot.
Use only the provided context. If the answer is not in the context, say so clearly.

Conversation history:
{history_block or "(none)"}

Retrieved context:
{retrieved or "(none)"}

User question:
{context.question}

Answer in 4-7 sentences and keep it friendly.
"""
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        return payload.get("response", "").strip() or "I could not generate an answer."

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore


class OpenAIGenerator:
    def __init__(self, api_key: str, model: str) -> None:
        if OpenAI is None:
            raise RuntimeError("openai package is not installed.")
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def generate(self, context: GenerationContext) -> str:
        history_block = "\n".join(
            f"{item['kind'].upper()}: {item['content']}" for item in context.history
        )
        retrieved = "\n\n".join(
            f"[{chunk['doc_name']}] {chunk['text']}" for chunk in context.retrieved_chunks
        )
        prompt = f"""Use only the context below to answer the user.
If the answer is not grounded in the context, say that you do not know.

Conversation history:
{history_block or "(none)"}

Retrieved context:
{retrieved or "(none)"}

Question:
{context.question}
"""
        response = self.client.responses.create(
            model=self.model,
            input=prompt,
        )
        return response.output_text.strip()


_QUESTION_STOPWORDS = {
    "a", "an", "and", "are", "be", "can", "could", "do", "does", "for", "how", "i",
    "in", "is", "it", "me", "of", "on", "or", "please", "should", "tell", "the",
    "their", "there", "they", "this", "to", "us", "we", "what", "when", "where",
    "which", "who", "why", "with", "would", "you", "your",
}


def _plain_text(text: str) -> str:
    cleaned_lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if raw_line.lstrip().startswith("#"):
            continue
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = re.sub(r"^[*\-+]\s+", "", line)
        cleaned_lines.append(line)
    return re.sub(r"\s+", " ", " ".join(cleaned_lines)).strip()


def _sentences(text: str) -> list[str]:
    plain = _plain_text(text)
    if not plain:
        return []
    parts = re.split(r"(?<=[.!?])\s+", plain)
    return [part.strip() for part in parts if len(part.strip()) >= 20]


def _question_terms(question: str) -> set[str]:
    tokens = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", question.lower())
    return {token for token in tokens if token not in _QUESTION_STOPWORDS}


def _sentence_terms(sentence: str) -> set[str]:
    return set(re.findall(r"[A-Za-z][A-Za-z\-]{2,}", sentence.lower()))


def _pick_best_sentences(sentences: list[str], limit: int = 2) -> list[str]:
    selected: list[str] = []
    seen = set()
    for sentence in sentences:
        normalized = sentence.strip()
        if not normalized:
            continue
        dedupe_key = normalized.lower()
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        selected.append(normalized)
        if len(selected) >= limit:
            break
    return selected
