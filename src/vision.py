from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image

from .storage import SQLiteStore
from .utils import extract_keywords, sha256_file


logger = logging.getLogger(__name__)


class MockCaptioner:
    def describe(self, image_path: Path) -> tuple[str, list[str]]:
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        caption = (
            f"An uploaded image with resolution {width}x{height}. "
            "The mock captioner is enabled, so this is a placeholder description."
        )
        return caption, ["uploaded", "image", "placeholder"]


try:
    from transformers import BlipForConditionalGeneration, BlipProcessor
except Exception:  # pragma: no cover
    BlipForConditionalGeneration = None  # type: ignore
    BlipProcessor = None  # type: ignore


class BlipCaptioner:
    def __init__(self, model_name: str) -> None:
        if BlipProcessor is None or BlipForConditionalGeneration is None:
            raise RuntimeError("transformers is not installed or BLIP classes are unavailable.")
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name)

    def describe(self, image_path: Path) -> tuple[str, list[str]]:
        raw_image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=raw_image, return_tensors="pt")
        out = self.model.generate(**inputs, max_new_tokens=40)
        caption = self.processor.decode(out[0], skip_special_tokens=True).strip()
        tags = extract_keywords(caption, limit=3)
        return caption, tags


class VisionService:
    def __init__(self, store: SQLiteStore, backend: str, model_name: str) -> None:
        self.store = store
        self.configured_backend = backend
        self.active_backend = backend
        self.model_name = model_name
        self._captioner = None

    def _cache_key(self, image_hash: str, backend: str) -> str:
        return f"{backend}:{self.model_name}:{image_hash}"

    def _get_captioner(self):
        if self._captioner is None:
            if self.configured_backend == "mock":
                self._captioner = MockCaptioner()
                self.active_backend = "mock"
            else:
                try:
                    self._captioner = BlipCaptioner(self.model_name)
                    self.active_backend = "blip"
                except Exception as exc:
                    logger.warning(
                        "Falling back to MockCaptioner because %s backend failed: %s",
                        self.configured_backend,
                        exc,
                    )
                    self._captioner = MockCaptioner()
                    self.active_backend = "mock"
        return self._captioner

    def describe(self, image_path: Path) -> tuple[str, list[str], bool]:
        image_hash = sha256_file(image_path)
        requested_cache_key = self._cache_key(image_hash, self.configured_backend)
        cached = self.store.get_image_cache(requested_cache_key)
        if cached is not None:
            caption, tags = cached
            return caption, tags, True

        captioner = self._get_captioner()
        active_cache_key = self._cache_key(image_hash, self.active_backend)
        if active_cache_key != requested_cache_key:
            cached = self.store.get_image_cache(active_cache_key)
            if cached is not None:
                caption, tags = cached
                return caption, tags, True

        caption, tags = captioner.describe(image_path)
        self.store.set_image_cache(active_cache_key, caption, tags)
        return caption, tags, False
