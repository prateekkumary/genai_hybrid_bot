from pathlib import Path

from PIL import Image

from src import vision as vision_module
from src.storage import SQLiteStore
from src.vision import VisionService


def _write_sample_image(path: Path) -> None:
    Image.new("RGB", (16, 8), color="navy").save(path)


def test_mock_vision_caches_results(tmp_path: Path):
    image_path = tmp_path / "sample.png"
    _write_sample_image(image_path)

    store = SQLiteStore(tmp_path / "bot.db")
    vision = VisionService(store=store, backend="mock", model_name="unused")

    caption, tags, cached = vision.describe(image_path)
    assert "16x8" in caption
    assert tags == ["uploaded", "image", "placeholder"]
    assert cached is False
    assert vision.active_backend == "mock"

    _, _, cached_again = vision.describe(image_path)
    assert cached_again is True


def test_blip_falls_back_to_mock_when_captioner_init_fails(tmp_path: Path, monkeypatch):
    image_path = tmp_path / "sample.png"
    _write_sample_image(image_path)

    store = SQLiteStore(tmp_path / "bot.db")

    class BrokenCaptioner:
        def __init__(self, model_name: str) -> None:
            raise RuntimeError("broken backend")

    monkeypatch.setattr(vision_module, "BlipCaptioner", BrokenCaptioner)

    vision = VisionService(store=store, backend="blip", model_name="broken")
    caption, tags, cached = vision.describe(image_path)

    assert cached is False
    assert vision.active_backend == "mock"
    assert "placeholder" in caption.lower()
    assert tags == ["uploaded", "image", "placeholder"]


def test_switching_from_mock_to_blip_does_not_reuse_mock_cache(tmp_path: Path, monkeypatch):
    image_path = tmp_path / "sample.png"
    _write_sample_image(image_path)
    store = SQLiteStore(tmp_path / "bot.db")

    mock_vision = VisionService(store=store, backend="mock", model_name="shared-model")
    _, _, mock_cached = mock_vision.describe(image_path)
    assert mock_cached is False

    class FakeBlipCaptioner:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def describe(self, image_path: Path) -> tuple[str, list[str]]:
            return "a person standing beside a vehicle", ["person", "standing", "vehicle"]

    monkeypatch.setattr(vision_module, "BlipCaptioner", FakeBlipCaptioner)

    blip_vision = VisionService(store=store, backend="blip", model_name="shared-model")
    caption, tags, cached = blip_vision.describe(image_path)

    assert cached is False
    assert caption == "a person standing beside a vehicle"
    assert tags == ["person", "standing", "vehicle"]
