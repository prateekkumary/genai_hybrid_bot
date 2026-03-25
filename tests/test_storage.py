from pathlib import Path

from src.storage import SQLiteStore


def test_history_keeps_last_three_entries(tmp_path: Path):
    store = SQLiteStore(tmp_path / "bot.db")
    for idx in range(5):
        store.add_history(user_id=42, kind="user", content=f"item-{idx}", max_history=3)

    history = store.get_history(42, limit=10)
    assert len(history) == 3
    assert history[0]["content"] == "item-2"
    assert history[-1]["content"] == "item-4"
