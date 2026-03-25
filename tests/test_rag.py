from pathlib import Path

from src.generator import ExtractiveGenerator
from src.rag import MiniRAG, SimpleHashEmbedder
from src.storage import SQLiteStore


def test_rag_pipeline_returns_relevant_doc(tmp_path: Path):
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    (kb_dir / "policy.md").write_text(
        "Vacation policy: employees receive 20 paid leave days each year.",
        encoding="utf-8",
    )
    (kb_dir / "faq.md").write_text(
        "VPN access requires multi-factor authentication and approval from IT.",
        encoding="utf-8",
    )

    db_path = tmp_path / "bot.db"
    store = SQLiteStore(db_path)
    rag = MiniRAG(
        kb_dir=kb_dir,
        store=store,
        embedder=SimpleHashEmbedder(),
        generator=ExtractiveGenerator(),
        top_k=2,
    )

    indexed = rag.index_documents(force=True)
    assert indexed >= 2

    answer, sources = rag.answer(user_id=1, query="How many leave days do employees get?", history=[])
    assert "knowledge base" in answer.lower()
    assert "#" not in answer
    assert "20 paid leave days" in answer
    assert sources
    assert any("policy.md" == src["doc_name"] for src in sources)
