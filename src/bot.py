from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from .config import Settings
from .generator import ExtractiveGenerator, OllamaGenerator, OpenAIGenerator
from .rag import MiniRAG, SentenceTransformerEmbedder, SimpleHashEmbedder
from .storage import SQLiteStore
from .vision import VisionService

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def build_services(settings: Settings):
    store = SQLiteStore(settings.db_path)

    if settings.llm_backend == "ollama":
        generator = OllamaGenerator(settings.ollama_base_url, settings.ollama_model)
    elif settings.llm_backend == "openai" and settings.openai_api_key:
        generator = OpenAIGenerator(settings.openai_api_key, settings.openai_model)
    else:
        generator = ExtractiveGenerator()

    try:
        embedder = SentenceTransformerEmbedder(settings.embed_model)
    except Exception as exc:
        logger.warning("Falling back to SimpleHashEmbedder because sentence-transformers failed: %s", exc)
        embedder = SimpleHashEmbedder()

    rag = MiniRAG(
        kb_dir=settings.kb_dir,
        store=store,
        embedder=embedder,
        generator=generator,
        top_k=settings.top_k,
    )
    indexed = rag.index_documents(force=settings.force_reindex)
    logger.info("Indexed %s document chunks from %s", indexed, settings.kb_dir)

    vision = VisionService(
        store=store,
        backend=settings.caption_backend,
        model_name=settings.caption_model,
    )
    return store, rag, vision


def _format_sources(sources: list[dict[str, str]]) -> str:
    if not sources:
        return "\n\nSources: none"
    lines = ["\n\nSources:"]
    for item in sources[:2]:
        lines.append(f"- {item['doc_name']}: {item['snippet']}")
    return "\n".join(lines)


def _summarize_history_item(kind: str, content: str) -> str:
    text = " ".join(content.split()).strip()
    text = text.split("Sources:", 1)[0].strip()
    if kind == "user" and content == "[uploaded image]":
        return "Uploaded an image."
    if kind == "bot" and content.startswith("Caption:"):
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        caption = next((line.removeprefix("Caption:").strip() for line in lines if line.startswith("Caption:")), "")
        tags = next((line.removeprefix("Tags:").strip() for line in lines if line.startswith("Tags:")), "")
        if caption and tags:
            return f"Image result: {caption} ({tags})."
        if caption:
            return f"Image result: {caption}."
    if not text:
        return "No details recorded."
    if len(text) > 120:
        return text[:117].rstrip() + "..."
    return text


def _remember_media_group(bot_data: dict, media_group_id: str | None, limit: int = 25) -> None:
    if not media_group_id:
        return
    seen_groups = bot_data.setdefault("processed_media_groups", [])
    if media_group_id in seen_groups:
        return
    seen_groups.append(media_group_id)
    if len(seen_groups) > limit:
        del seen_groups[:-limit]


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = (
        "Available commands:\n"
        "/ask <query> - ask a question against the local knowledge base\n"
        "/image - send this command, then upload an image for captioning\n"
        "/summarize - summarize your recent bot interactions\n"
        "/help - show this message\n\n"
        "You can also attach an image with the caption /image."
    )
    if update.message:
        await update.message.reply_text(text)


async def ask_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    settings: Settings = context.application.bot_data["settings"]
    store: SQLiteStore = context.application.bot_data["store"]
    rag: MiniRAG = context.application.bot_data["rag"]

    query = " ".join(context.args).strip()
    if not query:
        await update.message.reply_text("Usage: /ask <your question>")
        return

    user_id = update.effective_user.id if update.effective_user else 0
    history = store.get_history(user_id, limit=settings.max_history)
    answer, sources = rag.answer(user_id=user_id, query=query, history=history)
    store.add_history(user_id, "user", query, max_history=settings.max_history)
    store.add_history(user_id, "bot", answer, max_history=settings.max_history)

    await update.message.reply_text(answer + _format_sources(sources))


async def image_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    user_id = update.effective_user.id if update.effective_user else 0
    context.application.bot_data.setdefault("awaiting_image", set()).add(user_id)
    await update.message.reply_text("Please upload an image now and I will caption it with 3 tags.")


async def summarize_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    settings: Settings = context.application.bot_data["settings"]
    store: SQLiteStore = context.application.bot_data["store"]
    user_id = update.effective_user.id if update.effective_user else 0
    history = store.get_history(user_id, limit=settings.max_history)
    if not history:
        await update.message.reply_text("I do not have recent interactions to summarize yet.")
        return

    summary_lines = ["Recent interaction summary:"]
    for item in history[-settings.max_history:]:
        label = "You" if item["kind"] == "user" else "Bot"
        summary_lines.append(f"- {label}: {_summarize_history_item(item['kind'], item['content'])}")
    await update.message.reply_text("\n".join(summary_lines))


async def photo_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None or not update.message.photo:
        return

    store: SQLiteStore = context.application.bot_data["store"]
    settings: Settings = context.application.bot_data["settings"]
    vision: VisionService = context.application.bot_data["vision"]
    awaiting = context.application.bot_data.setdefault("awaiting_image", set())
    processed_media_groups: list[str] = context.application.bot_data.setdefault("processed_media_groups", [])
    user_id = update.effective_user.id if update.effective_user else 0
    media_group_id = update.message.media_group_id

    if media_group_id and media_group_id in processed_media_groups:
        return

    is_image_flow = (
        user_id in awaiting
        or (update.message.caption and update.message.caption.strip().startswith("/image"))
    )
    if not is_image_flow:
        _remember_media_group(context.application.bot_data, media_group_id)
        await update.message.reply_text("Use /image before uploading a photo, or attach the image with caption /image.")
        return

    awaiting.discard(user_id)
    _remember_media_group(context.application.bot_data, media_group_id)

    photo = update.message.photo[-1]
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "upload.jpg"
        file = await context.bot.get_file(photo.file_id)
        await file.download_to_drive(custom_path=str(path))
        caption, tags, cached = vision.describe(path)

    reply = f"Caption: {caption}\nTags: {', '.join(tags)}"
    if cached:
        reply += "\n(Cache hit)"
    if vision.active_backend == "mock" and vision.configured_backend != "mock":
        reply += "\n(Mock caption fallback in use)"
    store.add_history(user_id, "user", "[uploaded image]", max_history=settings.max_history)
    store.add_history(user_id, "bot", reply, max_history=settings.max_history)
    await update.message.reply_text(reply)


async def fallback_text_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message:
        await update.message.reply_text("Try /help to see supported commands.")


def run_bot() -> None:
    settings = Settings.load()
    if not settings.telegram_bot_token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is missing. Add it to your environment or .env file.")

    store, rag, vision = build_services(settings)

    app = Application.builder().token(settings.telegram_bot_token).build()
    app.bot_data["settings"] = settings
    app.bot_data["store"] = store
    app.bot_data["rag"] = rag
    app.bot_data["vision"] = vision
    app.bot_data["awaiting_image"] = set()
    app.bot_data["processed_media_groups"] = []

    app.add_handler(CommandHandler(["start", "help"], help_command))
    app.add_handler(CommandHandler("ask", ask_command))
    app.add_handler(CommandHandler("image", image_command))
    app.add_handler(CommandHandler("summarize", summarize_command))
    app.add_handler(MessageHandler(filters.PHOTO, photo_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, fallback_text_handler))

    logger.info("Starting bot: %s", settings.bot_name)
    app.run_polling()
