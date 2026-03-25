# Hybrid Telegram Bot - Mini RAG + Vision Captioning

This project is a lightweight GenAI Telegram bot built to satisfy the assignment brief in the uploaded document. It supports both text Q&A over a small local knowledge base and image captioning, so it covers the "Mini-RAG Telegram Bot" and "Vision Captioning Bot" variants in one clean implementation.

## Features

- `/ask <query>` - retrieves top matching chunks from local Markdown or text files and answers with source snippets
- `/image` - arms the bot for the next uploaded image and returns a caption plus 3 tags
- `/help` - shows usage instructions
- `/summarize` - summarizes the most recent interactions for that user
- BLIP captioning with automatic mock fallback if the local vision stack is unavailable
- Small SQLite-backed cache for:
  - document embeddings
  - exact query answers
  - image caption results
  - last 3 user interactions
- Modular design with separable RAG, generation, storage, and vision components
- Safe offline fallback:
  - extractive answer generation if no API or Ollama is configured
  - simple deterministic embedder if `sentence-transformers` is unavailable
  - mock image caption backend for smoke tests

## Why this design

The assignment asks for a lightweight system with sensible architecture, minimal dependencies, and clear data flow. I used:

- **Telegram + python-telegram-bot** for a clean command-based UX
- **SentenceTransformers (`all-MiniLM-L6-v2`)** for small local embeddings
- **SQLite** for compact local persistence with zero extra infrastructure
- **BLIP** for open-source image captioning
- **Pluggable generator** so the project can run with:
  - `ollama` locally
  - `openai` if an API key is available
  - `extractive` fallback with no external model

This keeps the footprint small while still satisfying both text and vision requirements.

## Project Structure

```text
genai_hybrid_bot/
├── app.py
├── requirements.txt
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── docs/
│   └── kb/
│       ├── company_policies.md
│       ├── engineering_faq.md
│       ├── onboarding_guide.md
│       ├── recipe_notes.md
│       └── travel_reimbursement.md
├── demo/
│   ├── architecture.png
│   ├── demo_ask.png
│   └── demo_image.png
├── src/
│   ├── bot.py
│   ├── config.py
│   ├── generator.py
│   ├── rag.py
│   ├── storage.py
│   ├── utils.py
│   └── vision.py
└── tests/
    ├── conftest.py
    ├── test_rag.py
    ├── test_storage.py
    └── test_vision.py
```

## Commands

### `/help`
Shows usage instructions.

### `/ask <query>`
Searches the local knowledge base, retrieves top-k chunks, builds a prompt, and returns:
1. a concise answer
2. source snippets with scores

Example:

```text
/ask How many leave days do employees get?
```

### `/image`
Send `/image`, then upload a photo. The bot returns:
- a short caption
- 3 tags

You can also upload a photo with the caption `/image`.

### `/summarize`
Summarizes the last 3 recorded interactions for that user.

## System Flow

### Text / RAG path

1. Load `.md` and `.txt` documents from `docs/kb`
2. Split each file into chunks
3. Embed chunks and store them in SQLite
4. On `/ask`, embed the query
5. Retrieve top-k chunks by cosine similarity
6. Build a grounded prompt with source text
7. Generate a response with:
   - Ollama, or
   - OpenAI, or
   - extractive fallback
8. Return answer + source snippets

### Image path

1. User sends `/image`
2. User uploads a photo
3. Bot downloads it locally
4. BLIP generates a caption
5. Simple keyword extraction returns 3 tags
6. Bot replies with caption + tags
7. Caption is cached by image hash

## Local Setup

### 1) Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

This installs the bot dependencies, `torch` for the BLIP captioning path, and `pytest` for the included smoke tests.

### 3) Create environment file

```bash
cp .env.example .env
```

Fill in at least:

```env
TELEGRAM_BOT_TOKEN=your_token_here
```

Optional:
- set `LLM_BACKEND=ollama` and start Ollama locally
- set `LLM_BACKEND=openai` and provide `OPENAI_API_KEY`
- leave `LLM_BACKEND=extractive` for a no-network fallback
- set `CAPTION_BACKEND=mock` if you want to test image flow without loading BLIP

### 4) Run the bot

```bash
python app.py
```

## Docker

```bash
docker compose up --build
```

## Suggested Model Choices

### Embeddings
- `sentence-transformers/all-MiniLM-L6-v2`
  - small
  - fast
  - strong enough for a tiny assignment-sized corpus

### LLM
- Default for the repo: `extractive` fallback
- Better local option: `ollama` with `llama3.2:3b`
- Optional hosted option: OpenAI with a small chat model

### Vision
- `Salesforce/blip-image-captioning-base`
  - lightweight enough for a local demo
  - easy to use from Hugging Face transformers
  - requires `torch`, which is included in `requirements.txt`

## Design Trade-offs

- I used **SQLite** instead of a separate vector DB because the corpus is tiny and the assignment explicitly allows local SQLite.
- I kept retrieval simple and transparent instead of adding a large framework.
- I included **source snippets** because grounded answers are more trustworthy and easier to demo.
- I added **history awareness** and **caching** because they were listed as optional improvements and they are easy wins for UX and efficiency.

## Smoke Tests

Run unit tests:

```bash
python -m pytest -q
```

The included tests validate:
- indexing and retrieval over the local documents
- history truncation to the last 3 messages
- image caption caching and BLIP fallback behavior

## Demo Assets

The `demo/` folder includes:
- `architecture.png` - simple design diagram
- `demo_ask.png` - sample ask interaction
- `demo_image.png` - sample image interaction

These are lightweight submission assets for the assignment.

## Example Queries

```text
/ask How many leave days do employees receive?
/ask What is required for production access?
/ask When should travel claims be submitted?
```

## Notes for Reviewers

- The bot is intentionally modular so each subsystem can be evaluated independently.
- If heavy local models are not available, the fallback modes still let the bot run and be demonstrated end-to-end.
- This makes the repo easier to review, test, and extend without changing the public interface.
