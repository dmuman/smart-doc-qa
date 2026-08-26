# Smart Doc QA - AI Telegram Assistant

A production-ready, multi-tenant Telegram bot that allows users to upload PDF documents and ask questions about them. The system uses a **Retrieval-Augmented Generation (RAG)** pipeline powered entirely by local LLMs (via Ollama) to ensure 100% data privacy.

This project is built with a microservices architecture, focusing on scalability, clean system design, and advanced software engineering principles.

## Architecture & Tech Stack

The system consists of independent microservices running in Docker:

*   **UI / Client:** Telegram Bot built with `aiogram` 3.x (Thin client).
*   **API Gateway & Core Logic:** `FastAPI` for handling async requests, routing, and data flow.
*   **AI Orchestration:** `LangChain` for chunking, embedding, and RAG pipeline execution.
*   **Vector Database:** `ChromaDB` for storing and retrieving semantic embeddings.
*   **Relational Database:** `PostgreSQL` (via `asyncpg`, `SQLAlchemy`, and `Alembic`) for metadata, user isolation, and file deduplication.
*   **LLM Engine:** `Ollama` running locally (`qwen3.5` for generation, `nomic-embed-text` for embeddings).

## Features

### 🟢 Implemented
*   **Multi-tenancy & Data Isolation:** Complete data privacy. Users can only query context from their own uploaded files using strict Metadata Filtering in ChromaDB and Postgres relationships.
*   **Smart Deduplication:** Calculates SHA-256 hashes of uploaded PDFs. If a user uploads an existing file, the system instantly links it without wasting compute power on re-vectorization (utilizing Composite Unique Constraints).
*   **Asynchronous Processing:** Non-blocking I/O operations across the entire stack (FastAPI, PostgreSQL, Telegram Bot).
*   **Telegram-optimized Rendering:** Custom Markdown-to-HTML converter with dynamic fallback to prevent Telegram API crashes from complex LLM outputs.
*   **Dockerized Infrastructure:** One-command deployment using `docker-compose`.

### 🟡 In Progress
*   **Document-Specific Querying:** Enhancing the UI with Inline Keyboards to let users select a specific PDF from their library to ask questions about (instead of querying the entire user workspace).

### 🔴 Roadmap
*   **Advanced RAG:** Upgrading from Naive RAG to Hybrid Search (Vector + BM25) and incorporating a Re-ranker model (e.g., Cohere/BGE) for extreme accuracy.
*   **Multimodality:** 
    *   OCR & Vision model integration to extract text/graphs from image-based PDFs.
    *   Audio transcription (Whisper) for voice note processing.
    *   YouTube video analysis via transcript extraction.
*   **Response Streaming:** Implementing Server-Sent Events (SSE) in FastAPI to stream LLM responses token-by-token to the Telegram chat.
*   **GraphRAG:** Transitioning to Knowledge Graphs (e.g., Neo4j) to map entities and relationships across documents.

---

## Getting Started (Local Setup)

### Prerequisites
1.  **Docker & Docker Compose** installed on your machine.
2.  **Ollama** installed locally (running on your host machine).
3.  A Telegram Bot Token (get it from [@BotFather](https://t.me/BotFather)).

### 1. Prepare Local LLMs
Ensure Ollama is running, then pull the required models:
```bash
ollama pull qwen3.5:4b
ollama pull nomic-embed-text

```

### 2. Clone the Repository

```bash
git clone [https://github.com/dmuman/smart-doc-qa.git](https://github.com/dmuman/smart-doc-qa.git)
cd smart-doc-qa

```

### 3. Environment Variables

Create a `.env` file in the root directory and configure it:

```env
# API & Bot Configuration
API_URL=http://localhost:8000/api/v1
BOT_TOKEN=your_telegram_bot_token_here

# Database Configuration
POSTGRES_USER=postgres
POSTGRES_PASSWORD=your_secure_password
POSTGRES_DB=smart_doc_db
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
DATABASE_URL=postgresql+asyncpg://${POSTGRES_USER}:${POSTGRES_PASSWORD}@${POSTGRES_HOST}:${POSTGRES_PORT}/${POSTGRES_DB}

# LLM Configuration
OLLAMA_BASE_URL=http://localhost:11434
EMBEDDING_MODEL_NAME=nomic-embed-text

```

### 4. Run the Infrastructure

Launch the entire stack (PostgreSQL, FastAPI, and Telegram Bot) using Docker:

```bash
docker compose up -d --build

```

*Note: The containers use `network_mode: "host"`, allowing them to communicate seamlessly with Ollama running on your local machine.*

### 5. Database Migrations

Initialize the database schema:

```bash
alembic upgrade head

```

---

## Usage

1. Open Telegram and search for your bot.
2. Send the `/start` command.
3. **Upload a PDF:** Send any text-based `.pdf` file to the bot. It will ingest, chunk, and vectorize the document.
4. **Ask Questions:** Just type a message (e.g., *"What is the main architecture discussed in the document?"*). The bot will search your specific semantic space and generate an answer based *only* on your files.

---

*Developed as a portfolio project demonstrating modern AI Engineering, MLOps, and scalable backend architecture.*
