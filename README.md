# Context-Aware RAG Agent

[![CI](https://github.com/ultimate144z/Context-Aware-RAG-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/ultimate144z/Context-Aware-RAG-Agent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B.svg)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.4%2B-orange.svg)](https://www.trychroma.com/)
[![Ollama](https://img.shields.io/badge/Ollama-Mistral-black.svg)](https://ollama.ai/)

> **Chat with your documents — entirely on your machine. No API keys. No data leaves your system.**

Upload any PDF and ask questions in plain English. The system retrieves the most relevant passages using hybrid semantic + keyword search, feeds them to a local LLM, and returns cited answers with page numbers.

---

## What makes this different

Most RAG demos wrap LangChain around OpenAI and call it done. This system is built from the ground up for **local, private, production use**:

| Feature | This project | Typical LangChain RAG |
|---|---|---|
| Requires API key | No | Yes (OpenAI/Anthropic) |
| Data leaves your machine | Never | Yes |
| OCR for scanned PDFs | Yes (pytesseract) | Rarely |
| Query expansion | Yes (3–7 variants) | No |
| Hybrid retrieval | Semantic + keyword boost | Semantic only |
| Conversation memory | Yes (last 3 exchanges) | Manual to implement |
| Multi-document filtering | Yes | Manual to implement |
| Web UI included | Yes (Streamlit) | No |

---

## Example

```
> What are the termination clauses in the contract?

Answer:
The contract may be terminated by either party with 30 days written notice (Section 4.2,
page 7). Immediate termination is permitted in cases of material breach, insolvency, or
failure to cure a default within 10 business days of written notice (Section 4.3, page 7).

Sources: contract_draft.pdf — pages 7, 8
```

```
> Who signed it and on what date?

Answer:
The agreement was signed by Alexandra Chen (CEO, Acme Corp) and David Okafor
(Director, Vertex Ltd) on March 14, 2024 (page 12).

Sources: contract_draft.pdf — page 12
```

The system remembers conversation context, so follow-up questions like "Who signed it?" resolve correctly without repeating yourself.

---

## Use cases

**Legal & contracts** — Extract clauses, parties, dates, and obligations from agreements without uploading to a cloud service.

**Research papers** — Ask conceptual questions across multiple papers simultaneously. The multi-document fair-distribution retrieval prevents one paper from dominating answers.

**Technical documentation** — Query API references, architecture docs, or internal runbooks. Works on scanned legacy manuals via OCR.

**Medical & clinical** — Process clinical guidelines, drug references, or patient records locally. Sensitive data never leaves the machine.

**Finance & compliance** — Interrogate annual reports, audit findings, or regulatory filings for specific figures, dates, or risk factors.

**Education** — Turn lecture notes and textbooks into an interactive study assistant. Multi-PDF support lets you ask questions that span the entire course.

---

## Quick start

### Option A — Docker (recommended, no Python setup required)

```bash
# 1. Clone and start everything
git clone https://github.com/ultimate144z/Context-Aware-RAG-Agent.git
cd Context-Aware-RAG-Agent
docker compose up --build

# 2. Pull the LLM model (first run only)
docker exec -it context-aware-rag-agent-ollama-1 ollama pull mistral

# 3. Open http://localhost:8501
```

Data and embeddings persist in `./data/` between restarts. The Ollama model cache persists in a named Docker volume.

### Option B — Manual install

**System requirements:**
- Python 3.10+
- [Ollama](https://ollama.ai/) installed and running
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) — for scanned PDFs
- [Poppler](https://poppler.freedesktop.org/) — for pdf2image (`apt install poppler-utils` / `brew install poppler`)

```bash
git clone https://github.com/ultimate144z/Context-Aware-RAG-Agent.git
cd Context-Aware-RAG-Agent

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
ollama pull mistral

# Optional: copy and edit environment config
cp .env.example .env

# Launch the web UI
streamlit run src/interface/app_streamlit.py
```

Navigate to `http://localhost:8501`.

**First run:** On the *Process PDF* tab, upload your PDFs. Embeddings are generated and stored locally in `data/`. Subsequent runs skip re-processing.

### Command-line interface

```bash
# Process a single PDF
python src/main.py --mode process --pdf path/to/document.pdf

# Process an entire directory
python src/main.py --mode process_dir --dir path/to/pdfs/

# Ask a single question
python src/main.py --mode query --question "What is the termination notice period?"

# Interactive chat session
python src/main.py --mode interactive
```

---

## How it works

```
PDF Upload
    │
    ├─ Text extraction  (pdfplumber + PyPDF2)
    └─ OCR fallback     (pytesseract, for scanned pages)
            │
    Text cleaning       (whitespace, headers, page numbers)
            │
    Chunking            (600-word sliding window, 75-word overlap)
            │
    Embedding           (all-MiniLM-L6-v2, 384-dim vectors)
            │
    ChromaDB            (persistent local vector store)
            │
User Query
    │
    ├─ Query expansion  (3–7 linguistic variants)
    ├─ Semantic search  (cosine similarity, threshold 0.3)
    └─ Keyword boost    (+15% score for exact keyword matches)
            │
    Top-8 chunks retrieved (fair distribution across documents)
            │
    Ollama Mistral      (local LLM, context + question → answer)
            │
    Answer + page citations
```

---

## Project structure

```
Context-Aware-RAG-Agent/
├── src/
│   ├── main.py                  ← CLI entry point
│   ├── pdf_extraction/          ← Text + OCR extraction, cleaning
│   ├── chunking/                ← Sliding-window chunker
│   ├── embeddings/              ← sentence-transformers wrapper
│   ├── vector_store/            ← ChromaDB manager
│   ├── qa_pipeline/             ← Hybrid retriever + Ollama LLM
│   ├── interface/               ← Streamlit web UI
│   └── utils/                   ← Logging, file I/O, env helpers
├── config/
│   ├── settings.yaml            ← Chunk size, top-k, threshold
│   ├── model_config.json        ← LLM & embedding model settings
│   └── paths_config.json        ← Data directory paths
├── notebooks/
│   ├── pipeline_demo.ipynb      ← End-to-end walkthrough
│   └── prompt_testing.ipynb     ← Prompt engineering experiments
├── data/                        ← Auto-created on first run
│   ├── raw_pdfs/
│   ├── extracted_texts/
│   ├── processed_chunks/
│   ├── embeddings/              ← ChromaDB persisted here
│   └── temp_images/
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

---

## Configuration

All tunable parameters live in `config/` — no source code changes needed.

**`config/settings.yaml`** — chunk size, overlap, top-k retrieval count, similarity threshold, OCR language.

**`config/model_config.json`** — LLM model name, temperature, max tokens, embedding model.

**`config/paths_config.json`** — data directory paths (relative, works cross-platform).

**Environment variables** (via `.env` or shell):

| Variable | Purpose | Default |
|---|---|---|
| `OLLAMA_HOST` | Ollama server URL | `http://localhost:11434` |
| `OLLAMA_MODELS` | Model cache directory | Ollama default |
| `TRANSFORMERS_CACHE` | Hugging Face cache | HF default |
| `HF_HOME` | Hugging Face home | HF default |

---

## Performance

| Metric | Value |
|---|---|
| PDF processing (10 pages) | ~15 seconds |
| PDF processing (50 pages) | ~45 seconds |
| Query response | 0.5–2 seconds |
| Cached query response | 0.1–0.5 seconds |
| Factual query accuracy | 75–80%+ |

LRU caching delivers ~95% speedup on repeated queries. The 75–80% accuracy figure is measured on factual extraction tasks (names, dates, numbers, contact info) across academic, legal, and technical documents.

---

## Technology stack

| Component | Library |
|---|---|
| PDF text extraction | pdfplumber, PyPDF2 |
| OCR | pytesseract, pdf2image |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector store | ChromaDB |
| LLM | Ollama (Mistral) |
| Web UI | Streamlit |
| Caching | `functools.lru_cache` |

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Bug reports, feature requests, and pull requests are welcome.

## License

MIT — see [LICENSE](LICENSE).

## Author

**Sarim Farooq** — BS Artificial Intelligence, FAST NUCES Islamabad
[GitHub](https://github.com/ultimate144z) · sarimfarooq1212@gmail.com

If you use this system in research or production, a star or citation is appreciated.
