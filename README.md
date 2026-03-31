# ScholarPipe

**Automated PDF-to-Knowledge-Base Pipeline for Academic Papers**

Transform raw academic PDFs into a structured, queryable knowledge base with AI-powered entity extraction, knowledge graphs, and a conversational research assistant.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## Overview

ScholarPipe solves the "PDF-to-Text" problem for academic papers — where multi-column layouts, mathematical formulas, and embedded tables break traditional parsers. It provides a complete pipeline from raw PDF ingestion to a conversational Q&A system with source attribution.

### Architecture

```
┌─────────────┐    ┌──────────────┐    ┌───────────────┐    ┌──────────────┐
│  PDF Upload  │───▸│ Layout Parser │───▸│  Semantic     │───▸│   Vector DB  │
│  (PyMuPDF/   │    │ (Section     │    │  Chunker      │    │  (ChromaDB)  │
│   Grobid)    │    │  Detection)  │    │  (Paragraphs) │    │              │
└─────────────┘    └──────────────┘    └───────────────┘    └──────┬───────┘
                                                                    │
┌─────────────┐    ┌──────────────┐    ┌───────────────┐           │
│  Streamlit   │◂──│  RAG Engine  │◂──│  LLM Provider │◂──────────┘
│  Frontend    │    │ (Retrieve →  │    │ (OpenAI /     │
│              │    │  Rank →      │    │  Anthropic)   │
└─────────────┘    │  Generate)   │    └───────────────┘
                   └──────────────┘
                          │
                   ┌──────┴───────┐
                   │  Knowledge   │
                   │  Graph       │
                   │  (NetworkX)  │
                   └──────────────┘
```

---

## Features

### Core Pipeline
- **PDF Parsing**: Multi-column layout detection, table extraction, section classification (PyMuPDF + optional Grobid)
- **Semantic Chunking**: Section-aware splitting with paragraph boundaries (not arbitrary character counts)
- **Text Normalization**: Citation style unification (APA/IEEE → standard), OCR artifact cleanup, encoding fixes
- **Entity Extraction**: LLM-powered extraction of Materials, Methods, Metrics, Concepts, and their relationships
- **Vector Indexing**: Semantic embeddings via BGE-Large stored in ChromaDB for fast retrieval
- **Knowledge Graph**: NetworkX-based graph with interactive HTML visualization (pyvis)

### RAG Q&A System
- **Semantic Search**: Intent-aware retrieval (searches "limitations" when you ask about "flaws")
- **Parent-Document Retrieval**: Anti-"Lost in the Middle" — searches small chunks but feeds full context to LLM
- **Source Attribution**: Every answer includes citations with paper title, section, and page numbers
- **Re-ranking**: LLM-based re-ranking for improved relevance
- **Follow-up Suggestions**: Automatically suggests related questions

### Research Co-pilot Bot
- **Contextual Memory**: Remembers previous questions in the session (resolves "it", "they", "that")
- **Literature Synthesis**: Compare methodologies and findings across multiple papers with summary tables
- **Peer Review**: Critically analyze claims against source papers, identify contradictions
- **Auto-Drafting**: Generate "Related Works" sections from your paper library
- **Knowledge Graph Exploration**: Navigate entity relationships interactively

### Interfaces
- **Streamlit UI**: Professional web interface with upload, chat, Q&A, knowledge graph visualization, and dashboard
- **FastAPI REST API**: Full-featured API with Swagger/ReDoc documentation
- **CLI**: Command-line interface for scripting and automation

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| PDF Parsing | PyMuPDF, Grobid (optional) | Layout-aware text extraction |
| OCR | Tesseract | Scanned document support |
| LLM Engine | OpenAI (GPT-4o) / Anthropic (Claude) | Entity extraction, Q&A generation |
| Embeddings | BGE-Large-EN (HuggingFace) | Semantic similarity for retrieval |
| Vector DB | ChromaDB | Persistent vector storage |
| Knowledge Graph | NetworkX + pyvis | Entity-relation graph + visualization |
| Backend API | FastAPI + Uvicorn | REST API server |
| Frontend | Streamlit | Interactive web UI |
| Orchestration | Custom Pipeline | Multi-stage processing workflow |

---

## Quick Start

### 1. Clone & Setup

```bash
git clone https://github.com/YOUR_USERNAME/scholarpipe.git
cd scholarpipe

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and add your API keys:
#   OPENAI_API_KEY=sk-your-key-here
#   or ANTHROPIC_API_KEY=sk-ant-your-key-here
```

### 3. Run

**Option A: All-in-one (API + UI)**
```bash
python run.py
# API:  http://localhost:8000
# Docs: http://localhost:8000/docs
# UI:   http://localhost:8501
```

**Option B: CLI**
```bash
# Ingest papers
python -m src.cli ingest path/to/papers/

# Ask questions
python -m src.cli ask "What catalysts were used?"

# Export knowledge graph
python -m src.cli export-kg --format html --output kg.html
```

**Option C: Docker**
```bash
docker-compose up
# With Grobid: docker-compose --profile grobid up
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/upload` | Upload and ingest a PDF |
| `POST` | `/api/query` | Ask a question (RAG) |
| `POST` | `/api/chat/session` | Create chat session |
| `POST` | `/api/chat` | Send chat message |
| `GET` | `/api/papers` | List all papers |
| `GET` | `/api/papers/{id}` | Get paper details |
| `DELETE` | `/api/papers/{id}` | Delete a paper |
| `GET` | `/api/kg/stats` | Knowledge graph statistics |
| `GET` | `/api/kg/export` | Export KG as JSON |
| `GET` | `/api/kg/visualization` | Interactive HTML graph |
| `POST` | `/api/kg/search` | Search entities |
| `POST` | `/api/kg/paths` | Find paths between entities |
| `GET` | `/health` | Health check |
| `GET` | `/stats` | Pipeline statistics |

Full API docs at: `http://localhost:8000/docs`

---

## Project Structure

```
scholarpipe/
├── src/
│   ├── __init__.py              # Package init
│   ├── config.py                # Settings (env vars, paths)
│   ├── models.py                # Pydantic data models
│   ├── llm_provider.py          # Unified OpenAI/Anthropic interface
│   ├── pipeline.py              # Main pipeline orchestrator
│   ├── cli.py                   # Command-line interface
│   ├── parsers/
│   │   ├── pymupdf_parser.py    # PyMuPDF-based PDF parser
│   │   ├── grobid_parser.py     # Grobid TEI/XML parser
│   │   └── parser_factory.py    # Parser selection logic
│   ├── chunking/
│   │   ├── semantic_chunker.py  # Section-aware text splitting
│   │   └── normalizer.py        # Citation/text normalization
│   ├── extraction/
│   │   └── entity_extractor.py  # LLM-based entity/relation extraction
│   ├── indexing/
│   │   └── vector_store.py      # ChromaDB vector storage
│   ├── knowledge_graph/
│   │   └── graph_builder.py     # NetworkX knowledge graph
│   ├── rag/
│   │   └── rag_engine.py        # RAG pipeline (retrieve-rank-generate)
│   ├── bot/
│   │   └── research_copilot.py  # Conversational research assistant
│   ├── api/
│   │   └── server.py            # FastAPI REST API
│   └── ui/
│       └── streamlit_app.py     # Streamlit web interface
├── tests/
│   ├── test_parsers.py
│   ├── test_chunking.py
│   ├── test_extraction.py
│   ├── test_knowledge_graph.py
│   └── test_api.py
├── data/
│   ├── uploads/                 # Uploaded PDFs
│   ├── processed/               # Processed outputs (KG JSON, etc.)
│   └── embeddings/              # ChromaDB persistence
├── .env.example                 # Environment template
├── .gitignore
├── requirements.txt
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml
├── run.py                       # All-in-one launcher
└── README.md
```

---

## Configuration

### LLM Providers

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `openai` | `openai` or `anthropic` |
| `LLM_MODEL` | `gpt-4o-mini` | Model name |
| `LLM_TEMPERATURE` | `0.1` | Generation temperature |
| `EMBEDDING_MODEL` | `BAAI/bge-large-en-v1.5` | Embedding model |

### Chunking

| Variable | Default | Description |
|----------|---------|-------------|
| `CHUNK_SIZE` | `1000` | Max characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |

### Optional: Grobid

For best academic PDF parsing, run Grobid alongside:

```bash
docker run --rm -p 8070:8070 lfoppiano/grobid:0.8.0
```

Then set `GROBID_ENABLED=true` in `.env`.

---

## Key Design Decisions

### Parent-Document Retrieval ("Lost in the Middle" Solution)
Standard RAG retrieves small chunks and feeds them to the LLM. But academic papers are long, and critical context is often buried in the middle. ScholarPipe:
1. **Searches on small, focused chunks** (for precision)
2. **Expands to the full surrounding section** (for context)
3. **Places most relevant content at the beginning and end** of the LLM prompt (anti-"lost in the middle")

### Semantic Chunking vs Fixed-Size
Instead of splitting every 1000 characters (which may split a sentence mid-word), ScholarPipe splits by:
1. **Sections** (Abstract, Methods, Results...)
2. **Paragraphs** within sections
3. **Sentences** only if a paragraph exceeds the chunk size

### Citation Normalization
Academic papers use diverse citation styles (APA, IEEE, numbered, etc.). The normalizer converts all to a uniform format before indexing, improving retrieval consistency.

---

## Running Tests

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run all tests
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=src --cov-report=html
```

---

## Hardware Requirements

| Use Case | RAM | GPU | Notes |
|----------|-----|-----|-------|
| API-only (OpenAI/Anthropic) | 4GB | None | Uses cloud LLMs |
| Local embeddings (BGE-Large) | 8GB | Optional | CPU works, GPU faster |
| Full local (Llama 3 / Mixtral) | 16GB+ | 8GB+ VRAM | For fully offline use |

---

## License

MIT License - see [LICENSE](LICENSE) for details.

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request
