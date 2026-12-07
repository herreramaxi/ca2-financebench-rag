# LADON: A Financial AI Assistant Using Advanced RAG Techniques

<img src="./notebooks/resources/Ladon.png" alt="Ladon" width="200"/>

**Course:** Retrieval-Augmented Generation (RAG) & Information Retrieval (IR) — CA2  
**Author:** Maximiliano Herrera (`d00296830`)

## Overview

**LADON** is an agentic RAG financial assistant that answers questions over SEC filings (`10-K`, `10-Q`, `8-K`, and earnings reports) from the [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench) dataset. Rather than running a single static lookup, the agent uses the RAG pipeline as a tool—evaluating retrieved chunks, retrying with a broader search when evidence looks incomplete, and grounding every answer strictly in the source PDFs.

Main components of the pipeline:
- **Contextual indexing**: Chunks are enriched with filing metadata (company, year, form, page) and a short document summary before embedding.
- **Hybrid retrieval**: Combines dense `FAISS` (`text-embedding-3-large`) and sparse `BM25` search with weighted Reciprocal Rank Fusion (`0.8` dense / `0.2` sparse).
- **Reranking**: Uses `cohere/rerank-5-pro` (via OpenRouter) to re-score retrieved passages.
- **Agent loop**: A LangChain agent calls the RAG pipeline as a tool, supports multi-turn chat, and optionally enables source citations and multi-query expansion.

## Setup

Requires **Python 3.13+** and **[uv](https://docs.astral.sh/uv/)**.

1. **Install dependencies**

```bash
uv sync
```

2. **Set environment variables**

Create a `.env` file in the root folder:

```env
OPENAI_API_KEY=your_key
OPENROUTER_API_KEY=your_key
GROQ_API_KEY=your_key

# Optional (used for dataset download, evaluation, and tracing)
HF_TOKEN=your_key
DEEPSEEK_API_KEY=your_key
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_key
LANGSMITH_PROJECT=ca2-ladon
```

## Running the Agent

Start LADON from the project root:

```bash
uv run ladon
```

### Modes & Parameters

- `--mode {ui,terminal}` (default: `ui`)
  - `ui`: Opens a Gradio web chat interface in your browser (`http://127.0.0.1:7860`).
  - `terminal`: Runs an interactive chat loop directly in the terminal (type `exit` to quit).
- `--citation`: Adds inline citations (e.g., `[1]`) and lists the source filing and page numbers at the end of each answer.
- `--query_expansion`: Generates up to 3 query variations per question and combines the retrieved results before answering.

### Examples

```bash
# Default Gradio UI
uv run ladon

# Gradio UI with citations and query expansion
uv run ladon --citation --query_expansion

# Terminal chat with citations
uv run ladon --mode terminal --citation
```

## Project Structure

```text
├── notebooks/
│   ├── ca2_final.ipynb              # Main RAG & evaluation notebook
│   ├── dataset_analysis.ipynb       # FinanceBench exploratory analysis
│   └── tests_1..7_*.ipynb           # Experiments (chunking, retrieval, reranking, UI)
├── pdfs/                            # Source SEC filing PDFs
├── src/
│   ├── ca2_rag/
│   │   ├── __init__.py              # CLI entrypoint (`ladon`)
│   │   ├── agent/                   # LangChain RAG agent
│   │   ├── rag/                     # Indexing, retrieval, reranking, and generation
│   │   ├── evaluation/              # RAGAS & LangSmith evaluation helpers
│   │   ├── dataset_manager.py       # Dataset loader
│   │   ├── llm.py                   # LLM and embedding configuration
│   │   └── tracing.py               # LangSmith tracing helper
│   └── evaluation/                  # IR metrics and evidence judge
└── pyproject.toml                   # Project config and dependencies
```
