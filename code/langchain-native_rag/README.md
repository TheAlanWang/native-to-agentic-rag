# LangChain Native RAG

This folder is Phase 1 of the repo: a small local RAG pipeline built with LangChain.

The flow is:

```text
markdown files -> chunking -> embeddings -> Chroma
question -> retrieval -> prompt -> answer
```

![Native RAG Flow](../../docs/native_rag.svg)

## What This Project Teaches

- how local markdown files become `Document` objects
- how documents are split into chunks
- how chunks are embedded with `embeddinggemma`
- how Chroma stores and retrieves relevant chunks
- how `qwen3:4b` answers using retrieved context

This phase does not include:

- document grading
- hallucination checks
- web search fallback
- LangGraph

## Files

- [index_part.py](index_part.py): builds the local Chroma index
- [query_part.py](query_part.py): retrieves chunks and generates an answer
- `source_data/`: local markdown corpus
- `chroma_db/`: local Chroma persistence

## Setup

From the repo root:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Make sure Ollama is running and these models are available:

```bash
ollama pull embeddinggemma
ollama pull qwen3:4b
```

## Step 1: Build the Local Index

```bash
python code/langchain-native_rag/index_part.py
```

What it does:

- reads every `.md` file in `source_data/`
- wraps each file as a LangChain `Document`
- splits documents with `RecursiveCharacterTextSplitter`
- embeds chunks with `embeddinggemma`
- stores them in Chroma

Important detail:

- `index_part.py` resets the current Chroma collection before re-indexing

## Step 2: Ask a Question

```bash
python code/langchain-native_rag/query_part.py
```

Current behavior:

- `query_part.py` uses the default question hardcoded in `main()`
- it retrieves the top 3 chunks from Chroma
- it builds a prompt using those chunks as context
- it sends the prompt to `qwen3:4b`
- it prints the answer and the source filenames

If you want a different question, edit the `question` variable in [query_part.py](query_part.py).

## Recommended Reading Order

1. [index_part.py](index_part.py)
2. [query_part.py](query_part.py)

Why:

- `index_part.py` teaches the data pipeline
- `query_part.py` teaches the runtime pipeline

## Learning Notes

- `Document` is the basic LangChain data structure used here.
- The embedding model and chat model have different jobs:
  - `embeddinggemma` is for vector search
  - `qwen3:4b` is for answer generation
- Chroma stores embeddings on disk in `chroma_db/`, so you do not need to rebuild the index for every question.
