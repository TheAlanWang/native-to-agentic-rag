# LangGraph Agentic RAG

This folder is Phase 2 of the repo: a graph-based RAG workflow built with LangGraph.

The current scenario is a paper-reading assistant over two NLP papers:

- `Attention Is All You Need`
- `BERT`

![Agentic RAG Flow](../../docs/agentic_rag.svg)

## High-Level Flow

```text
retrieve -> grade -> check relevance -> generate
-> check hallucinations -> check answer quality
-> recovery or response
```

More concretely:

- local paper chunks are retrieved from Chroma
- irrelevant chunks are filtered out
- the graph decides whether local context is enough
- if local context is weak, it uses Tavily web search
- the generated answer is checked for grounding
- the generated answer is checked for usefulness

## What This Project Teaches

- how LangGraph uses shared state
- how nodes update that state
- how `add_edge(...)` creates linear flow
- how `add_conditional_edges(...)` creates branching flow
- how recovery steps keep routing separate from judgment steps

## Files

- [crawl_part.py](crawl_part.py): Firecrawl ingestion
- [index_part.py](index_part.py): local indexing into Chroma
- [graph_part.py](graph_part.py): graph assembly and CLI entrypoint
- [state.py](state.py): shared graph state
- [nodes.py](nodes.py): node logic and route functions
- [paper_sources.py](paper_sources.py): editable paper list
- `source_data/`: normalized markdown fetched from the paper sources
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

Environment variables:

```bash
cp .env.example .env
```

Example `.env`:

```dotenv
FIRECRAWL_API_KEY=your_firecrawl_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_api_key_here
LANGSMITH_PROJECT=local-rag-lab
```

Notes:

- `FIRECRAWL_API_KEY` is needed for corpus ingestion
- `TAVILY_API_KEY` is needed for web fallback

## Step 1: Fetch the Paper Corpus

```bash
python code/langgraph-agentic_rag/crawl_part.py
```

What it does:

- reads the source list from [paper_sources.py](paper_sources.py)
- fetches the arXiv HTML pages with Firecrawl
- writes normalized markdown into `source_data/`

Important detail:

- `crawl_part.py` clears the old `.md` files in `source_data/` before writing the new crawl output

## Step 2: Build the Local Index

```bash
python code/langgraph-agentic_rag/index_part.py
```

What it does:

- reads markdown files from `source_data/`
- splits them into chunks
- embeds them with `embeddinggemma`
- stores them in the `langgraph_agentic_rag` Chroma collection

Important detail:

- `index_part.py` resets the Chroma collection before re-indexing

## Step 3: Run the Graph

```bash
python code/langgraph-agentic_rag/graph_part.py "What is the core contribution of Attention Is All You Need?"
```

This runs the full graph and prints:

- the question
- the final answer
- the final source list

## How to Read the Code

Best reading order:

1. [graph_part.py](graph_part.py)
2. [state.py](state.py)
3. [nodes.py](nodes.py)
4. [crawl_part.py](crawl_part.py)
5. [index_part.py](index_part.py)

Why:

- `graph_part.py` shows the whole workflow first
- `state.py` shows what data the graph carries
- `nodes.py` shows how each step reads and updates that state

## Current Graph Behavior

The graph currently has these major steps:

- `retrieve_documents`
- `grade_documents`
- `check_relevance`
- `web_search`
- `generate_answer`
- `check_hallucinations`
- `check_answers_question`

Current recovery behavior:

- weak local context can route to Tavily web search
- hallucination detection can retry generation up to `MAX_HALLUCINATION_RETRY`
- answer-quality failure can route to a recovery step that may use web search
- web search rounds are limited by `MAX_WEB_SEARCH_ROUNDS`

## Learning Notes

- `documents` means the raw retrieved chunks from Chroma.
- `graded_documents` is the working context after relevance filtering, and later may also include Tavily results.
- `route_*` functions should be read as graph decisions, not model logic.
- `graph_part.py` is the best file to study first if you are learning LangGraph.
