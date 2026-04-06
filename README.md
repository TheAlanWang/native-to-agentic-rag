# Native to Agentic RAG

> **This repo teaches RAG in two steps: first a local LangChain pipeline, then a LangGraph agentic workflow with grading, routing, retries, and web fallback.**

## Project Architecture

<h3 align="center">Project 1: LangChain Native RAG</h3>

<p align="center">
  <img src="docs/native_rag.svg" alt="LangChain native RAG architecture" width="760">
</p>

<h3 align="center">Project 2: LangGraph Agentic RAG</h3>

<p align="center">
  <img src="docs/agentic_rag.svg" alt="LangGraph agentic RAG architecture" width="760">
</p>

<p align="center">
  Built around a paper-search and paper-reading scenario over <code>Attention Is All You Need</code> and <code>BERT</code>.
</p>

<h2 align="center">Stack</h2>

<p align="center">
  <a href="https://www.python.org/">
    <img src="https://img.shields.io/badge/Python-3.11+-3776AB.svg?logo=python&logoColor=white" alt="Python 3.11+">
  </a>
  <a href="https://ollama.com/">
    <img src="https://img.shields.io/badge/Ollama-qwen3%3A4b%20%2B%20embeddinggemma-000000.svg" alt="Ollama models">
  </a>
  <a href="https://python.langchain.com/">
    <img src="https://img.shields.io/badge/LangChain-RAG%20Pipeline-1C3C3C.svg" alt="LangChain">
  </a>
  <a href="https://langchain-ai.github.io/langgraph/">
    <img src="https://img.shields.io/badge/LangGraph-Agent%20Workflow-FF6B35.svg" alt="LangGraph">
  </a>
  <a href="https://www.trychroma.com/">
    <img src="https://img.shields.io/badge/Chroma-Vector%20Store-7B61FF.svg" alt="Chroma">
  </a>
  <a href="https://www.firecrawl.dev/">
    <img src="https://img.shields.io/badge/Firecrawl-Paper%20Ingestion-FF4F00.svg" alt="Firecrawl">
  </a>
  <a href="https://tavily.com/">
    <img src="https://img.shields.io/badge/Tavily-Web%20Fallback-0EA5E9.svg" alt="Tavily">
  </a>
</p>

<p align="center">
  <a href="#what-you-will-build">What You Will Build</a> |
  <a href="#project-architecture">Architecture</a> |
  <a href="#stack">Stack</a> |
  <a href="#the-2-project-learning-path">2-Project Path</a> |
  <a href="#how-project-2-builds-on-project-1">How It Evolves</a> |
  <a href="#quick-start">Quick Start</a>
</p>

## What You Will Build

- Project 1: a simple local LangChain RAG pipeline that turns markdown files into embeddings, retrieves relevant chunks, and answers questions with local models.
- Project 2: a LangGraph agentic RAG workflow for a paper-search scenario, where the system answers questions over a small NLP paper corpus and falls back to web search when local evidence is weak.

## Why This Repo Uses Two Phases

This repo is structured as a learning path instead of a single end-state demo.

- Phase 1 teaches the mechanics of retrieval: documents, chunks, embeddings, vector search, and prompt assembly.
- Phase 2 teaches orchestration: shared state, graph routing, judgment steps, and recovery behavior.
- If you jump straight to Phase 2, the graph can feel abstract because it assumes you already understand the baseline RAG loop.

## By the End, You Will Understand

- how markdown becomes `Document` objects and chunks
- how embeddings power local retrieval
- how retrieved context becomes a prompt
- how shared graph state coordinates multi-step workflows
- how routing and recovery change system behavior when retrieval or answers are weak

### Core Stack

- Python for implementation
- Ollama for local model serving
- `qwen3:4b` for answer generation and grading prompts
- `embeddinggemma` for embeddings
- LangChain for loading documents, splitting text, prompting, and retrieval
- Chroma for local vector storage

### Agentic Extensions in Project 2

- LangGraph for stateful graph orchestration
- Firecrawl for paper ingestion into markdown
- Tavily for web-search fallback when local context is weak
- `python-dotenv` for local environment variable loading

## Start Here If...

- You are new to RAG: start with Phase 1 and build the baseline first.
- You already know retrieval basics: skim Phase 1 for repo context, then spend most of your time in Phase 2.

## The 2-Project Learning Path

### Stage 1: LangChain Native RAG

Path: [code/langchain-native_rag/README.md](code/langchain-native_rag/README.md)

What it is:

- the simplest local RAG baseline in this repo
- a linear flow from document loading to answer generation

What problem it solves:

- how to answer questions over a small local markdown corpus with local models and a vector store

What you learn:

- document loading
- chunking
- embeddings
- Chroma retrieval
- prompt-to-answer flow

What is intentionally missing:

- no document grading
- no web fallback
- no hallucination checks
- no graph logic

When to study this:

- first, especially if you are new to RAG

Where to start:

- read [code/langchain-native_rag/README.md](code/langchain-native_rag/README.md)
- then read [code/langchain-native_rag/index_part.py](code/langchain-native_rag/index_part.py)
- then read [code/langchain-native_rag/query_part.py](code/langchain-native_rag/query_part.py)

Next step:

- once the baseline makes sense, move to [code/langgraph-agentic_rag/README.md](code/langgraph-agentic_rag/README.md) to see how the same problem becomes a graph workflow

### Stage 2: LangGraph Agentic RAG

Path: [code/langgraph-agentic_rag/README.md](code/langgraph-agentic_rag/README.md)

What it is:

- an agentic RAG workflow built with LangGraph
- a stateful system that decides what to do next based on retrieval and answer quality

What problem it solves:

- how to recover when local retrieval is weak, filter low-value context, and add decision-making around answer generation

What you learn:

- shared graph state
- nodes and route functions
- conditional edges
- relevance grading
- retry and fallback behavior

What is intentionally added beyond Phase 1:

- document grading
- web search fallback with Tavily
- hallucination checks
- answer-quality checks
- LangGraph stateful orchestration

When to study this:

- after you understand the Phase 1 baseline and want to see how agent behavior is layered on top

Where to start:

- read [code/langgraph-agentic_rag/README.md](code/langgraph-agentic_rag/README.md)
- then read [code/langgraph-agentic_rag/graph_part.py](code/langgraph-agentic_rag/graph_part.py)
- then read [code/langgraph-agentic_rag/state.py](code/langgraph-agentic_rag/state.py) and [code/langgraph-agentic_rag/nodes.py](code/langgraph-agentic_rag/nodes.py)

Next step:

- compare this project back to Phase 1 and notice which parts stayed the same and which parts moved into graph decisions

## How Project 2 Builds on Project 1

Project 2 is not a separate idea. It is the Phase 1 baseline with more decision layers wrapped around it.

- It keeps the same local-model foundation.
- It keeps the same indexing concepts: source documents, chunking, embeddings, and Chroma.
- It keeps the same retrieval goal: assemble useful context and answer a question.
- It adds graph state so the workflow can remember what happened.
- It adds judgment and routing layers so the system can recover when the first pass is not good enough.

| Area              | Project 1: Native RAG                                      | Project 2: Agentic RAG                                       |
| ----------------- | ---------------------------------------------------------- | ------------------------------------------------------------ |
| Retrieval flow    | Retrieve chunks, build one prompt, answer                  | Retrieve, grade context, route based on quality, then answer |
| Control flow      | Linear pipeline                                            | Graph with conditional branches                              |
| Fallback behavior | None                                                       | Tavily web search when local context is weak                 |
| Failure handling  | Limited to the first retrieval result                      | Retries, quality checks, and recovery paths                  |
| Mental model      | `documents -> chunks -> embeddings -> retrieval -> answer` | `state + nodes + edges + conditional routing`                |

The point of Project 2 is to show why plain retrieval is often not enough once you want the system to judge evidence quality and adapt its next step.

## Setup and Prerequisites

### 1. Install Ollama

Install [Ollama](https://ollama.com) and make sure it is running.

Pull the models used in this repo:

```bash
ollama pull embeddinggemma
ollama pull qwen3:4b
```

Optional check:

```bash
ollama list
```

### 2. Create a Virtual Environment

From the repo root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Optional API Keys for Phase 2

Phase 1 runs fully local. Phase 2 can use these optional external services.

Create a local env file from the example:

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

`FIRECRAWL_API_KEY` is used for paper ingestion. `TAVILY_API_KEY` is used for web fallback.

## Quick Start

### Project 1

```bash
source .venv/bin/activate
python code/langchain-native_rag/index_part.py
python code/langchain-native_rag/query_part.py
```

### Project 2

```bash
source .venv/bin/activate
python code/langgraph-agentic_rag/crawl_part.py
python code/langgraph-agentic_rag/index_part.py
python code/langgraph-agentic_rag/graph_part.py "What is the core contribution of Attention Is All You Need?"
```

If you want implementation details for either stage, use the subproject READMEs rather than the root README.

## How to Read the Repo

### Stage 1: Orientation

Read [README.md](README.md).

Before moving on, you should understand that this repo is a progression from a plain RAG baseline to an agentic workflow.

### Stage 2: Learn the Baseline

Read these in order:

1. [code/langchain-native_rag/README.md](code/langchain-native_rag/README.md)
2. [code/langchain-native_rag/index_part.py](code/langchain-native_rag/index_part.py)
3. [code/langchain-native_rag/query_part.py](code/langchain-native_rag/query_part.py)

Before moving on, you should understand how documents become chunks, how chunks become embeddings, and how retrieval becomes an answer.

### Stage 3: Learn the Agentic Upgrade

Read these in order:

1. [code/langgraph-agentic_rag/README.md](code/langgraph-agentic_rag/README.md)
2. [code/langgraph-agentic_rag/graph_part.py](code/langgraph-agentic_rag/graph_part.py)
3. [code/langgraph-agentic_rag/state.py](code/langgraph-agentic_rag/state.py)
4. [code/langgraph-agentic_rag/nodes.py](code/langgraph-agentic_rag/nodes.py)

Before moving on, you should understand how state, node logic, and routing decisions extend the Phase 1 baseline.

## Recommended Learning Path

### Phase 1 Study Goals

Focus on:

- what a `Document` is
- how markdown becomes chunks
- how embeddings are stored in Chroma
- how retrieved chunks become prompt context

Mental model:

```text
documents -> chunks -> embeddings -> retrieval -> answer
```

### Phase 2 Study Goals

Focus on:

- what the shared graph state contains
- what each node reads and updates
- how `add_edge(...)` differs from `add_conditional_edges(...)`
- how recovery logic changes the next step

Mental model:

```text
state + nodes + edges + conditional routing
```

## Notes

- Phase 1 runs fully local with Ollama and Chroma.
- Phase 2 still uses Ollama and Chroma, but adds Firecrawl for corpus ingestion and Tavily as an optional web fallback.
- The current Phase 2 corpus is intentionally small: `Attention Is All You Need` and `BERT`.
- The root README is the learning-path entrypoint; the subproject READMEs hold the implementation detail for each stage.
