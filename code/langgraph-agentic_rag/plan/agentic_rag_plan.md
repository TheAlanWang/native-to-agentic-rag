# LangGraph Agentic RAG Plan

This folder documents the Phase 2 tutorial project built in
`code/langgraph-agentic_rag`.

## Implementation status

Implemented files:

- `crawl_part.py`
- `index_part.py`
- `graph_part.py`
- `nodes.py`
- `state.py`
- `paper_sources.py`
- `README.md`
- `source_data/attention_is_all_you_need.md`
- `source_data/bert.md`

Current verification status:

- The new Python files compile successfully.
- The indexer is implemented and ready to run.
- Firecrawl ingestion is implemented and writes normalized markdown into `source_data/`.
- End-to-end indexing/querying still requires a running local Ollama server.
- Firecrawl ingestion requires `FIRECRAWL_API_KEY` and the Firecrawl package in the environment.
- Tavily fallback is implemented, but it requires `TAVILY_API_KEY` and the Tavily package in the environment.
- In the current venv, `firecrawl` and `tavily` are not installed yet.

## Scenario

The corpus is a small paper-reading assistant over two landmark papers:

- `Attention Is All You Need`
- `BERT`

## Indexing flow

1. Fetch the two arXiv HTML paper pages with Firecrawl
2. Write normalized markdown files into `source_data/`
3. Chunk the paper notes with `RecursiveCharacterTextSplitter`
4. Embed chunks with `embeddinggemma`
5. Store the chunks in the Chroma collection `langgraph_agentic_rag`

## Query-time graph

1. `retrieve_documents`
2. `grade_documents`
3. `check_relevance`
4. `generate_answer` or `web_search`
5. `check_hallucinations`
6. `check_answers_question`

## Routing rules

- If relevant local chunks remain after grading, generate an answer from local context.
- If no relevant local chunks remain, fall back to Tavily web search.
- If the generated answer appears hallucinated, retry once.
- If hallucinations remain after the retry, fall back to web search.
- If the answer still does not address the question, fall back to web search.

## Model split

- `embeddinggemma`
  - chunk embeddings
  - query embeddings
- `qwen3:4b`
  - document grading
  - relevance check
  - answer generation
  - hallucination check
  - answer quality check

## Notes

- Local Chroma retrieval is the primary source of truth.
- Firecrawl is the intended source of truth for `source_data/`.
- Tavily is fallback only.
- The corpus stays intentionally small so the graph behavior is easy to inspect.
- The Firecrawl sources use arXiv HTML pages rather than abstract-only pages.
- The graph allows one hallucination retry before falling back to web search.
