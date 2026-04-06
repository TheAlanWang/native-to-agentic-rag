from typing import TypedDict

from langchain_core.documents import Document


class AgenticRagState(TypedDict):
    question: str
    documents: list[Document]           # retrieve_documents()
    graded_documents: list[Document]    # grade_documents()
    web_search_needed: bool             # check_relevance()
    answer: str
    hallucination_retry_count: int
    hallucination_detected: bool        # check_hallucinations()
    answer_ok: bool
    sources: list[str]
    web_search_count: int
