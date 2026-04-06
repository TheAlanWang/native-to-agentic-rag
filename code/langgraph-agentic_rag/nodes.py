import os
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from tavily import TavilyClient

from state import AgenticRagState

ROOT_DIR = Path(__file__).resolve().parent
CHROMA_DIR = ROOT_DIR / "chroma_db"
COLLECTION_NAME = "langgraph_agentic_rag"
EMBEDDING_MODEL = "embeddinggemma"
CHAT_MODEL = "qwen3:4b"
TOP_K = 3
MAX_HALLUCINATION_RETRY = 1
MAX_WEB_SEARCH_ROUNDS = 1


def format_documents(documents: list[Document]) -> str:
    if not documents:
        return "No supporting context available."

    return "\n\n".join(
        f"Source: {doc.metadata.get('source', 'unknown')}\n{doc.page_content}"
        for doc in documents
    )


def unique_sources(documents: list[Document]) -> list[str]:
    return sorted({doc.metadata.get("source", "unknown") for doc in documents})


def ask_yes_no(prompt_text: str) -> bool:
    llm = ChatOllama(model=CHAT_MODEL)
    response = llm.invoke(prompt_text)
    normalized = response.content.strip().lower()
    return normalized.startswith(
        "yes"
    )  # return True for "yes", False for "no" or any other answer


def retrieve_documents(state: AgenticRagState) -> AgenticRagState:
    print("--- Node: retrieve_documents ---")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    documents = retriever.invoke(state["question"])
    print(f"Retrieved {len(documents)} document(s)")
    state["documents"] = documents
    state["graded_documents"] = []
    state["sources"] = unique_sources(documents)
    return state


def grade_documents(state: AgenticRagState) -> AgenticRagState:
    print("--- Node: grade_documents ---")
    question = state["question"]
    graded_documents: list[Document] = []

    for doc in state["documents"]:
        decision = ask_yes_no(
            f"""You are grading whether a retrieved document chunk should be kept for answering a question.

Question:
{question}

Document:
{doc.page_content}

Answer only yes or no. Should this document be kept?"""
        )
        if decision:
            graded_documents.append(doc)

    print(f"Kept {len(graded_documents)} relevant document(s)")
    state["graded_documents"] = graded_documents
    state["sources"] = unique_sources(graded_documents)
    return state


def check_relevance(state: AgenticRagState) -> AgenticRagState:
    print("--- Node: check_relevance ---")
    graded_documents = state["graded_documents"]  # use graded_documents

    if not graded_documents:
        state["web_search_needed"] = True
        return state

    enough_context = ask_yes_no(
        f"""You are checking whether the retrieved context is enough to answer a question.

Question:
{state["question"]}

Context:
{format_documents(graded_documents)}

Answer only yes or no. Is there enough relevant context to answer the question?"""
    )

    state["web_search_needed"] = not enough_context
    return state


def web_search(state: AgenticRagState) -> AgenticRagState:
    print("--- Node: web_search ---")
    documents = list(state["graded_documents"])
    web_search_count = state["web_search_count"] + 1

    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    search_results = client.search(query=state["question"], max_results=3)
    for item in search_results.get("results", []):
        documents.append(
            Document(
                page_content=item.get("content") or item.get("snippet") or "",
                metadata={
                    "source": item.get("url", "tavily_result"),
                    "doc_type": "web_search",
                    "title": item.get("title", ""),
                },
            )
        )

    print(f"Added {len(documents) - len(state['graded_documents'])} web result(s)")
    state["graded_documents"] = documents
    state["sources"] = unique_sources(
        documents
    )  # update sources to include web search results
    state["web_search_needed"] = False
    state["web_search_count"] = web_search_count
    return state


def generate_answer(state: AgenticRagState) -> AgenticRagState:
    print("--- Node: generate_answer ---")
    prompt = ChatPromptTemplate.from_template(
        """You are answering based only on the provided context.

Question:
{question}

Context:
{context}

Instructions:
- Answer using only the context.
- If the context is insufficient, say so clearly.
- Be concise but specific.
- Mention source names when helpful.
"""
    )

    llm = ChatOllama(model=CHAT_MODEL)
    chain = prompt | llm
    response = chain.invoke(
        {
            "question": state["question"],
            "context": format_documents(state["graded_documents"]),
        }
    )

    state["answer"] = response.content
    state["sources"] = unique_sources(state["graded_documents"])
    return state


def check_hallucinations(state: AgenticRagState) -> AgenticRagState:
    print("--- Node: check_hallucinations ---")
    hallucinations_exist = ask_yes_no(
        f"""You are checking whether an answer contains hallucinations.

Question:
{state["question"]}

Context:
{format_documents(state["graded_documents"])}

Answer:
{state["answer"]}

Answer only yes or no. Does the answer contain unsupported claims or hallucinations?"""
    )

    if hallucinations_exist:
        if state["hallucination_retry_count"] < MAX_HALLUCINATION_RETRY:
            state["hallucination_detected"] = True
            state["hallucination_retry_count"] = state["hallucination_retry_count"] + 1
            return state

        state["hallucination_detected"] = True
        state["answer"] = (
            "I could not produce a grounded answer with the available local and web context."
        )
        return state

    state["hallucination_detected"] = False
    return state


def check_answers_question(state: AgenticRagState) -> AgenticRagState:
    print("--- Node: check_answers_question ---")
    answer_ok = ask_yes_no(
        f"""You are checking whether an answer actually addresses a question.

Question:
{state["question"]}

Answer:
{state["answer"]}

Answer only yes or no. Does the answer directly answer the question?"""
    )

    if answer_ok:
        state["answer_ok"] = True
        return state

    if state["web_search_count"] < MAX_WEB_SEARCH_ROUNDS:
        state["answer_ok"] = False
        state["web_search_needed"] = True
        return state

    state["answer_ok"] = False
    state["answer"] = (
        "I could not produce an answer that reliably addressed the question."
    )
    return state


def hallucination_recovery(state: AgenticRagState) -> AgenticRagState:
    print("--- Node: hallucination_recovery ---")
    return state


def answer_recovery(state: AgenticRagState) -> AgenticRagState:
    print("--- Node: answer_recovery ---")
    return state


def route_relevance(state: AgenticRagState):
    return "websearch" if state["web_search_needed"] else "generate"


def route_hallucinations(state: AgenticRagState):
    return "hallucinated" if state["hallucination_detected"] else "grounded"


def route_hallucination_recovery(state: AgenticRagState):
    if state["answer"].startswith("I could not produce"):
        return "end"
    return "retry"


def route_answer_quality(state: AgenticRagState):
    return "useful" if state["answer_ok"] else "not_useful"


def route_answer_recovery(state: AgenticRagState):
    return "websearch" if state["web_search_needed"] else "end"
