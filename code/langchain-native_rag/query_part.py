import time
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "langchain_native_rag"  # collection name inside Chroma
EMBEDDING_MODEL = "embeddinggemma"
CHAT_MODEL = "qwen3:4b"


def retrieval(question: str) -> list[Document]:
    print(
        f"--- Start: Retrieving relevant documents from Chroma for question: {question[:50]}... ---"
    )
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    # Create a retriever obj from the Chroma vector store
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Invoke the retriever to get relevant documents based on the question
    docs = retriever.invoke(question)
    print(f"--- End: Retrieved {len(docs)} relevant document(s) from Chroma ---")
    return docs


def generate_response(
    question: str, docs: list[Document]
) -> tuple[AIMessage, list[str]]:
    print(f"--- Start: Generating response using {CHAT_MODEL} ---")
    start = time.time()
    prompt = ChatPromptTemplate.from_template(
        """
    You are answering based only on the provided context.
    Context:{context}
    Question:{question}
    Instructions:
        - Answer using only the context.
        - If the context is insufficient, say so clearly.
        - Keep the answer concise.
    """
    )

    llm = ChatOllama(model=CHAT_MODEL)

    # Create a chain that combines the prompt and the LLM
    chain = prompt | llm

    context = "\n\n".join(
        [f"Source: {doc.metadata['source']}\n{doc.page_content}" for doc in docs]
    )
    sources = sorted(set(doc.metadata["source"] for doc in docs))

    # Invoke the chain with the question and the retrieved documents as context
    response = chain.invoke(
        {
            "context": context,
            "question": question,
        }
    )
    end = time.time()
    print(
        f"--- End: Generated response using {CHAT_MODEL} in {end - start:.2f} seconds ---"
    )
    return response, sources


def main() -> None:
    question = "What is Chroma and why would I use it in a local RAG project?"

    docs = retrieval(question)
    # print(f"Sample docs content:{docs[0].page_content[:100]}...")
    # print(f"Sample docs metadata:{docs[0].metadata}\n")
    if not docs:
        print("No relevant documents found in Chroma. Cannot generate response.")
        return

    response, sources = generate_response(question, docs)
    print(f"Response: \n{response.content}")
    print(f"Sources: {sources}")


if __name__ == "__main__":
    main()
