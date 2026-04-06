from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT_DIR = Path(__file__).resolve().parents[0]
SOURCE_DIR = ROOT_DIR / "source_data"
CHROMA_DIR = ROOT_DIR / "chroma_db"
COLLECTION_NAME = "langgraph_agentic_rag"
EMBEDDING_MODEL = "embeddinggemma"


def load_markdown_documents() -> list[Document]:
    documents: list[Document] = []

    for path in sorted(SOURCE_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": path.name,
                    "doc_type": "markdown",
                },
            )
        )

    print(f"Loaded {len(documents)} markdown file(s) from {SOURCE_DIR}")
    return documents


def build_vectorstore(documents: list[Document]) -> None:
    print("--- Start: Building Chroma index for LangGraph agentic RAG ---")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=150,
    )
    chunks = splitter.split_documents(documents)

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    vectorstore.reset_collection()
    vectorstore.add_documents(chunks)

    print(f"Created {len(chunks)} chunk(s)")
    print(f"Saved Chroma DB to: {CHROMA_DIR}")
    print("--- End: Chroma index is ready ---")


def main() -> None:
    documents = load_markdown_documents()

    if not documents:
        print(f"No markdown files found in {SOURCE_DIR}")
        print("Run python code/langgraph-agentic_rag/crawl_part.py first.")
        return

    build_vectorstore(documents)


if __name__ == "__main__":
    main()
