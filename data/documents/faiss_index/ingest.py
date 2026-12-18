
import json
import hashlib
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Project root directory
BASE_DIR = Path(__file__).resolve().parents[3]
# Original TXT documents
DOCS_DIR = BASE_DIR / "data" / "documents"
# FAISS index storage
INDEX_DIR = DOCS_DIR / "faiss_index"
# Chunks storage
CHUNKS_FILE = BASE_DIR / "data" / "chunks.jsonl"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def make_id(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()[:16]


def ingest():

    documents = []

    # Check whether document folder exists
    if not DOCS_DIR.exists():
        raise FileNotFoundError(
            f"Documents folder not found: {DOCS_DIR}"
        )

    # Load TXT documents
    txt_files = list(DOCS_DIR.glob("*.txt"))

    print(f"Looking for TXT files in: {DOCS_DIR}")
    print(f"TXT files found: {len(txt_files)}")

    for file in txt_files:

        text = file.read_text(encoding="utf-8")

        if not text.strip():
            print(f"Skipping empty file: {file.name}")
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": file.name,
                    "title": file.stem,
                    "doc_type": "text",
                    "document_id": make_id(file.name)
                }
            )
        )

    if not documents:
        raise ValueError(
            f"No TXT documents found in {DOCS_DIR}"
        )

    # Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    # Generate chunk IDs
    for i, chunk in enumerate(chunks):

        chunk.metadata["chunk_id"] = make_id(
            chunk.metadata["document_id"]
            + str(i)
            + chunk.page_content
        )

        chunk.metadata["chunk_index"] = i

    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks created: {len(chunks)}")

    # Load embedding model
    print("Loading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL
    )

    # Create FAISS vector database
    print("Creating FAISS vector database...")

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    # Create directories
    INDEX_DIR.mkdir(
        parents=True,
        exist_ok=True
    )
    CHUNKS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    # Save FAISS index
    vectorstore.save_local(str(INDEX_DIR))
    # Save chunks as JSONL
    with open(
        CHUNKS_FILE,
        "w",
        encoding="utf-8"
    ) as f:
        for chunk in chunks:
            f.write(
                json.dumps({
                    "page_content": chunk.page_content,
                    "metadata": chunk.metadata
                }) + "\n"
            )

    print("\nIngestion completed successfully!")
    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks created: {len(chunks)}")
    print(f"FAISS index saved at: {INDEX_DIR}")
    print(f"Chunks saved at: {CHUNKS_FILE}")


if __name__ == "__main__":
    ingest()
