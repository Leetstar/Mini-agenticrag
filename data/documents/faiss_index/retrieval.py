
import json
from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

# Project root: Mini-AgenticRAG
BASE_DIR = Path(__file__).resolve().parents[3]

# FAISS index created by ingest.py
INDEX_DIR = BASE_DIR / "data" / "documents" / "faiss_index"

# Stored document chunks
CHUNKS_FILE = BASE_DIR / "data" / "chunks.jsonl"
# --------------------------------------------------
# MODELS
# --------------------------------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# --------------------------------------------------
# TOKENIZATION
# --------------------------------------------------

def tokenize(text):
    return text.lower().split()


# --------------------------------------------------
# HYBRID RETRIEVER
# --------------------------------------------------

class HybridRetriever:

    def __init__(self):

        print("Initializing Hybrid Retriever...")

        # Check required files
        if not CHUNKS_FILE.exists():
            raise FileNotFoundError(
                f"Chunks file not found: {CHUNKS_FILE}"
            )

        if not (INDEX_DIR / "index.faiss").exists():
            raise FileNotFoundError(
                f"FAISS index not found: {INDEX_DIR}"
            )

        # ------------------------------------------
        # 1. LOAD DOCUMENT CHUNKS
        # ------------------------------------------

        self.documents = []

        with open(
            CHUNKS_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            for line in f:

                record = json.loads(line)

                self.documents.append(
                    Document(
                        page_content=record["page_content"],
                        metadata=record["metadata"]
                    )
                )

        if not self.documents:
            raise ValueError("No indexed chunks found.")

        self.chunk_map = {
            doc.metadata["chunk_id"]: doc
            for doc in self.documents
        }

        print(f"Chunks loaded: {len(self.documents)}")

        # ------------------------------------------
        # 2. LOAD EMBEDDING MODEL
        # ------------------------------------------

        print("Loading embedding model...")

        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL
        )

        # ------------------------------------------
        # 3. LOAD FAISS VECTOR DATABASE
        # ------------------------------------------

        print("Loading FAISS index...")

        self.vectorstore = FAISS.load_local(
            str(INDEX_DIR),
            embeddings,
            allow_dangerous_deserialization=True
        )

        if self.vectorstore.index.ntotal != len(self.documents):
            raise ValueError(
                "FAISS index and chunks.jsonl are inconsistent. "
                "Run ingest.py again."
            )

        print("FAISS index loaded successfully.")

        # ------------------------------------------
        # 4. INITIALIZE BM25
        # ------------------------------------------

        print("Initializing BM25...")

        corpus = [
            tokenize(doc.page_content)
            for doc in self.documents
        ]

        self.bm25 = BM25Okapi(corpus)

        # ------------------------------------------
        # 5. INITIALIZE CROSS-ENCODER
        # ------------------------------------------

        print("Loading Cross-Encoder model...")

        self.reranker = CrossEncoder(
            RERANKER_MODEL,
            device="cpu"
        )

        print("Hybrid Retriever initialized successfully!")

    # --------------------------------------------------
    # METADATA FILTERING
    # --------------------------------------------------

    def metadata_match(self, metadata, filters):
        for key, expected in (filters or {}).items():
            actual = metadata.get(key)
            if isinstance(expected, list):
                if actual not in expected:
                    return False
            elif actual != expected:
                return False
        return True

    # --------------------------------------------------
    # HYBRID SEARCH
    # --------------------------------------------------

    def search(self, query, filters=None, top_k=5):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        # ------------------------------------------
        # APPLY METADATA FILTERS
        # ------------------------------------------

        allowed_ids = {
            doc.metadata["chunk_id"]
            for doc in self.documents
            if self.metadata_match(doc.metadata, filters)
        }

        if not allowed_ids:
            return []

        # ------------------------------------------
        # 1. DENSE RETRIEVAL USING FAISS
        # ------------------------------------------

        dense_results = (
            self.vectorstore.similarity_search_with_score(
                query,
                k=self.vectorstore.index.ntotal
            )
        )

        dense_docs = []
        for doc, score in dense_results:
            chunk_id = doc.metadata["chunk_id"]
            if chunk_id in allowed_ids:
                dense_docs.append(
                    self.chunk_map[chunk_id]
                )
            if len(dense_docs) >= 10:
                break

        # ------------------------------------------
        # 2. SPARSE RETRIEVAL USING BM25
        # ------------------------------------------

        sparse_scores = self.bm25.get_scores(
            tokenize(query)
        )

        sparse_indices = [
            i
            for i, doc in enumerate(self.documents)
            if doc.metadata["chunk_id"] in allowed_ids
        ]

        sparse_indices.sort(
            key=lambda i: sparse_scores[i],
            reverse=True
        )

        sparse_docs = [
            self.documents[i]
            for i in sparse_indices[:10]
            if sparse_scores[i] > 0
        ]

        # ------------------------------------------
        # 3. RECIPROCAL RANK FUSION
        # ------------------------------------------

        rrf_scores = {}
        candidates = {}

        for result_list in [
            dense_docs,
            sparse_docs
        ]:

            for rank, doc in enumerate(
                result_list,
                start=1
            ):

                chunk_id = doc.metadata["chunk_id"]

                rrf_scores[chunk_id] = (
                    rrf_scores.get(chunk_id, 0)
                    + 1 / (60 + rank)
                )

                candidates[chunk_id] = doc

        fused_docs = sorted(
            candidates.values(),
            key=lambda doc: rrf_scores[
                doc.metadata["chunk_id"]
            ],
            reverse=True
        )

        if not fused_docs:
            return []

        # ------------------------------------------
        # 4. CROSS-ENCODER RERANKING
        # ------------------------------------------

        print(f"Reranking {len(fused_docs)} candidates...")

        pairs = [
            (query, doc.page_content)
            for doc in fused_docs
        ]

        scores = self.reranker.predict(pairs)

        ranked = sorted(
            zip(fused_docs, scores),
            key=lambda item: float(item[1]),
            reverse=True
        )

        # ------------------------------------------
        # 5. RETURN FINAL RESULTS
        # ------------------------------------------

        final_results = []
        for doc, score in ranked[:top_k]:
            result = Document(
                page_content=doc.page_content,
                metadata={
                    **doc.metadata,
                    "rerank_score": float(score)
                }
            )
            final_results.append(result)
        return final_results


# --------------------------------------------------
# TEST RETRIEVAL
# --------------------------------------------------

if __name__ == "__main__":
    retriever = HybridRetriever()
    query = "What is Retrieval Augmented Generation?"
    results = retriever.search(
        query=query,
        top_k=3
    )
    print("\n========== RETRIEVAL RESULTS ==========")
    for i, doc in enumerate(results, start=1):
        print(f"\nResult {i}")
        print("Source:", doc.metadata.get("source"))
        print("Score:", doc.metadata.get("rerank_score"))
        print("Content:")
        print(doc.page_content)
    print("\n========== RETRIEVAL COMPLETED ==========")
