from retrieval import HybridRetriever


def main():
    retriever = HybridRetriever()
    query = "How does ReAct work?"
    results = retriever.search(
        query,
        filters={"doc_type": "text"},
        top_k=5
    )
    print("\nHYBRID RETRIEVAL TEST")
    for i, doc in enumerate(results, 1):
        print(f"\nResult {i}")
        print("Source:", doc.metadata["source"])
        print("Chunk:", doc.metadata["chunk_id"])
        print(
            "Rerank score:",
            doc.metadata["rerank_score"]
        )
        print("Content:", doc.page_content[:200])
        assert doc.metadata["doc_type"] == "text"
    assert len(results) > 0
    print("\nRETRIEVAL TEST PASSED!")


if __name__ == "__main__":
    main()
