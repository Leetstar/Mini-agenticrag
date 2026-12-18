from answer import RAGAnswerer

def main():
    print("\n===================================")
    print("       MINI AGENTIC RAG")
    print("===================================")
    rag = RAGAnswerer()
    while True:
        question = input(
            "\nAsk a question (or type exit): "
        ).strip()
        if question.lower() in ["exit", "quit"]:
            break
        if not question:
            continue
        print("\nSearching documents...")
        result = rag.ask(question)
        print("\n========== ANSWER ==========\n")
        print(result["answer"])
        print("\n========== SOURCES ==========\n")
        for source in result["sources"]:
            print(
                f"[{source['id']}] {source['title']}"
            )
            print(
                "File:", source["source"]
            )
            print(
                "Chunk:", source["chunk_id"]
            )
            print()
if __name__ == "__main__":
    main()
