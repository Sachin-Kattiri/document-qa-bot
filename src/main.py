from query import query_rag_pipeline


def main():
    print("=== Document Q&A Bot ===")
    print("Type 'exit' to quit.\n")

    while True:
        user_query = input("Ask a question: ").strip()
        if user_query.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if not user_query:
            continue

        result = query_rag_pipeline(user_query)

        print("\n--- Answer ---")
        print(result["answer"])
        print("\n--- Citations ---")
        for c in result["citations"]:
            print(f"- {c}")
        print()


if __name__ == "__main__":
    main()
