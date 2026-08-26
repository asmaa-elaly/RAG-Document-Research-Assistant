from src.generation.prompt_builder import PromptBuilder


def main():

    chunks = [
        {
            "text": "RAG combines retrieval with language generation.",
            "metadata": {
                "source": "rag_paper.pdf",
                "page": 1,
            },
        },
        {
            "text": "The retrieval component provides relevant information to the generator.",
            "metadata": {
                "source": "rag_paper.pdf",
                "page": 3,
            },
        },
    ]

    question = "What is Retrieval-Augmented Generation?"

    builder = PromptBuilder()

    prompt = builder.build(
        question=question,
        retrieved_chunks=chunks,
    )

    print("=" * 70)
    print("Generated Prompt")
    print("=" * 70)
    print(prompt)
    print("=" * 70)


if __name__ == "__main__":
    main()