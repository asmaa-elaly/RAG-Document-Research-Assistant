from src.embeddings.embedding_model import EmbeddingModel


def main():

    model = EmbeddingModel()

    texts = [
        "What is Retrieval-Augmented Generation?",
        "RAG combines retrieval with language generation.",
        "The weather is very hot today.",
    ]

    embeddings = model.encode(texts)

    print("Embedding shape:")
    print(embeddings.shape)

    print("\nFirst vector:")
    print(embeddings[0][:10])


if __name__ == "__main__":
    main()