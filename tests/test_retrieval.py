from src.ingestion.pdf_loader import PDFLoader
from src.chunking.text_chunker import TextChunker
from src.embeddings.embedding_model import EmbeddingModel
from src.retrieval.vector_store import FAISSVectorStore


PDF_PATH = "data/raw/rag_paper.pdf"


def main():

    # --------------------------------
    # 1. Load PDF
    # --------------------------------

    print("Loading PDF...")

    loader = PDFLoader(PDF_PATH)
    documents = loader.load()

    print(f"Pages loaded: {len(documents)}")

    # --------------------------------
    # 2. Chunk documents
    # --------------------------------

    print("\nChunking documents...")

    chunker = TextChunker(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = chunker.chunk_documents(documents)

    print(f"Chunks created: {len(chunks)}")

    # --------------------------------
    # 3. Create embeddings
    # --------------------------------

    print("\nLoading embedding model...")

    embedding_model = EmbeddingModel()

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print("Creating embeddings...")

    embeddings = embedding_model.encode(texts)

    print(
        f"Embedding shape: {embeddings.shape}"
    )

    # --------------------------------
    # 4. Create FAISS index
    # --------------------------------

    dimension = embeddings.shape[1]

    vector_store = FAISSVectorStore(
        dimension=dimension
    )

    # --------------------------------
    # 5. Add vectors
    # --------------------------------

    print("\nAdding vectors to FAISS...")

    vector_store.add(
        embeddings,
        chunks,
    )

    print(
        f"Vectors in index: {len(vector_store)}"
    )

    # --------------------------------
    # 6. Query
    # --------------------------------

    query = (
        "What is the difference between RAG-Token and RAG-Sequence?"
    )

    print("\nQuery:")
    print(query)

    # --------------------------------
    # 7. Embed query
    # --------------------------------

    query_embedding = (
        embedding_model.encode_one(query)
    )

    # --------------------------------
    # 8. Search
    # --------------------------------

    results = vector_store.search(
        query_embedding,
        top_k=5,
    )

    # --------------------------------
    # 9. Display results
    # --------------------------------

    print("\nTop results:")
    print("=" * 70)

    for rank, result in enumerate(
        results,
        start=1,
    ):

        print(
            f"\nRank: {rank}"
        )

        print(
            f"Score: {result['score']:.4f}"
        )

        print(
            f"Source: "
            f"{result['metadata']['source']}"
        )

        print(
            f"Page: "
            f"{result['metadata']['page']}"
        )

        print("\nText:")

        print(
            result["text"][:500]
        )

        print("-" * 70)


if __name__ == "__main__":
    main()