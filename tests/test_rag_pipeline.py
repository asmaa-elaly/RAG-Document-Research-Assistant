from pathlib import Path

from src.ingestion.pdf_loader import PDFLoader
from src.chunking.text_chunker import TextChunker
from src.embeddings.embedding_model import EmbeddingModel
from src.retrieval.vector_store import FAISSVectorStore
from src.generation.generator import Generator
from src.pipeline.rag_pipeline import RAGPipeline


BASE_DIR = Path(__file__).resolve().parent.parent

PDF_PATH = BASE_DIR / "data" / "raw" / "rag_paper.pdf"


def main():

    # ==================================================
    # 1. Load PDF
    # ==================================================

    print("\n[1/7] Loading PDF...")

    loader = PDFLoader(PDF_PATH)
    documents = loader.load()

    print(f"✓ Pages loaded: {len(documents)}")


    # ==================================================
    # 2. Chunk documents
    # ==================================================

    print("\n[2/7] Chunking documents...")

    chunker = TextChunker(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = chunker.chunk_documents(documents)

    print(f"✓ Chunks created: {len(chunks)}")


    # ==================================================
    # 3. Create embeddings
    # ==================================================

    print("\n[3/7] Loading embedding model...")

    embedding_model = EmbeddingModel()

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = embedding_model.encode(texts)

    print(f"✓ Embedding shape: {embeddings.shape}")


    # ==================================================
    # 4. Create FAISS index
    # ==================================================

    print("\n[4/7] Creating FAISS vector store...")

    dimension = embeddings.shape[1]

    vector_store = FAISSVectorStore(
        dimension=dimension
    )

    vector_store.add(
        embeddings,
        chunks,
    )

    print(f"✓ Vectors in index: {len(vector_store)}")


    # ==================================================
    # 5. Create Generator
    # ==================================================

    print("\n[5/7] Creating generator...")

    generator = Generator()

    print("✓ Generator ready")


    # ==================================================
    # 6. Create RAG Pipeline
    # ==================================================

    print("\n[6/7] Creating RAG pipeline...")

    pipeline = RAGPipeline(
        embedding_model=embedding_model,
        vector_store=vector_store,
        generator=generator,
        top_k=5,
    )

    print("✓ Pipeline ready")


    # ==================================================
    # 7. Ask question
    # ==================================================

    question = "What is Retrieval-Augmented Generation?"

    print("\n" + "=" * 70)
    print("QUESTION")
    print("=" * 70)

    print(question)

    print("\nRunning RAG pipeline...")

    result = pipeline.answer(question)


    # ==================================================
    # Answer
    # ==================================================

    print("\n" + "=" * 70)
    print("ANSWER")
    print("=" * 70)

    print(result["answer"])


    # ==================================================
    # Sources
    # ==================================================

    print("\n" + "=" * 70)
    print("SOURCES")
    print("=" * 70)

    retrieved_chunks = result.get(
        "retrieved_chunks",
        []
    )

    for i, chunk in enumerate(
        retrieved_chunks,
        start=1,
    ):

        metadata = chunk.get("metadata", {})

        print(f"\nSource {i}")

        print(
            f"Page: {metadata.get('page', 'Unknown')}"
        )

        print(
            f"Score: {chunk.get('score', 0):.4f}"
        )

        text = chunk.get("text", "")

        print(
            f"Text: {text[:300]}..."
        )


if __name__ == "__main__":
    main()