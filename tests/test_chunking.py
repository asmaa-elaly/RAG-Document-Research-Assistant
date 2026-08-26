from src.ingestion.pdf_loader import PDFLoader
from src.chunking.text_chunker import TextChunker


PDF_PATH = "data/raw/rag_paper.pdf"


def main():

    print("Loading PDF...")

    loader = PDFLoader(PDF_PATH)
    documents = loader.load()

    print(f"Pages loaded: {len(documents)}")

    print("Creating chunker...")

    chunker = TextChunker(
        chunk_size=1000,
        chunk_overlap=200,
    )

    print("Creating chunks...")

    chunks = chunker.chunk_documents(documents)

    print(f"Total chunks: {len(chunks)}")

    print("\n" + "=" * 70)

    for chunk in chunks[:5]:

        print(
            f"Source: {chunk['metadata']['source']}"
        )

        print(
            f"Page: {chunk['metadata']['page']}"
        )

        print(
            f"Chunk ID: {chunk['metadata']['chunk_id']}"
        )

        print(
            f"Characters: {len(chunk['text'])}"
        )

        print("\nText:")
        print(chunk["text"][:300])

        print("\n" + "-" * 70)


if __name__ == "__main__":
    main()