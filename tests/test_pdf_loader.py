from src.ingestion.pdf_loader import PDFLoader


PDF_PATH = "data/raw/rag_paper.pdf"


def main():

    loader = PDFLoader(PDF_PATH)

    pages = loader.load()

    print(f"Loaded pages: {len(pages)}")

    for page in pages[:3]:

        print("\n" + "=" * 70)

        print("Source:", page["metadata"]["source"])
        print("Page:", page["metadata"]["page"])

        print("\nText preview:")
        print(page["text"][:500])


if __name__ == "__main__":
    main()