from src.ingestion.pdf_loader import PDFLoader
from src.ingestion.text_quality import TextQualityChecker


PDF_PATH = "data/raw/rag_paper.pdf"


def main():

    loader = PDFLoader(PDF_PATH)
    pages = loader.load()

    checker = TextQualityChecker()

    for page in pages:

        text = page["text"]
        metadata = page["metadata"]

        result = checker.check(text)

        print(
            f"Page {metadata['page']:>2} | "
            f"Characters: {result['character_count']:>5} | "
            f"Ratio: {result['alphanumeric_ratio']:.2f} | "
            f"Status: {result['reason']}"
        )


if __name__ == "__main__":
    main()