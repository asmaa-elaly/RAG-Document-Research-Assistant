from pathlib import Path
import re

from pypdf import PdfReader

from .text_quality import TextQualityChecker


class PDFLoader:
    """
    Loads a PDF document and extracts text page by page.

    Each page is returned together with metadata so that
    we can trace retrieved chunks back to their source.
    """

    def __init__(self, file_path: str):
        self.file_path = Path(file_path)

        if not self.file_path.exists():
            raise FileNotFoundError(
                f"PDF file not found: {self.file_path}"
            )

        if self.file_path.suffix.lower() != ".pdf":
            raise ValueError(
                "The provided file must be a PDF."
            )

        # Initialize text quality checker
        self.quality_checker = TextQualityChecker()

    @staticmethod
    def clean_text(text: str) -> str:
        """
        Perform conservative text cleaning.

        We avoid aggressive transformations because
        document structure may be useful for retrieval.
        """

        # Remove null characters
        text = text.replace("\x00", " ")

        # Normalize spaces and tabs
        text = re.sub(r"[ \t]+", " ", text)

        # Normalize excessive blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    def load(self) -> list[dict]:
        """
        Extract text from every page while preserving
        source, page-level metadata, and text quality information.
        """

        reader = PdfReader(str(self.file_path))

        documents = []

        for page_number, page in enumerate(
            reader.pages,
            start=1
        ):
            # Extract raw text
            raw_text = page.extract_text() or ""

            # Clean extracted text
            text = self.clean_text(raw_text)

            # Evaluate text quality
            quality = self.quality_checker.check(text)

            # Store page content + metadata
            documents.append(
                {
                    "text": text,
                    "metadata": {
                        "source": self.file_path.name,
                        "page": page_number,
                        "file_path": str(self.file_path),
                        "quality": quality,
                    },
                }
            )

        return documents