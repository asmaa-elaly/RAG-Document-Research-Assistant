class TextChunker:
    """
    Splits documents into overlapping text chunks
    while preserving source metadata.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        if chunk_size <= 0:
            raise ValueError(
                "chunk_size must be greater than 0."
            )

        if chunk_overlap < 0:
            raise ValueError(
                "chunk_overlap cannot be negative."
            )

        if chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> list[str]:
        """
        Split text into overlapping chunks while trying
        to preserve sentence boundaries.
        """

        chunks = []

        start = 0
        text_length = len(text)

        while start < text_length:

            target_end = start + self.chunk_size

            # Final chunk
            if target_end >= text_length:

                chunk = text[start:].strip()

                if chunk:
                    chunks.append(chunk)

                break

            # Look for a natural boundary
            boundary = max(
                text.rfind(".", start, target_end),
                text.rfind("?", start, target_end),
                text.rfind("!", start, target_end),
                text.rfind("\n", start, target_end),
            )

            # No suitable boundary found
            if boundary <= start:
                end = target_end
            else:
                end = boundary + 1

            chunk = text[start:end].strip()

            if chunk:
                chunks.append(chunk)

            # Preserve overlap
            start = max(
                end - self.chunk_overlap,
                start + 1,
            )

        return chunks

    def chunk_documents(
        self,
        documents: list[dict],
    ) -> list[dict]:
        """
        Split page-level documents into chunks
        while preserving metadata.
        """

        chunks = []

        for document in documents:

            text = document["text"]
            metadata = document["metadata"]

            page_chunks = self.split_text(text)

            for chunk_index, chunk_text in enumerate(
                page_chunks
            ):

                chunk_metadata = {
                    **metadata,
                    "chunk_id": chunk_index,
                }

                chunks.append(
                    {
                        "text": chunk_text,
                        "metadata": chunk_metadata,
                    }
                )

        return chunks