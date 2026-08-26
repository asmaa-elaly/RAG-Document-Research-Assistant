import faiss
import numpy as np


class FAISSVectorStore:
    """
    FAISS-based vector store for similarity search.
    """

    def __init__(self, dimension: int):
        self.dimension = dimension

        # Inner Product is equivalent to cosine similarity
        # when vectors are normalized.
        self.index = faiss.IndexFlatIP(dimension)

        # Keep the original chunks so we can retrieve
        # their text and metadata after FAISS search.
        self.documents = []

    def add(
        self,
        embeddings: np.ndarray,
        documents: list[dict],
    ):
        """
        Add embeddings and their corresponding documents.
        """

        if len(embeddings) != len(documents):
            raise ValueError(
                "Number of embeddings must match "
                "number of documents."
            )

        embeddings = np.asarray(
            embeddings,
            dtype="float32",
        )

        self.index.add(embeddings)

        self.documents.extend(documents)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ):
        """
        Search for the most similar documents.
        """

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32",
        )

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(
                1, -1
            )

        scores, indices = self.index.search(
            query_embedding,
            top_k,
        )

        results = []

        for score, index in zip(
            scores[0],
            indices[0],
        ):

            if index == -1:
                continue

            document = self.documents[index]

            results.append(
                {
                    "score": float(score),
                    "text": document["text"],
                    "metadata": document["metadata"],
                }
            )

        return results

    def __len__(self):
        return self.index.ntotal