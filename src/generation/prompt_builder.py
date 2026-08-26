class PromptBuilder:
    """
    Builds grounded prompts for the language model.
    """

    def __init__(self, max_context_chars: int = 5000):
        self.max_context_chars = max_context_chars

    def build(
        self,
        question: str,
        retrieved_chunks: list[dict],
    ) -> str:

        context_parts = []

        for i, chunk in enumerate(retrieved_chunks, start=1):

            text = chunk["text"]
            metadata = chunk["metadata"]

            source = metadata.get("source", "unknown")
            page = metadata.get("page", "unknown")

            context_parts.append(
                f"[Source {i} | {source} | Page {page}]\n"
                f"{text}"
            )

        context = "\n\n".join(context_parts)

        context = context[:self.max_context_chars]

        prompt = f"""
You are a document research assistant.

Answer the user's question using ONLY the information
provided in the context below.

If the context does not contain enough information to answer
the question, say:
"I don't have enough information in the provided document."

Do not invent facts.
Do not use outside knowledge.

Context:
--------------------
{context}
--------------------

Question:
{question}

Answer:
"""

        return prompt.strip()