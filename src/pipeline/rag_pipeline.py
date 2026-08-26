from src.generation.prompt_builder import PromptBuilder


class RAGPipeline:
    """
    End-to-end RAG pipeline.

    Flow:
        Question
            ↓
        Embedding
            ↓
        FAISS Retrieval
            ↓
        Prompt Construction
            ↓
        Generation
            ↓
        Answer
    """

    def __init__(
        self,
        embedding_model,
        vector_store,
        generator,
        top_k: int = 5,
    ):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.generator = generator
        self.prompt_builder = PromptBuilder()
        self.top_k = top_k

    def answer(self, question: str) -> dict:

        print("RAG STEP 1: Encoding question...", flush=True)

        query_embedding = self.embedding_model.encode_one(
            question
        )

        print("RAG STEP 2: Searching FAISS...", flush=True)

        retrieved_chunks = self.vector_store.search(
            query_embedding,
            top_k=self.top_k,
        )

        print(
            f"RAG STEP 3: Retrieved {len(retrieved_chunks)} chunks",
            flush=True,
        )

        print("RAG STEP 4: Building prompt...", flush=True)

        prompt = self.prompt_builder.build(
            question=question,
            retrieved_chunks=retrieved_chunks,
        )

        print("RAG STEP 5: Prompt built!", flush=True)

        print("\n--- PROMPT ---")
        print(prompt)
        print("--- END PROMPT ---\n")

        print("RAG STEP 6: Generating answer...", flush=True)

        answer = self.generator.generate(prompt)

        print("RAG STEP 7: Answer generated!", flush=True)

        return {
            "question": question,
            "answer": answer,
            "retrieved_chunks": retrieved_chunks,
        }