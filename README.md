#  RAG Document Research Assistant

## Overview
This project implements a complete **Retrieval-Augmented Generation (RAG)** pipeline from scratch. It allows users to query information from a provided PDF document, retrieving the most relevant chunks of text and generating accurate, context-aware answers. 

The system is designed with modularity and clean architecture in mind, separating data ingestion, chunking, embedding, retrieval, and generation into distinct components.

##  Key Features
*   **Document Ingestion:** Automated loading and cleaning of PDF documents using `pypdf`.
*   **Smart Text Chunking:** Overlapping text chunking strategy that prioritizes paragraph and sentence boundaries to preserve semantic meaning.
*   **Vector Retrieval:** Fast and efficient similarity search using `FAISS` and `SentenceTransformers` (all-MiniLM-L6-v2).
*   **Gradio User Interface:** An interactive web UI that displays both the generated answer and the retrieved source text with exact page numbers for verification.
*   **LLM Generation:** Grounded answer generation using Hugging Face's `google/flan-t5-small` to prevent hallucinations.

##  Tech Stack
*   **Backend:** Python
*   **Machine Learning:** PyTorch, Transformers, Sentence-Transformers
*   **Vector Database:** FAISS
*   **Frontend:** Gradio UI

##  How to Run

1. **Clone the repository:**
   ```bash
   git clone <your-github-repo-link>
   cd RAG-Document-Research-Assistant