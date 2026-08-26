import gradio as gr
from pathlib import Path
from src.ingestion.pdf_loader import PDFLoader
from src.chunking.text_chunker import TextChunker
from src.embeddings.embedding_model import EmbeddingModel
from src.retrieval.vector_store import FAISSVectorStore
from src.generation.generator import Generator
from src.pipeline.rag_pipeline import RAGPipeline

# ==========================================
# 1. تجهيز النظام والموديلات (بيشتغل مرة واحدة)
# ==========================================
print("Loading models and initializing the RAG pipeline... Please wait.")

BASE_DIR = Path(__file__).resolve().parent
# بنحدد مسار الفايل بناءً على الهيكل بتاعك
PDF_PATH = BASE_DIR / "data" / "raw" / "rag_paper.pdf"

# تحميل وتقطيع الـ PDF
loader = PDFLoader(str(PDF_PATH))
documents = loader.load()
chunker = TextChunker(chunk_size=1000, chunk_overlap=200)
chunks = chunker.chunk_documents(documents)

# عمل الـ Embeddings
embedding_model = EmbeddingModel()
texts = [chunk["text"] for chunk in chunks]
embeddings = embedding_model.encode(texts)

# تخزين المتجهات في FAISS
vector_store = FAISSVectorStore(dimension=embeddings.shape[1])
vector_store.add(embeddings, chunks)

# تجهيز الـ Generator والـ Pipeline
generator = Generator()
pipeline = RAGPipeline(
    embedding_model=embedding_model,
    vector_store=vector_store,
    generator=generator,
    top_k=3 # قللنا العدد لـ 3 عشان الإجابة تبقى أسرع وأدق
)

print("System is ready!")

# ==========================================
# 2. الدالة اللي هتربط الواجهة بالـ Pipeline
# ==========================================
def ask_question(question):
    if not question.strip():
        return "Please enter a valid question.", ""
    
    try:
        # بننادي على الـ pipeline بتاعك
        result = pipeline.answer(question)
        answer = result["answer"]
        
        # تظبيط شكل المصادر عشان تظهر بشكل حلو للمستخدم
        sources_text = "### 📚 Retrieved Sources:\n\n"
        retrieved_chunks = result.get("retrieved_chunks", [])
        
        for i, chunk in enumerate(retrieved_chunks, start=1):
            page = chunk["metadata"].get("page", "Unknown")
            score = chunk.get("score", 0)
            text_snippet = chunk["text"][:250] + "..." # بناخد أول 250 حرف بس
            
            sources_text += f"**Source {i} (Page {page}) - Score: {score:.4f}**\n"
            sources_text += f"> {text_snippet}\n\n"
            
        return answer, sources_text
    
    except Exception as e:
        # لو حصل أي Error النظام مش هيقع وهيطلع رسالة شيك
        return f"⚠️ An error occurred: {str(e)}", ""

# ==========================================
# 3. واجهة المستخدم (Gradio UI)
# ==========================================
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🤖 RAG Document Research Assistant")
    gr.Markdown(f"**Loaded Document:** `{PDF_PATH.name}` | Ask any question related to this document.")
    
    with gr.Row():
        with gr.Column(scale=2):
            query_input = gr.Textbox(
                label="Your Question", 
                placeholder="E.g., What is Retrieval-Augmented Generation?",
                lines=2
            )
            submit_btn = gr.Button("Ask Assistant", variant="primary")
            answer_output = gr.Textbox(label="Generated Answer", lines=6, interactive=False)
            
        with gr.Column(scale=1):
            sources_output = gr.Markdown(label="Sources")
            
    # ربط الزرار بالدالة
    submit_btn.click(
        fn=ask_question, 
        inputs=query_input, 
        outputs=[answer_output, sources_output]
    )
    # عشان لو داس Enter يشتغل برضه
    query_input.submit(
        fn=ask_question, 
        inputs=query_input, 
        outputs=[answer_output, sources_output]
    )

if __name__ == "__main__":
    demo.launch(share=False)