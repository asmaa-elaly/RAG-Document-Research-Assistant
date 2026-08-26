import torch
import transformers
import sentence_transformers
import faiss
import pypdf
import gradio

print("Environment is ready!")
print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("Sentence Transformers:", sentence_transformers.__version__)
print("CUDA available:", torch.cuda.is_available())