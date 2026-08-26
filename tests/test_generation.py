from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "google/flan-t5-small"

print("STEP 1: Loading tokenizer...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

print("STEP 2: Tokenizer loaded!", flush=True)

print("STEP 3: Loading model...", flush=True)

model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_NAME
)

print("STEP 4: Model loaded!", flush=True)

prompt = "What is Retrieval-Augmented Generation?"

print("STEP 5: Generating...", flush=True)

inputs = tokenizer(
    prompt,
    return_tensors="pt",
)

outputs = model.generate(
    **inputs,
    max_new_tokens=50,
)

answer = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True,
)

print("\nANSWER:")
print(answer)

print("\nDONE!")