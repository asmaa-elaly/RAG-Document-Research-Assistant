from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class Generator:
    """
    Generates answers using a sequence-to-sequence language model.
    """

    def __init__(
        self,
        model_name: str = "google/flan-t5-small",
        max_input_length: int = 512,
        max_new_tokens: int = 150,
    ):
        self.model_name = model_name
        self.max_input_length = max_input_length
        self.max_new_tokens = max_new_tokens

        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        print("Loading language model...")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name
        )

        print("Generator ready.")

    def generate(
        self,
        prompt: str,
    ) -> str:

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_length,
        )

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
        )

        answer = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True,
        )

        return answer