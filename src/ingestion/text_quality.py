import re


class TextQualityChecker:

    def __init__(
        self,
        min_characters: int = 50,
        min_alphanumeric_ratio: float = 0.5,
    ):
        self.min_characters = min_characters
        self.min_alphanumeric_ratio = min_alphanumeric_ratio

    def alphanumeric_ratio(self, text: str) -> float:
        """
        Calculate the percentage of characters that are
        letters or numbers.
        """

        if not text:
            return 0.0

        alphanumeric_chars = sum(
            char.isalnum()
            for char in text
        )

        return alphanumeric_chars / len(text)

    def check(self, text: str) -> dict:
        """
        Evaluate whether extracted text is likely usable.
        """

        text = text.strip()

        if not text:
            return {
                "is_valid": False,
                "reason": "empty_text",
                "character_count": 0,
                "alphanumeric_ratio": 0.0,
            }

        character_count = len(text)
        ratio = self.alphanumeric_ratio(text)

        if character_count < self.min_characters:
            return {
                "is_valid": False,
                "reason": "too_short",
                "character_count": character_count,
                "alphanumeric_ratio": ratio,
            }

        if ratio < self.min_alphanumeric_ratio:
            return {
                "is_valid": False,
                "reason": "low_alphanumeric_ratio",
                "character_count": character_count,
                "alphanumeric_ratio": ratio,
            }

        return {
            "is_valid": True,
            "reason": "valid",
            "character_count": character_count,
            "alphanumeric_ratio": ratio,
        }