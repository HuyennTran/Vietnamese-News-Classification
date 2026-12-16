"""Word segmentation for models using standalone Vietnamese word embeddings."""
from typing import Any

import pandas as pd


def tokenize(text: Any, tokenizer: str = "underthesea", lowercase: bool = True) -> list[str]:
    """Use the *same* tokenizer for Word2Vec, training, and predictions.

    whitespace is appropriate only for pre-segmented Vietnamese text (or
    software smoke tests); raw Vietnamese whitespace separates syllables.
    """
    if text is None or pd.isna(text):
        return []
    value = str(text).strip()
    if not value:
        return []
    if lowercase:
        value = value.lower()
    if tokenizer == "whitespace":
        return value.split()
    if tokenizer == "underthesea":
        try:
            from underthesea import word_tokenize
        except ImportError as exc:
            raise RuntimeError(
                "pip install underthesea or choose --tokenizer whitespace "
                "ONLY if your Vietnamese corpus is already word-segmented."
            ) from exc
        return word_tokenize(value, format="text").split()
    raise ValueError(f"Unsupported tokenizer {tokenizer!r}")
