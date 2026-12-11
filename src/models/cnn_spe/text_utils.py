"""CNN-SPE-specific Vietnamese tokenization, vocabulary and PyTorch Dataset.

Intentionally NOT in src/common: a different method (e.g. PhoBERT) might
require a completely different tokenizer and token-ID representation.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.common.data_utils import LABEL_COLUMN, resolve_label

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_ID = 0
UNK_ID = 1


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


def encode_text(
    text: Any,
    vocab: dict[str, int],
    max_length: int,
    tokenizer: str,
    lowercase: bool,
) -> list[int]:
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    tokens = tokenize(text, tokenizer=tokenizer, lowercase=lowercase)
    if not tokens:
        raise ValueError("Cannot encode empty text")
    ids = [vocab.get(token, UNK_ID) for token in tokens[:max_length]]
    return ids + [PAD_ID] * (max_length - len(ids))


class NewsDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        vocab: dict[str, int],
        label_to_id: dict[str, int],
        text_col: str,
        max_length: int,
        tokenizer: str,
        lowercase: bool,
    ) -> None:
        if LABEL_COLUMN not in frame.columns:
            raise ValueError("Load labeled CSV with src.common.data_utils.read_labeled_csv first")
        encoded: list[list[int]] = []
        labels: list[int] = []
        for index, row in frame.iterrows():
            try:
                encoded.append(encode_text(row[text_col], vocab, max_length, tokenizer, lowercase))
                labels.append(resolve_label(row[LABEL_COLUMN], label_to_id))
            except ValueError as exc:
                raise ValueError(f"Invalid dataset row {index}: {exc}") from exc
        if not encoded:
            raise ValueError("NewsDataset received no valid samples")
        self.x = torch.tensor(encoded, dtype=torch.long)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]
