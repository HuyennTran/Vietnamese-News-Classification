"""Train Word2Vec on the TRAIN split ONLY (no CLI; settings come from YAML).

This is a self-trained embedding using Gensim, not a from-scratch
implementation of the Word2Vec optimization algorithm.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.common.config import project_path
from src.common.data_utils import save_json
from .text_utils import PAD_TOKEN, PAD_ID, UNK_TOKEN, UNK_ID, tokenize


def prepare(config: dict) -> None:
    from gensim.models import Word2Vec  # only needed for 'prepare'

    data = config["data"]
    embed = config["embedding"]
    train_csv = project_path(data["train_csv"])
    output = project_path(embed["output_dir"])
    frame = pd.read_csv(train_csv)
    text_col = data["text_column"]
    if text_col not in frame.columns:
        raise ValueError(f"Missing text column {text_col!r} in {train_csv}; found {list(frame.columns)}")

    body_col = embed.get("body_column")
    use_body = bool(body_col) and body_col in frame.columns and body_col != text_col
    if body_col and not use_body:
        print(f"NOTE: body column {body_col!r} unavailable; learning Word2Vec from {text_col!r} only")

    tokenizer = str(embed.get("tokenizer", "underthesea"))
    lowercase = bool(embed.get("lowercase", True))
    corpus = []
    for _, row in frame.iterrows():
        for col in ([text_col, body_col] if use_body else [text_col]):
            value = row[col]
            if pd.isna(value) or not str(value).strip():
                continue
            words = tokenize(value, tokenizer=tokenizer, lowercase=lowercase)
            if words:
                corpus.append(words)

    if not corpus:
        raise ValueError("Training split contains no usable text for Word2Vec")
    seed = int(config["training"].get("seed", 42))
    dim = int(embed["vector_size"])
    w2v = Word2Vec(
        sentences=corpus,
        vector_size=dim,
        window=int(embed.get("window", 5)),
        min_count=int(embed.get("min_count", 2)),
        sg=int(embed.get("sg", 1)),
        negative=int(embed.get("negative", 5)),
        epochs=int(embed.get("epochs", 20)),
        seed=seed,
        workers=1,  # easier to reproduce than multi-worker Word2Vec
    )
    if len(w2v.wv) == 0:
        raise ValueError("Word2Vec vocabulary is empty. Lower embedding.min_count.")

    vocab = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
    for token in w2v.wv.index_to_key:
        if token not in vocab:
            vocab[token] = len(vocab)
    rng = np.random.default_rng(seed)
    vectors = rng.normal(0.0, 0.05, size=(len(vocab), dim)).astype("float32")
    vectors[PAD_ID] = 0
    for token, idx in vocab.items():
        if idx >= 2:
            vectors[idx] = w2v.wv[token]

    output.mkdir(parents=True, exist_ok=True)
    w2v.save(str(output / "word2vec.model"))
    torch.save(torch.from_numpy(vectors), output / "embedding_matrix.pt")
    save_json(output / "vocab.json", vocab)
    save_json(output / "embedding_meta.json", {
        "source": str(train_csv), "train_only": True,
        "text_col": text_col, "body_col": body_col if use_body else None,
        "tokenizer": tokenizer, "lowercase": lowercase,
        "embedding_dim": dim, "window": int(embed.get("window", 5)),
        "sg": int(embed.get("sg", 1)), "epochs": int(embed.get("epochs", 20)),
        "min_count": int(embed.get("min_count", 2)),
        "num_sequences": len(corpus),
        "num_tokens": sum(len(s) for s in corpus),
        "vocab_size": len(vocab), "seed": seed,
    })
    print(f"Word2Vec trained on {len(corpus)} TRAIN-only sequences; {len(vocab)} tokens including PAD/UNK")
    print("Word2Vec artifacts saved:", output)
