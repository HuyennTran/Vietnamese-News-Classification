"""Skip-gram with negative sampling (Mikolov et al., 2013), implemented in PyTorch."""
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn import functional as F

from src.common.config import project_path
from src.common.data_utils import load_json, read_labeled_csv, save_json
from src.common.tokenization import tokenize

PAD_TOKEN, UNK_TOKEN = "<PAD>", "<UNK>"
PAD_ID, UNK_ID = 0, 1
ALGORITHM = "sgns_pytorch"
IMPLEMENTATION = "self_implemented_skipgram_negative_sampling"


def build_vocabulary(corpus: list[list[str]], min_count: int) -> dict[str, int]:
    counts = Counter(token for sentence in corpus for token in sentence)
    vocab = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
    for token in sorted(counts, key=lambda word: (-counts[word], word)):
        if counts[token] >= min_count and token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def positive_pairs(sentences: list[list[int]], window: int):
    """Yield directed center/context pairs within each headline."""
    for sentence in sentences:
        for index, center in enumerate(sentence):
            for context_index in range(max(0, index - window), min(len(sentence), index + window + 1)):
                if context_index != index:
                    yield center, sentence[context_index]


def sample_negatives(
    cumulative_weights: torch.Tensor,
    contexts: torch.Tensor,
    count: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Draw from the unigram weights conditioned on excluding the true context."""
    lower = cumulative_weights[contexts - 1].unsqueeze(1)
    upper = cumulative_weights[contexts].unsqueeze(1)
    # Draw from a CDF with the true context's interval removed, then restore
    # the interval's width above the gap before looking up each sampled ID.
    draws = torch.rand(
        (len(contexts), count), dtype=cumulative_weights.dtype,
        device=contexts.device, generator=generator,
    ) * (cumulative_weights[-1] - (upper - lower))
    draws = torch.where(draws >= lower, draws + (upper - lower), draws)
    return torch.searchsorted(cumulative_weights, draws, right=True)


class SGNS(nn.Module):
    def __init__(self, vocab_size: int, vector_size: int) -> None:
        super().__init__()
        self.input_embeddings = nn.Embedding(vocab_size, vector_size, padding_idx=PAD_ID)
        self.output_embeddings = nn.Embedding(vocab_size, vector_size, padding_idx=PAD_ID)
        with torch.no_grad():
            bound = 0.5 / vector_size
            self.input_embeddings.weight.uniform_(-bound, bound)
            self.input_embeddings.weight[PAD_ID].zero_()
            self.output_embeddings.weight.zero_()

    def forward(
        self, centers: torch.Tensor, contexts: torch.Tensor, negatives: torch.Tensor,
    ) -> torch.Tensor:
        center_vectors = self.input_embeddings(centers)
        positive_scores = (center_vectors * self.output_embeddings(contexts)).sum(dim=-1)
        negative_scores = (center_vectors.unsqueeze(1) * self.output_embeddings(negatives)).sum(dim=-1)
        return -(F.logsigmoid(positive_scores) + F.logsigmoid(-negative_scores).sum(dim=-1)).mean()


def train_sgns(
    corpus: list[list[str]], settings: dict, seed: int, device: torch.device,
) -> tuple[torch.Tensor, dict[str, int], dict]:
    if any(settings[key] < 1 for key in (
        "vector_size", "window", "min_count", "negative", "epochs", "batch_size",
    )):
        raise ValueError("SGNS dimensions, window, counts, epochs, and batch size must be positive")
    if not 0 <= settings["negative_power"] <= 1 or not settings["learning_rate"] > 0:
        raise ValueError("SGNS negative_power must be in [0, 1] and learning_rate must be positive")

    vocab = build_vocabulary(corpus, settings["min_count"])
    sentences = [
        [vocab.get(token, UNK_ID) if token != PAD_TOKEN else UNK_ID for token in sentence]
        for sentence in corpus
    ]
    counts = torch.bincount(
        torch.tensor([idx for sentence in sentences for idx in sentence], dtype=torch.long),
        minlength=len(vocab),
    )
    if counts.count_nonzero().item() < 2:
        raise ValueError("SGNS needs at least two observed token IDs. Try reducing embedding.min_count.")
    pairs = torch.tensor(list(positive_pairs(sentences, settings["window"])), dtype=torch.long)
    if not len(pairs):
        raise ValueError("SGNS needs at least one headline with two segmented words")

    weights = counts.double()
    cumulative = torch.where(counts > 0, weights.pow(settings["negative_power"]), 0).cumsum(0).to(device)
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    sampler = torch.Generator(device=device).manual_seed(seed)
    model = SGNS(len(vocab), settings["vector_size"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])

    losses = []
    for epoch in range(1, settings["epochs"] + 1):
        loss_sum = 0.0
        for indices in torch.randperm(len(pairs), generator=shuffle).split(settings["batch_size"]):
            centers, contexts = pairs[indices].to(device).unbind(dim=1)
            negatives = sample_negatives(cumulative, contexts, settings["negative"], sampler)
            optimizer.zero_grad(set_to_none=True)
            loss = model(centers, contexts, negatives)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(indices)
        losses.append(loss_sum / len(pairs))
        print(f"SGNS epoch {epoch:02d} | loss={losses[-1]:.4f}", flush=True)

    matrix = model.input_embeddings.weight.detach().cpu()
    if counts[UNK_ID] == 0:
        matrix[UNK_ID] = matrix[UNK_ID + 1:].mean(dim=0)
    return matrix, vocab, {
        "num_sequences": len(corpus),
        "num_tokens": counts.sum().item(),
        "num_positive_pairs": len(pairs),
        "vocab_size": len(vocab),
        "epoch_losses": losses,
    }


def load_or_train_embeddings(config: dict, device: torch.device) -> tuple[torch.Tensor, dict, dict]:
    """Reuse a compatible artifact or build it from the configured training split."""
    data, embedding = config["data"], config["embedding"]
    path = project_path(data["train_csv"])
    digest = sha256(path.read_bytes()).hexdigest()
    settings = {key: embedding[key] for key in (
        "vector_size", "window", "min_count", "negative", "negative_power", "epochs",
        "batch_size", "learning_rate",
    )}
    token_options = {key: embedding[key] for key in ("tokenizer", "lowercase")}
    signature = {
        "format_version": 1,
        "algorithm": ALGORITHM,
        "implementation": IMPLEMENTATION,
        "train_sha256": digest,
        "text_column": data["text_column"],
        "label_column": data["label_column"],
        "seed": config["training"]["seed"],
        "tokenization": token_options,
        "underthesea_version": version("underthesea") if token_options["tokenizer"] == "underthesea" else None,
        "settings": settings,
    }
    key = sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    root = project_path(embedding["output_dir"])
    artifact = root / key
    if not artifact.is_dir():
        frame = read_labeled_csv(path, data["text_column"], data["label_column"])
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError("Training CSV changed while loading it. Run prepare again.")
        corpus = [tokenize(text, **token_options) for text in frame[data["text_column"]]]
        matrix, vocab, counts = train_sgns(corpus, settings, signature["seed"], device)
        if not torch.isfinite(matrix).all():
            raise ValueError("SGNS produced non-finite embedding weights")
        meta = {
            **signature, **counts, "source": str(path), "train_only": True,
            "device": str(device), "embedding_dim": settings["vector_size"],
        }
        root.mkdir(parents=True, exist_ok=True)
        # Publish the three matching files together after all writes succeed.
        with TemporaryDirectory(dir=root) as tmp:
            staging = Path(tmp)
            torch.save(matrix, staging / "embedding_matrix.pt")
            save_json(staging / "vocab.json", vocab)
            save_json(staging / "embedding_meta.json", meta)
            try:
                staging.rename(artifact)
            except OSError:
                if not artifact.is_dir():
                    raise
            else:
                return matrix, vocab, meta

    print(f"Reusing SGNS embeddings from {artifact}", flush=True)
    meta = load_json(artifact / "embedding_meta.json")
    vocab = load_json(artifact / "vocab.json")
    matrix = torch.load(artifact / "embedding_matrix.pt", map_location="cpu", weights_only=True)
    if (
        any(meta.get(field) != value for field, value in signature.items())
        or vocab.get(PAD_TOKEN) != PAD_ID or vocab.get(UNK_TOKEN) != UNK_ID
        or sorted(vocab.values()) != list(range(len(vocab)))
        or matrix.shape != (len(vocab), settings["vector_size"])
        or not torch.isfinite(matrix).all() or matrix[PAD_ID].count_nonzero().item()
    ):
        raise ValueError(f"Invalid SGNS artifacts in {artifact}")
    return matrix, vocab, meta
