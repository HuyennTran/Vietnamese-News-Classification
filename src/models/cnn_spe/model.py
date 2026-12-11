"""Lightweight single-CNN text classifier with sinusoidal positional encoding.

Oh & Kim (AACL-IJCNLP 2020):
  static word embedding + SPE -> one linear Conv1D -> LayerNorm
  -> global max and average pooling -> concatenation -> dropout
  -> fully connected classification layer.

Implementation decisions not fully specified by the paper:
- LayerNorm operates over the filter dimension at each valid time position.
- Right-padding is masked out from both global pooling branches.
- For inputs shorter than kernel_size, the first padded convolution window
  is retained so inference can still produce a prediction.
"""
from __future__ import annotations

import math

import torch
from torch import nn


def sinusoidal_positions(max_length: int, dim: int) -> torch.Tensor:
    """Return a fixed [max_length, dim] positional encoding matrix."""
    if max_length <= 0 or dim <= 0:
        raise ValueError("max_length and dim must both be positive")
    positions = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
    even_indices = torch.arange(0, dim, 2, dtype=torch.float32)
    angles = positions * torch.exp(-math.log(10000.0) * even_indices / dim)
    pe = torch.zeros((max_length, dim), dtype=torch.float32)
    pe[:, 0::2] = torch.sin(angles)
    odd_count = pe[:, 1::2].shape[1]
    if odd_count:
        pe[:, 1::2] = torch.cos(angles[:, :odd_count])
    return pe


class CNNSPE(nn.Module):
    """CNN-SPE with paper-like defaults and optional ablation switches.

    Args:
        embedding_weights: [vocab_size, embedding_dim] float tensor.
        num_classes: Count of output labels.
        max_length: Token sequence length used by the data pipeline.
        pad_id: Reserved token ID for right-padding (default: 0).
        use_spe: False creates a controlled no-SPE ablation.
        trainable_embeddings: True tests word embedding fine-tuning.
    """

    def __init__(
        self,
        embedding_weights: torch.Tensor,
        num_classes: int,
        max_length: int = 64,
        pad_id: int = 0,
        kernel_size: int = 3,
        num_filters: int = 128,
        dropout: float = 0.1,
        use_spe: bool = True,
        trainable_embeddings: bool = False,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if embedding_weights.ndim != 2:
            raise ValueError("embedding_weights must have shape [vocab_size, embedding_dim]")
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if max_length < kernel_size or kernel_size < 1:
            raise ValueError("max_length must be >= kernel_size >= 1")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if num_filters < 1:
            raise ValueError("num_filters must be positive")
        if not 0 <= pad_id < embedding_weights.shape[0]:
            raise ValueError("pad_id is outside the embedding vocabulary")

        dim = int(embedding_weights.shape[1])
        self.max_length = int(max_length)
        self.pad_id = int(pad_id)
        self.kernel_size = int(kernel_size)
        self.use_spe = bool(use_spe)
        self.trainable_embeddings = bool(trainable_embeddings)

        self.embedding = nn.Embedding.from_pretrained(
            embedding_weights.detach().float().clone(),
            freeze=not trainable_embeddings,
            padding_idx=pad_id,
        )
        self.register_buffer("pe", sinusoidal_positions(max_length, dim))
        self.conv = nn.Conv1d(dim, num_filters, kernel_size, bias=True)
        self.norm = nn.LayerNorm(num_filters, eps=norm_eps)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * num_filters, num_classes)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return [batch, num_classes] *logits* (no softmax before CE loss)."""
        if token_ids.ndim != 2:
            raise ValueError("Expected token_ids with shape [batch, length]")
        _, length = token_ids.shape
        if not self.kernel_size <= length <= self.max_length:
            raise ValueError("Sequence length must be between kernel_size and max_length")
        valid_tokens = token_ids.ne(self.pad_id)
        if (valid_tokens.sum(dim=1) == 0).any():
            raise ValueError("An all-padding text sequence cannot be classified")

        # [B, L] -> [B, L, D]; positional encoding is NOT added to padding.
        x = self.embedding(token_ids)
        if self.use_spe:
            x = x + self.pe[:length].unsqueeze(0)
        x = x * valid_tokens.unsqueeze(-1)

        # [B, L, D] -> [B, F, L - K + 1] -> [B, L - K + 1, F].
        # Paper specifies LINEAR activation: no ReLU/Tanh after convolution.
        features = self.conv(x.transpose(1, 2)).transpose(1, 2)
        features = self.norm(features)

        # Only use convolution windows fully contained in real right-padded text.
        # For 1-2 token titles, keep the one partially padded window.
        valid_lengths = valid_tokens.sum(dim=1)
        valid_window_counts = (valid_lengths - self.kernel_size + 1).clamp(min=1)
        windows = torch.arange(features.shape[1], device=features.device)
        valid_windows = windows.unsqueeze(0) < valid_window_counts.unsqueeze(1)

        # Parallel masked global max and mean pooling: each branch [B, F].
        masked_max = features.masked_fill(
            ~valid_windows.unsqueeze(-1), torch.finfo(features.dtype).min
        )
        max_pool = masked_max.max(dim=1).values
        mask = valid_windows.unsqueeze(-1).to(dtype=features.dtype)
        avg_pool = (features * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        merged = torch.cat([max_pool, avg_pool], dim=1)  # [B, 2 * F]
        return self.classifier(self.dropout(merged))
