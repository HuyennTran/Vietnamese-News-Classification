"""Parallel convolution and max-over-time pooling for headline classification."""
import torch
from torch import nn
from torch.nn import functional as F


class TextCNN(nn.Module):
    def __init__(
        self,
        embedding_weights: torch.Tensor,
        num_classes: int,
        kernel_sizes: list[int],
        num_filters: int,
        dropout: float,
        freeze_embeddings: bool,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        if not kernel_sizes or min(kernel_sizes) < 1:
            raise ValueError("model.kernel_sizes must contain positive integers")
        self.padding_idx = padding_idx
        self.min_width = max(kernel_sizes)
        self.embedding = nn.Embedding.from_pretrained(
            embedding_weights.clone(), freeze=freeze_embeddings, padding_idx=padding_idx,
        )
        self.convolutions = nn.ModuleList(
            nn.Conv1d(self.embedding.embedding_dim, num_filters, size) for size in kernel_sizes
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Pool full-token windows, or one zero-padded window for short headlines."""
        if token_ids.size(1) < self.min_width:
            token_ids = F.pad(token_ids, (0, self.min_width - token_ids.size(1)), value=self.padding_idx)
        tokens = token_ids.ne(self.padding_idx)
        lengths = tokens.sum(dim=1, keepdim=True)
        embeddings = self.embedding(token_ids).masked_fill(~tokens.unsqueeze(-1), 0)
        channels = embeddings.transpose(1, 2)
        features = []
        for conv in self.convolutions:
            activations = conv(channels).relu()
            positions = torch.arange(activations.size(-1), device=token_ids.device)
            valid_count = (lengths - conv.kernel_size[0] + 1).clamp_min(1)
            # Inputs are right-padded. Invalid windows must not win through bias
            # or through filters that happen to score highly on partial windows.
            valid = (positions < valid_count) & (lengths > 0)
            pooled = activations.masked_fill(~valid.unsqueeze(1), 0).amax(dim=-1)
            features.append(pooled)
        return self.classifier(self.dropout(torch.cat(features, dim=1)))
