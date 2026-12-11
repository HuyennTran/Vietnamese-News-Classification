"""Model-independent classification metrics for all three methods.

The only contract is integer class IDs 0..C-1. No dependence on PyTorch,
CNN-SPE, PhoBERT, fastText, or any model implementation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def classification_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], label_names: Sequence[str]
) -> dict:
    """Calculate comparable metrics on exactly the same class-ID space.

    ``label_names[i]`` MUST be the category name corresponding to shared ID i.
    ``zero_division=0`` keeps absent-class metrics reproducible across methods.
    """
    truth = np.asarray(y_true, dtype=int).reshape(-1)
    pred = np.asarray(y_pred, dtype=int).reshape(-1)
    names = list(label_names)
    if not names:
        raise ValueError("label_names must not be empty")
    if not len(truth) or len(truth) != len(pred):
        raise ValueError("y_true and y_pred must have equal, nonzero length")
    ids = list(range(len(names)))
    if not set(np.concatenate([truth, pred]).tolist()).issubset(set(ids)):
        raise ValueError(f"Found predictions/labels outside shared class IDs: {ids}")
    return {
        "samples": int(len(truth)),
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_precision": float(precision_score(truth, pred, labels=ids, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(truth, pred, labels=ids, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(truth, pred, labels=ids, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(truth, pred, labels=ids, average="weighted", zero_division=0)),
        "classification_report": classification_report(
            truth, pred, labels=ids, target_names=names, zero_division=0, output_dict=True,
        ),
        "confusion_matrix": confusion_matrix(truth, pred, labels=ids).tolist(),
        "label_names": names,
    }


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]],
    label_names: Sequence[str],
    output_path: str | Path,
    *,
    title: str = "Confusion matrix",
) -> None:
    """Save a confusion matrix; available to each method with one import."""
    import matplotlib.pyplot as plt

    cm_array = np.asarray(cm, dtype=int)
    names = list(label_names)
    if cm_array.shape != (len(names), len(names)):
        raise ValueError("Confusion matrix shape must match label_names")
    fig, ax = plt.subplots(figsize=(max(6, len(names)), max(5, len(names))))
    im = ax.imshow(cm_array, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.047, pad=0.04)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i, row in enumerate(cm_array):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha="center", va="center")
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
