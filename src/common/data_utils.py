"""Dataset I/O and class-label contract shared by all 3 NLP methods.

This module does NOT tokenize Vietnamese, build embeddings, or split the data.
Those steps are either already handled by src/preprocess.py or model-specific.

Supported labels.json forms:
  {"education": 0, "sports": 1}
  {"0": "education", "1": "sports"}
  {"label_to_id": {"education": 0, "sports": 1}}
  ["education", "sports"]

The input CSV's label column may contain category names or already-mapped
integer IDs. Shared label IDs are NEVER changed silently.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


LABEL_COLUMN = "_label"


def save_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def normalize_label(value: Any) -> str:
    """Normalize CSV label cells without changing category semantics."""
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    label = str(value).strip()
    if re.fullmatch(r"-?\d+\.0+", label):
        return label.split(".")[0]
    return label


def read_labeled_csv(path: str | Path, text_col: str = "title", label_col: str = "label") -> pd.DataFrame:
    """Load a split with the specified columns; add a model-neutral ``_label``.

    Invalid/empty text and labels are dropped. This DOES NOT redo the group's
    preprocessing (cleaning, deduplication, label mapping or train/test split).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing CSV: {path}")
    df = pd.read_csv(path)
    missing = [c for c in (text_col, label_col) if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}; available: {list(df.columns)}")
    if text_col == label_col:
        raise ValueError("text_col and label_col must be different")
    df = df.dropna(subset=[text_col, label_col]).copy()
    df[text_col] = df[text_col].astype(str).str.strip()
    df[LABEL_COLUMN] = df[label_col].map(normalize_label)
    df = df[(df[text_col] != "") & (df[LABEL_COLUMN] != "")].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"{path}: no valid labeled rows remain")
    return df


def _parse_label_json(path: str | Path) -> dict[str, int]:
    raw = load_json(path)
    if isinstance(raw, dict):
        if "label_to_id" in raw:
            raw = raw["label_to_id"]
        elif "id_to_label" in raw:
            raw = raw["id_to_label"]

    if isinstance(raw, list) and raw and all(isinstance(v, str) for v in raw):
        mapping = {label: i for i, label in enumerate(raw)}
    elif isinstance(raw, dict) and raw:
        if all(isinstance(v, int) and not isinstance(v, bool) for v in raw.values()):
            mapping = {str(name): int(idx) for name, idx in raw.items()}
        elif all(str(k).isdigit() and isinstance(v, str) for k, v in raw.items()):
            mapping = {name: int(idx) for idx, name in raw.items()}
        else:
            raise ValueError(
                f"Unsupported labels mapping in {path}. Expected category->id, id->category, "
                "{label_to_id: ...}, {id_to_label: ...} or a list of names."
            )
    else:
        raise ValueError(f"Empty or unsupported label mapping in {path}")
    return validate_label_mapping(mapping)


def validate_label_mapping(label_to_id: dict[str, int]) -> dict[str, int]:
    if not label_to_id:
        raise ValueError("No class labels defined")
    if any(not isinstance(v, int) or isinstance(v, bool) for v in label_to_id.values()):
        raise ValueError("Each class ID must be an integer")
    values = list(label_to_id.values())
    if len(set(values)) != len(values):
        raise ValueError(f"Duplicate class IDs in mapping: {label_to_id}")
    if sorted(values) != list(range(len(values))):
        raise ValueError(f"Class IDs must be contiguous 0..N-1: {label_to_id}")
    return label_to_id


def resolve_label(value: Any, label_to_id: dict[str, int]) -> int:
    """Resolve a class name OR an existing integer ID under the shared mapping."""
    label = normalize_label(value)
    if label in label_to_id:
        return label_to_id[label]
    if re.fullmatch(r"\d+", label):
        idx = int(label)
        if idx in label_to_id.values():
            return idx
    raise ValueError(f"Unknown class label {value!r}; shared mapping: {label_to_id}")


def label_mapping_from_train(
    train_df: pd.DataFrame,
    labels_json: str | Path | None = "labels.json",
) -> dict[str, int]:
    """Prefer the shared mapping; if absent, build a reproducible fallback.

    For scientific comparisons across 3 methods, commit a shared labels.json.
    """
    if LABEL_COLUMN not in train_df.columns:
        raise ValueError(f"Training frame must contain {LABEL_COLUMN!r} from read_labeled_csv")
    if labels_json is not None and Path(labels_json).is_file():
        mapping = _parse_label_json(labels_json)
    else:
        labels = set(train_df[LABEL_COLUMN].astype(str))
        # If IDs were already used in the CSV, preserve them exactly rather
        # than remapping classes in a different alphabetical order.
        if all(re.fullmatch(r"\d+", v) for v in labels):
            ids = sorted({int(v) for v in labels})
            if ids != list(range(len(ids))):
                raise ValueError("Numeric CSV class IDs must be contiguous from 0; supply labels.json")
            mapping = {str(i): i for i in ids}
        else:
            mapping = {name: i for i, name in enumerate(sorted(labels))}
        validate_label_mapping(mapping)

    for value in train_df[LABEL_COLUMN].unique():
        resolve_label(value, mapping)
    return mapping


def label_names_from_mapping(label_to_id: dict[str, int]) -> list[str]:
    validate_label_mapping(label_to_id)
    return [name for name, _ in sorted(label_to_id.items(), key=lambda p: p[1])]
