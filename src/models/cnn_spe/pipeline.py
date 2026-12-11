"""CNN-SPE: independent prepare/train/evaluate/predict implementation.

The THREE-METHOD group shares config, data I/O and metrics only. CNN-SPE owns
its Word2Vec model, tokenizer, training loop and checkpoint loading here.

Paper: Oh and Kim (AACL-IJCNLP 2020), ACL Anthology 2020.aacl-main.8.
Educational adaptation, NOT the authors' official implementation.
"""
from __future__ import annotations

import csv
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from src.common.config import project_path
from src.common.data_utils import (
    label_mapping_from_train, label_names_from_mapping,
    load_json, read_labeled_csv, save_json,
)
from src.common.metrics import classification_metrics, plot_confusion_matrix
from .model import CNNSPE
from .text_utils import NewsDataset, encode_text, PAD_TOKEN, UNK_TOKEN, PAD_ID, UNK_ID


def _device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available; use training.device: cpu")
    return device


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare(config: dict) -> None:
    """Run once to train Word2Vec; E1/E2 ablations share its artifacts."""
    from .train_word2vec import prepare as train_word2vec
    train_word2vec(config)


def _score_model(model: nn.Module, loader: DataLoader, device: torch.device, names: list[str]) -> dict:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    with torch.inference_mode():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            logits = model(inputs)
            total_loss += float(criterion(logits, labels).item())
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())
    result = classification_metrics(y_true, y_pred, names)
    result["loss"] = total_loss / len(y_true)
    return result


def _build_model(weights: torch.Tensor, num_classes: int, params: dict) -> CNNSPE:
    return CNNSPE(
        embedding_weights=weights,
        num_classes=num_classes,
        max_length=int(params["max_length"]),
        kernel_size=int(params["kernel_size"]),
        num_filters=int(params["num_filters"]),
        dropout=float(params["dropout"]),
        norm_eps=float(params["norm_eps"]),
        use_spe=bool(params["use_spe"]),
        trainable_embeddings=not bool(params["freeze_embeddings"]),
    )


def train(config: dict) -> None:
    """Train the classifier; select best checkpoint by VALIDATION Macro-F1."""
    data, embed, mcfg, cfg = config["data"], config["embedding"], config["model"], config["training"]
    seed = int(cfg.get("seed", 42))
    _seed_everything(seed)
    device = _device(str(cfg.get("device", "auto")))
    batch_size = int(cfg["batch_size"])
    epochs = int(cfg["epochs"])
    patience = int(cfg["patience"])
    if min(batch_size, epochs, patience) <= 0:
        raise ValueError("training.batch_size / epochs / patience must be positive")

    embedding_dir = project_path(embed["output_dir"])
    if not (embedding_dir / "embedding_matrix.pt").is_file():
        raise FileNotFoundError("No Word2Vec embedding found: run --mode prepare first")
    vocab = {str(k): int(v) for k, v in load_json(embedding_dir / "vocab.json").items()}
    meta = load_json(embedding_dir / "embedding_meta.json")
    weights = torch.load(embedding_dir / "embedding_matrix.pt", map_location="cpu", weights_only=True)
    if tuple(weights.shape) != (len(vocab), int(meta["embedding_dim"])):
        raise ValueError("Embedding matrix and vocabulary disagree")
    if meta["tokenizer"] != embed["tokenizer"] or bool(meta["lowercase"]) != bool(embed["lowercase"]):
        raise ValueError("YAML tokenizer/lowercase changed since Word2Vec training; rerun prepare")

    text_col, label_col = data["text_column"], data["label_column"]
    train_df = read_labeled_csv(project_path(data["train_csv"]), text_col, label_col)
    val_df = read_labeled_csv(project_path(data["validation_csv"]), text_col, label_col)
    labels_path = project_path(data["labels_file"]) if data.get("labels_file") else None
    mapping = label_mapping_from_train(train_df, labels_path)
    names = label_names_from_mapping(mapping)
    max_len = int(mcfg["max_length"])
    token_opts = {"tokenizer": meta["tokenizer"], "lowercase": bool(meta["lowercase"])}
    train_ds = NewsDataset(train_df, vocab, mapping, text_col, max_len, **token_opts)
    val_ds = NewsDataset(val_df, vocab, mapping, text_col, max_len, **token_opts)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    train_eval_loader = DataLoader(train_ds, batch_size=batch_size)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = _build_model(weights, len(mapping), mcfg).to(device)
    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad),
        lr=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"]),
    )
    loss_fn = nn.CrossEntropyLoss()  # takes LOGITS; no softmax in the train loop
    checkpoint_dir = project_path(config["output"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Save the exact training configuration, labels, and tokenizer vocabulary.
    (checkpoint_dir / "config_used.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    runtime_config = {
        "paper": "Oh and Kim (2020), AACL-IJCNLP", "adaptation": "Vietnamese + train-only Word2Vec",
        "num_classes": len(mapping), "embedding_dim": int(weights.shape[1]),
        "text_column": text_col, "label_column": label_col,
        "tokenizer": meta["tokenizer"], "lowercase": bool(meta["lowercase"]),
        "model": dict(mcfg), "seed": seed, "embedding_meta": meta,
    }
    save_json(checkpoint_dir / "config.json", runtime_config)
    save_json(checkpoint_dir / "labels.json", mapping)
    shutil.copyfile(embedding_dir / "vocab.json", checkpoint_dir / "vocab.json")

    history = []
    best_f1, best_epoch, stagnant = -1.0, -1, 0
    print(f"CNN-SPE | device={device} | classes={len(names)} | train={len(train_ds)} | val={len(val_ds)}")
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(labels)
        train_result = _score_model(model, train_eval_loader, device, names)
        val_result = _score_model(model, val_loader, device, names)
        record = {
            "epoch": epoch,
            "train_loss": loss_sum / len(train_ds),
            "train_accuracy": train_result["accuracy"],
            "train_macro_f1": train_result["macro_f1"],
            "validation_loss": val_result["loss"],
            "validation_accuracy": val_result["accuracy"],
            "validation_macro_f1": val_result["macro_f1"],
        }
        history.append(record)
        print(f"epoch {epoch:02d} | train_loss={record['train_loss']:.4f} "
              f"| val_loss={record['validation_loss']:.4f} "
              f"| val_macro_f1={record['validation_macro_f1']:.4f}", flush=True)
        if val_result["macro_f1"] > best_f1 + 1e-10:
            best_f1, best_epoch, stagnant = val_result["macro_f1"], epoch, 0
            torch.save({"model_state_dict": model.state_dict(), "best_epoch": epoch},
                       checkpoint_dir / "best_model.pt")
        else:
            stagnant += 1
            if stagnant >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    with (checkpoint_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    # Select on validation ONLY; do not even read test.csv during training.
    chk = torch.load(checkpoint_dir / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(chk["model_state_dict"])
    model.to(device)
    summary = {
        "best_epoch": best_epoch, "selection_metric": "validation_macro_f1",
        "training": _score_model(model, train_eval_loader, device, names),
        "validation": _score_model(model, val_loader, device, names),
        "test_set_evaluated": False,
    }
    save_json(checkpoint_dir / "train_metrics.json", summary)
    print(f"Best epoch: {best_epoch}; validation Macro-F1: {best_f1:.4f}")
    print("Checkpoint and training history saved:", checkpoint_dir)


def _load_trained(config: dict):
    """Load model using SAVED hyperparameters; YAML edits cannot change its shape."""
    root = project_path(config["output"]["checkpoint_dir"])
    runtime = load_json(root / "config.json")
    vocab = {str(k): int(v) for k, v in load_json(root / "vocab.json").items()}
    mapping = {str(k): int(v) for k, v in load_json(root / "labels.json").items()}
    if vocab.get(PAD_TOKEN) != PAD_ID or vocab.get(UNK_TOKEN) != UNK_ID:
        raise ValueError("Invalid saved PAD/UNK token IDs")
    if sorted(vocab.values()) != list(range(len(vocab))):
        raise ValueError("Invalid saved vocabulary indices")
    weights = torch.zeros((len(vocab), int(runtime["embedding_dim"])), dtype=torch.float32)
    model = _build_model(weights, int(runtime["num_classes"]), runtime["model"])
    payload = torch.load(root / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model_state_dict"])
    device = _device(str(config["training"].get("device", "auto")))
    model = model.to(device).eval()
    return model, runtime, vocab, mapping, device


def evaluate(config: dict) -> None:
    """One final evaluation on held-out TEST CSV, with shared group metrics."""
    model, runtime, vocab, mapping, device = _load_trained(config)
    data = config["data"]
    frame = read_labeled_csv(project_path(data["test_csv"]),
                             runtime["text_column"], runtime["label_column"])
    opts = {"tokenizer": runtime["tokenizer"], "lowercase": runtime["lowercase"]}
    dataset = NewsDataset(frame, vocab, mapping, runtime["text_column"],
                          int(runtime["model"]["max_length"]), **opts)
    loader = DataLoader(dataset, batch_size=int(config["training"]["batch_size"]))
    names = label_names_from_mapping(mapping)
    result = _score_model(model, loader, device, names)
    result["evaluated_file"] = str(project_path(data["test_csv"]))
    results_dir = project_path(config["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    save_json(results_dir / "metrics.json", result)
    plot_confusion_matrix(result["confusion_matrix"], names,
                          results_dir / "confusion_matrix.png", title="CNN-SPE test confusion matrix")
    print(f"TEST: accuracy={result['accuracy']:.4f}, macro-F1={result['macro_f1']:.4f}")
    print("Saved metrics and confusion matrix:", results_dir)


def _infer_one(text: str, model: CNNSPE, runtime: dict, vocab: dict, mapping: dict,
               device: torch.device, top_k: int) -> list[dict]:
    encoded = encode_text(text, vocab, int(runtime["model"]["max_length"]),
                          runtime["tokenizer"], runtime["lowercase"])
    x = torch.tensor([encoded], dtype=torch.long, device=device)
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0]
    values, ids = torch.topk(probs, k=min(max(1, int(top_k)), len(mapping)))
    names = label_names_from_mapping(mapping)
    return [{"label": names[int(idx)], "label_id": int(idx), "softmax_score": float(prob)}
            for prob, idx in zip(values.tolist(), ids.tolist())]


def predict(config: dict) -> None:
    """Predict a single title interactively, or a new unlabeled CSV via YAML."""
    model, runtime, vocab, mapping, device = _load_trained(config)
    pred_cfg = config.get("predict", {})
    top_k = int(pred_cfg.get("top_k", 3))
    input_csv = pred_cfg.get("input_csv")
    if input_csv:
        frame = pd.read_csv(project_path(input_csv))
        col = runtime["text_column"]
        if col not in frame.columns:
            raise ValueError(f"CSV has no {col!r} column; available: {list(frame.columns)}")
        rows = []
        for idx, value in enumerate(frame[col]):
            try:
                if pd.isna(value) or not str(value).strip():
                    raise ValueError("empty text")
                best = _infer_one(str(value), model, runtime, vocab, mapping, device, top_k)[0]
                rows.append({"row_index": idx, "text": str(value),
                             "predicted_label": best["label"], "predicted_label_id": best["label_id"],
                             "softmax_score": best["softmax_score"], "error": ""})
            except ValueError as ex:
                rows.append({"row_index": idx, "text": "" if pd.isna(value) else str(value),
                             "predicted_label": "", "predicted_label_id": "",
                             "softmax_score": "", "error": str(ex)})
        result_path = project_path(pred_cfg.get("output_csv", "results/cnn_spe/predictions.csv"))
        result_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=["row_index", "text", "predicted_label", "predicted_label_id",
                                    "softmax_score", "error"]).to_csv(result_path, index=False)
        print(f"Saved {len(rows)} predictions: {result_path}")
    else:
        content = pred_cfg.get("input_text")
        if content is None:
            content = input("Nhap tieu de tin tuc: ").strip()
        if not str(content).strip():
            raise ValueError("No input text provided")
        print("Text:", content)
        for row in _infer_one(str(content), model, runtime, vocab, mapping, device, top_k):
            print(f"  {row['label']} (id={row['label_id']}): {row['softmax_score']:.2%}")
    print("Note: softmax scores are not calibrated probabilities of correctness.")
