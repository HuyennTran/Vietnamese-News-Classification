import argparse
import random
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from src.models.phobert.data import create_dataloader, create_segmenter, segment_one_text
from torch.optim import AdamW
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from src.common.config import load_config, project_path
from src.common.data_utils import (
    label_mapping_from_train,
    label_names_from_mapping,
    read_labeled_csv,
    save_json,
)
from src.common.metrics import classification_metrics, plot_confusion_matrix
from src.models.phobert.model import PhoBERTClassifier


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def evaluate_loader(model, data_loader, criterion, device, label_names):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets = []
    all_preds = []
    with torch.no_grad():
        for input_ids, attention_mask, labels in data_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            preds = torch.argmax(logits, dim=1)
            batch_len = labels.size(0)
            total_loss += loss.item() * batch_len
            total_samples += batch_len
            all_targets.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())

    avg_loss = total_loss / total_samples
    metrics = classification_metrics(all_targets, all_preds, label_names)
    return avg_loss, metrics


def train(config):
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    out_cfg = config["output"]
    seed = train_cfg.get("seed", 42)
    set_seed(seed)
    tokenizer_type = model_cfg.get("tokenizer", "vncorenlp")
    vncorenlp_dir = project_path(model_cfg.get("vncorenlp_dir", "tools/vncorenlp"))
    lr = float(train_cfg.get("learning_rate", 1e-5))

    text_col = data_cfg.get("text_column", "title")
    label_col = data_cfg.get("label_column", "label")

    train_df = read_labeled_csv(project_path(data_cfg["train_csv"]), text_col, label_col)
    val_df = read_labeled_csv(project_path(data_cfg["validation_csv"]), text_col, label_col)
    test_df = read_labeled_csv(project_path(data_cfg["test_csv"]), text_col, label_col)

    labels_file = data_cfg.get("labels_file")
    labels_path = project_path(labels_file) if labels_file else None
    label_to_id = label_mapping_from_train(train_df, labels_path)
    label_names = label_names_from_mapping(label_to_id)

    pretrained_name = model_cfg.get("pretrained_name", "vinai/phobert-base")
    max_length = int(model_cfg.get("max_length", 64))
    batch_size = int(train_cfg.get("batch_size", 32))
    epochs = int(train_cfg.get("epochs", 10))
    patience = int(train_cfg.get("patience", 3))

    print("Uploading RDRSegmenter / tokenizer:", tokenizer_type)
    rdr_segmenter = create_segmenter(tokenizer_type, vncorenlp_dir)
    tokenizer = AutoTokenizer.from_pretrained(pretrained_name)

    train_loader = create_dataloader(
        train_df, text_col, tokenizer, label_to_id, max_length, batch_size, True,
        tokenizer_type, rdr_segmenter,
    )
    val_loader = create_dataloader(
        val_df, text_col, tokenizer, label_to_id, max_length, batch_size, False,
        tokenizer_type, rdr_segmenter,
    )
    test_loader = create_dataloader(
        test_df, text_col, tokenizer, label_to_id, max_length, batch_size, False,
        tokenizer_type, rdr_segmenter,
    )

    device_name = train_cfg.get("device", "auto")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    model = PhoBERTClassifier(
        pretrained_name=pretrained_name,
        num_classes=len(label_names),
        dropout=float(model_cfg.get("dropout", 0.1)),
    )
    model = model.to(device)

    if model_cfg.get("freeze_encoder", False):
        for param in model.encoder.parameters():
            param.requires_grad = False
        print("Encoder frozen: training classifier head only")

    trainable_params = []
    for param in model.parameters():
        if param.requires_grad:
            trainable_params.append(param)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(
        trainable_params,
        lr=lr,
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )

    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * float(train_cfg.get("warmup_ratio", 0.1)))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    checkpoint_dir = project_path(out_cfg.get("checkpoint_dir", "artifacts/phobert/main"))
    results_dir = project_path(out_cfg.get("results_dir", "results/phobert"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    run_tag = f"{tokenizer_type}_lr{lr:g}"
    best_weights_path = checkpoint_dir / f"best_phobert_{run_tag}.pt"
    metrics_path = results_dir / f"metrics_phobert_{run_tag}.json"
    cm_plot_path = results_dir / f"confusion_matrix_{run_tag}.png"

    best_val_f1 = -1.0
    best_epoch = 0
    no_improve_epochs = 0

    print(f"\n=== Training PhoBERT [{run_tag}, seed={seed}] on {device} ===")
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_samples = 0

        for input_ids, attention_mask, labels in train_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()

            batch_len = labels.size(0)
            total_loss += loss.item() * batch_len
            total_samples += batch_len

        train_loss = total_loss / total_samples
        val_loss, val_metrics = evaluate_loader(model, val_loader, criterion, device, label_names)
        val_acc = val_metrics["accuracy"]
        val_f1 = val_metrics["macro_f1"]

        print(
            f"Epoch {epoch + 1}/{epochs} - train_loss: {train_loss:.4f} "
            f"- val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f} - val_f1: {val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch + 1
            no_improve_epochs = 0
            torch.save(model.state_dict(), best_weights_path)
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= patience:
                print(f"Early stopping at epoch {epoch + 1}.")
                break

    best_state = torch.load(best_weights_path, map_location=device, weights_only=True)
    model.load_state_dict(best_state)
    test_loss, test_metrics = evaluate_loader(model, test_loader, criterion, device, label_names)

    print(f"\n[{run_tag}] Best Epoch: {best_epoch} | Best Val Macro-F1: {best_val_f1:.4f}")
    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_metrics['accuracy']:.4f}")
    print(f"Test Macro-F1 : {test_metrics['macro_f1']:.4f}")
    print(f"Test Weighted : {test_metrics['weighted_f1']:.4f}")
    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        label_names,
        cm_plot_path,
        title=f"PhoBERT ({tokenizer_type}, lr={lr:g})",
    )
    payload = {
        "model": pretrained_name,
        "tokenizer": tokenizer_type,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(float(best_val_f1), 4),
        "test_loss": round(float(test_loss), 4),
        "test_metrics": test_metrics,
        "config": {
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": lr,
            "weight_decay": float(train_cfg.get("weight_decay", 0.01)),
            "warmup_ratio": float(train_cfg.get("warmup_ratio", 0.1)),
            "freeze_encoder": bool(model_cfg.get("freeze_encoder", False)),
            "max_length": max_length,
            "dropout": float(model_cfg.get("dropout", 0.1)),
        },
    }
    save_json(metrics_path, payload)
    print("\nSave metrics at:", metrics_path)
    print("Save image confusion matrix at:", cm_plot_path)

def resolve_run(config):
    model_cfg = config["model"]
    out_cfg = config["output"]
    tokenizer_type = model_cfg.get("tokenizer", "vncorenlp")
    lr = float(config["training"].get("learning_rate", 1e-5))
    run_tag = f"{tokenizer_type}_lr{lr:g}"
    checkpoint_dir = project_path(out_cfg.get("checkpoint_dir", "artifacts/phobert/main"))
    return tokenizer_type, lr, run_tag, checkpoint_dir / f"best_phobert_{run_tag}.pt"

def predict(config):
    data_cfg = config["data"]
    model_cfg = config["model"]
    pred_cfg = config.get("predict", {})
    text_col = data_cfg.get("text_column", "title")
    label_col = data_cfg.get("label_column", "label")
    tokenizer_type, _, _, weights_path = resolve_run(config)

    train_df = read_labeled_csv(project_path(data_cfg["train_csv"]), text_col, label_col)
    labels_file = data_cfg.get("labels_file")
    label_to_id = label_mapping_from_train(train_df, project_path(labels_file) if labels_file else None)
    label_names = label_names_from_mapping(label_to_id)

    if pred_cfg.get("input_csv"):
        raw_df = pd.read_csv(project_path(pred_cfg["input_csv"]))
        if text_col not in raw_df.columns:
            raise ValueError(f"Input CSV missing column {text_col!r}; available: {list(raw_df.columns)}")
        texts = raw_df[text_col].astype(str).tolist()
    elif pred_cfg.get("input_text"):
        texts = [pred_cfg["input_text"]]
    else:
        texts = [input("Typing title: ")]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pretrained_name = model_cfg.get("pretrained_name", "vinai/phobert-base")
    tokenizer = AutoTokenizer.from_pretrained(pretrained_name)
    segmenter = create_segmenter(tokenizer_type, project_path(model_cfg.get("vncorenlp_dir", "tools/vncorenlp")))
    segmented = [segment_one_text(t, tokenizer_type, segmenter) for t in texts]
    encoded = tokenizer(
        segmented,
        padding=True,
        truncation=True,
        max_length=int(model_cfg.get("max_length", 64)),
        return_tensors="pt",
    )

    model = PhoBERTClassifier(pretrained_name, len(label_names), float(model_cfg.get("dropout", 0.1)))
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device).eval()
    with torch.no_grad():
        logits = model(encoded["input_ids"].to(device), encoded["attention_mask"].to(device))
        probs = torch.softmax(logits, dim=1).cpu()

    top_k = min(int(pred_cfg.get("top_k", 3)), len(label_names))
    values, indices = probs.topk(top_k, dim=1)
    rows = []
    for text, vals, idxs in zip(texts, values.tolist(), indices.tolist()):
        row = {"text": text}
        for rank, (v, i) in enumerate(zip(vals, idxs), start=1):
            row[f"top{rank}_label"] = label_names[i]
            row[f"top{rank}_prob"] = round(v, 4)
        rows.append(row)

    out_path = project_path(pred_cfg.get("output_csv", "results/phobert/predictions.csv"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rows).to_string(index=False))