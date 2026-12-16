"""CLI stages for train-only SGNS and headline classification with TextCNN."""
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.common.config import project_path
from src.common.data_utils import (
    LABEL_COLUMN, label_mapping_from_train, label_names_from_mapping, load_json,
    read_labeled_csv, resolve_label, save_json,
)
from src.common.metrics import classification_metrics, plot_confusion_matrix
from src.common.tokenization import tokenize
from .model import TextCNN
from .sgns import ALGORITHM, IMPLEMENTATION, PAD_ID, PAD_TOKEN, UNK_ID, UNK_TOKEN, train_sgns


def _device(config: dict) -> torch.device:
    training = config["training"]
    requested = training.get("device", "auto")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Set training.device to cpu or auto.")
    if device.type == "cpu" and "cpu_threads" in training:
        torch.set_num_threads(training["cpu_threads"])
    return device


def _read_split(config: dict, split: str, columns: dict | None = None) -> pd.DataFrame:
    data = config["data"]
    columns = data if columns is None else columns
    return read_labeled_csv(
        project_path(data[f"{split}_csv"]), columns["text_column"], columns["label_column"],
    )


def _embeddings(config: dict, device: torch.device) -> tuple[torch.Tensor, dict, dict]:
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
    artifact = project_path(embedding["output_dir"])
    if not (artifact / "embedding_meta.json").is_file():
        frame = _read_split(config, "train")
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError("Training CSV changed while loading it. Run prepare again.")
        corpus = [tokenize(text, **token_options) for text in frame[data["text_column"]]]
        matrix, vocab, counts = train_sgns(corpus, settings, signature["seed"], device)
        meta = {
            **signature, **counts, "source": str(path), "train_only": True,
            "device": str(device), "embedding_dim": settings["vector_size"],
        }
        artifact.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=artifact) as tmp:
            staging = Path(tmp)
            torch.save(matrix, staging / "embedding_matrix.pt")
            save_json(staging / "vocab.json", vocab)
            save_json(staging / "embedding_meta.json", meta)
            for name in ("embedding_matrix.pt", "vocab.json", "embedding_meta.json"):
                (staging / name).replace(artifact / name)
    else:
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


def prepare(config: dict) -> None:
    matrix, _, meta = _embeddings(config, _device(config))
    print(f"SGNS ready | rows={len(matrix)} | dimensions={matrix.size(1)} | pairs={meta['num_positive_pairs']}")

def _encode(text: str, vocab: dict, max_length: int, token_options: dict) -> list[int]:
    if max_length < 1:
        raise ValueError("model.max_length must be positive")
    tokens = tokenize(text, **token_options)
    ids = [vocab.get(word, UNK_ID) if word != PAD_TOKEN else UNK_ID for word in tokens[:max_length]]
    return ids + [PAD_ID] * (max_length - len(ids))

def _dataset(frame: pd.DataFrame, runtime: dict) -> TensorDataset:
    ids = [
        _encode(text, runtime["vocab"], runtime["model"]["max_length"], runtime["tokenization"])
        for text in frame[runtime["text_column"]]
    ]
    labels = [resolve_label(label, runtime["labels"]) for label in frame[LABEL_COLUMN]]
    return TensorDataset(torch.tensor(ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long))


def _build_model(matrix: torch.Tensor, runtime: dict) -> TextCNN:
    params = runtime["model"]
    return TextCNN(
        matrix, len(runtime["labels"]), params["kernel_sizes"], params["num_filters"],
        params["dropout"], params["freeze_embeddings"], padding_idx=PAD_ID,
    )

def _variant(config: dict) -> str:
    return "static" if config["model"]["freeze_embeddings"] else "non_static"


def _output_dir(config: dict, key: str) -> Path:
    return project_path(config["output"][key]) / _variant(config)


def _score(model: TextCNN, loader: DataLoader, device: torch.device, names: list[str]) -> dict:
    model.eval()
    truth, predictions = [], []
    with torch.inference_mode():
        for inputs, labels in loader:
            truth.extend(labels.tolist())
            predictions.extend(model(inputs.to(device)).argmax(dim=1).cpu().tolist())
    return classification_metrics(truth, predictions, names)


def _save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staging = Path(tmp) / path.name
        torch.save(payload, staging)
        staging.replace(path)


def train(config: dict) -> None:
    """Fit the classifier and select its checkpoint using validation Macro-F1."""
    settings = config["training"]
    batch_size, epochs, patience = (settings[key] for key in ("batch_size", "epochs", "patience"))
    if min(batch_size, epochs, patience) < 1:
        raise ValueError("training.batch_size, epochs, and patience must be positive")
    device = _device(config)
    matrix, vocab, meta = _embeddings(config, device)
    train_frame = _read_split(config, "train")
    val_frame = _read_split(config, "validation")
    data = config["data"]
    labels_file = project_path(data["labels_file"]) if data.get("labels_file") else None
    labels = label_mapping_from_train(train_frame, labels_file)
    runtime = {
        "text_column": data["text_column"], "label_column": data["label_column"],
        "labels": labels, "vocab": vocab, "tokenization": meta["tokenization"],
        "model": config["model"], "embedding_meta": meta, "training": settings,
    }
    names = label_names_from_mapping(labels)
    seed = settings["seed"]
    torch.manual_seed(seed)
    train_loader = DataLoader(
        _dataset(train_frame, runtime), batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(_dataset(val_frame, runtime), batch_size=batch_size)
    model = _build_model(matrix, runtime).to(device)
    optimizer = torch.optim.Adam(
        (param for param in model.parameters() if param.requires_grad),
        lr=settings["learning_rate"], weight_decay=settings.get("weight_decay", 0.0),
    )
    criterion = nn.CrossEntropyLoss()
    best_f1, best_epoch = -1.0, 0
    checkpoint = _output_dir(config, "checkpoint_dir") / "best_model.pt"
    history = []
    print(f"TextCNN {_variant(config)} | device={device}", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for inputs, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs.to(device)), targets.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(targets)
        val_result = _score(model, val_loader, device, names)
        f1 = val_result["macro_f1"]
        train_loss = loss_sum / len(train_loader.dataset)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_macro_f1": f1})
        print(f"Epoch {epoch:02d} | train loss={train_loss:.4f} | validation Macro-F1={f1:.4f}", flush=True)
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            _save_checkpoint(checkpoint, {
                "runtime": runtime, "model_state_dict": model.state_dict(),
                "best_epoch": epoch, "selection_metric": "validation_macro_f1",
                "validation": val_result,
            })
        if epoch - best_epoch >= patience:
            print(f"Early stopping at epoch {epoch}")
            break
    save_json(checkpoint.parent / "history.json", history)
    print(f"Best epoch {best_epoch} | validation Macro-F1={best_f1:.4f} | {checkpoint}")


def _load_trained(config: dict, device: torch.device) -> tuple[TextCNN, dict]:
    path = _output_dir(config, "checkpoint_dir") / "best_model.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run --mode train for this variant first.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    runtime, state = checkpoint["runtime"], checkpoint["model_state_dict"]
    model = _build_model(state["embedding.weight"], runtime)
    model.load_state_dict(state)
    return model.to(device).eval(), runtime


def evaluate(config: dict) -> None:
    device = _device(config)
    model, runtime = _load_trained(config, device)
    frame = _read_split(config, "test", runtime)
    loader = DataLoader(_dataset(frame, runtime), batch_size=config["training"]["batch_size"])
    names = label_names_from_mapping(runtime["labels"])
    result = _score(model, loader, device, names)
    result["evaluated_file"] = str(project_path(config["data"]["test_csv"]))
    result["variant"] = _variant(config)
    output = _output_dir(config, "results_dir")
    save_json(output / "metrics.json", result)
    plot_confusion_matrix(result["confusion_matrix"], names, output / "confusion_matrix.png",
                          title=f"TextCNN {_variant(config)} test confusion matrix")
    print(f"TEST | accuracy={result['accuracy']:.4f} | Macro-F1={result['macro_f1']:.4f} | {output}")


def predict(config: dict) -> None:
    device = _device(config)
    model, runtime = _load_trained(config, device)
    settings = config.get("predict", {})
    names = label_names_from_mapping(runtime["labels"])
    top_k = min(max(1, settings.get("top_k", 3)), len(names))

    def infer(text: str, k: int) -> list[tuple[str, int, float]]:
        encoded = _encode(text, runtime["vocab"], runtime["model"]["max_length"], runtime["tokenization"])
        with torch.inference_mode():
            logits = model(torch.tensor([encoded], device=device))
            values, ids = logits.softmax(dim=1)[0].topk(k)
        return [(names[idx], idx, value) for idx, value in zip(ids.tolist(), values.tolist())]

    if settings.get("input_csv"):
        frame = pd.read_csv(project_path(settings["input_csv"]))
        column = runtime["text_column"]
        if column not in frame:
            raise ValueError(f"Prediction CSV is missing {column!r}")
        rows = []
        for value in frame[column]:
            if pd.isna(value) or not str(value).strip():
                rows.append(("", None, None, "empty text"))
            else:
                rows.append((*infer(str(value), 1)[0], ""))
        columns = ["predicted_label", "predicted_label_id", "softmax_score", "error"]
        frame[columns] = pd.DataFrame(rows, columns=columns, index=frame.index)
        frame["predicted_label_id"] = frame["predicted_label_id"].astype("Int64")
        path = _output_dir(config, "results_dir") / "predictions.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        print(f"Saved {len(frame)} predictions in {path}")
    else:
        text = settings.get("input_text")
        if text is None:
            text = input("Nhap tieu de tin tuc: ")
        if not str(text).strip():
            raise ValueError("No input text provided")
        for label, idx, score in infer(str(text), top_k):
            print(f"{label} (id={idx}) | softmax score={score:.2%}")
