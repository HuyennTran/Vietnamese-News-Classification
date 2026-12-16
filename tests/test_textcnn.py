"""Correctness checks for SGNS and a real-headline TextCNN smoke test."""
from importlib import import_module

import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from run import METHODS
from src.common.config import load_config, project_path
from src.common.data_utils import load_json
from src.models.textcnn import pipeline
from src.models.textcnn.model import TextCNN
from src.models.textcnn.sgns import PAD_ID, SGNS, UNK_ID, positive_pairs, sample_negatives, train_sgns


def test_sgns_pairs_sampling_and_loss():
    assert list(positive_pairs([[2, 3, 4], [5, 6]], window=1)) == [
        (2, 3), (3, 2), (3, 4), (4, 3), (5, 6), (6, 5),
    ]
    contexts = torch.tensor([2, 3, 4])
    cumulative = torch.tensor([0., 0., 1., 4., 6.], dtype=torch.float64)
    generator = torch.Generator().manual_seed(42)
    negatives = sample_negatives(cumulative, contexts, 4000, generator)
    assert not (negatives < 2).any()
    assert not (negatives == contexts[:, None]).any()
    assert (negatives[0] == 3).double().mean().item() == pytest.approx(0.6, abs=0.03)

    model = SGNS(5, 1)
    with torch.no_grad():
        model.input_embeddings.weight[2] = 0.5
        model.output_embeddings.weight[3] = 2.0
        model.output_embeddings.weight[4] = -4.0
    loss = model(torch.tensor([2]), torch.tensor([3]), torch.tensor([[4, 4]]))
    expected = -F.logsigmoid(torch.tensor(1.0)) - 2 * F.logsigmoid(torch.tensor(2.0))
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert model.input_embeddings.weight.grad[2].abs().sum() > 0
    assert model.output_embeddings.weight.grad[3:].abs().sum() > 0


def test_sgns_training_is_seeded():
    corpus = [["việt_nam", "bóng_đá"], ["học_sinh", "việt_nam"]]
    settings = {
        "min_count": 2, "window": 1, "vector_size": 4, "negative": 2,
        "negative_power": 0.75, "epochs": 2, "batch_size": 4, "learning_rate": 0.01,
    }
    first, vocab, meta = train_sgns(corpus, settings, 42, torch.device("cpu"))
    second, second_vocab, second_meta = train_sgns(corpus, settings, 42, torch.device("cpu"))
    assert vocab == second_vocab == {"<PAD>": 0, "<UNK>": 1, "việt_nam": 2}
    assert meta == second_meta
    assert torch.equal(first, second)
    assert first.shape == (len(vocab), 4)
    assert not first[PAD_ID].count_nonzero()
    assert first[UNK_ID].count_nonzero()


@pytest.mark.parametrize("freeze", [True, False])
def test_textcnn_padding_and_embedding_gradients(freeze):
    # A padded suffix would produce a higher activation than the full window.
    weights = torch.tensor([[999.0], [1.0], [2.0]])
    model = TextCNN(weights, 4, [2], 1, 0.0, freeze)
    with torch.no_grad():
        model.convolutions[0].weight[:] = torch.tensor([2.0, -3.0])
        model.convolutions[0].bias.zero_()
        model.classifier.weight.fill_(1.0)
        model.classifier.bias.zero_()
    inputs = torch.tensor([[UNK_ID, UNK_ID, PAD_ID], [2, PAD_ID, PAD_ID], [PAD_ID, PAD_ID, PAD_ID]])
    logits = model(inputs)
    assert logits.shape == (3, 4)
    torch.testing.assert_close(logits[0], model(inputs[:1, :2])[0])
    torch.testing.assert_close(logits[1], model(inputs[1:2, :1])[0])
    torch.testing.assert_close(logits[1], torch.full((4,), 4.0))
    assert not logits[[0, 2]].count_nonzero()
    logits.sum().backward()
    grad = model.embedding.weight.grad
    if freeze:
        assert grad is None
    else:
        assert grad[2].count_nonzero()
        assert not grad[PAD_ID].count_nonzero()


def test_registered_methods_import():
    for package in METHODS.values():
        module = import_module(package)
        for mode in ("prepare", "train", "evaluate", "predict"):
            assert callable(getattr(module, mode))


def test_real_headlines_smoke(tmp_path, capsys):
    config = load_config("configs/textcnn_sgns.yaml")
    test_csv = tmp_path / "test.csv"
    for split in ("train", "validation", "test"):
        key = f"{split}_csv"
        frame = pd.read_csv(project_path(config["data"][key]))
        config["data"][key] = str(tmp_path / f"{split}.csv")
        frame.groupby("label", sort=False).head(12).to_csv(config["data"][key], index=False)

    config["embedding"].update(output_dir=str(tmp_path / "sgns"), epochs=1, vector_size=12)
    config["model"].update(num_filters=4, max_length=16)
    config["training"].update(epochs=1, batch_size=16, device="cpu", cpu_threads=1)
    config["output"].update(checkpoint_dir=str(tmp_path / "models"), results_dir=str(tmp_path / "results"))
    config["data"]["test_csv"] = str(tmp_path / "test_not_available.csv")

    pipeline.prepare(config)
    artifact, = (tmp_path / "sgns").iterdir()
    meta = load_json(artifact / "embedding_meta.json")
    assert meta["algorithm"] == "sgns_pytorch"
    assert meta["implementation"] == "self_implemented_skipgram_negative_sampling"
    assert meta["train_only"] and meta["num_sequences"] == 48
    vocab = load_json(artifact / "vocab.json")
    matrix = torch.load(artifact / "embedding_matrix.pt", weights_only=True)
    assert sorted(vocab.values()) == list(range(len(matrix)))
    encoded = pipeline._encode("zzqxx", vocab, 4, meta["tokenization"])
    assert encoded == [UNK_ID, PAD_ID, PAD_ID, PAD_ID]

    for freeze in (True, False):
        config["model"]["freeze_embeddings"] = freeze
        if freeze:
            # Fixed weights make validation Macro-F1 tie and trigger patience.
            config["training"].update(epochs=4, patience=1, learning_rate=0.0)
        else:
            config["training"].update(epochs=1, learning_rate=0.0001)
        pipeline.train(config)
    log = capsys.readouterr().out
    assert log.count("Reusing SGNS embeddings") == 2
    assert "Early stopping at epoch 2" in log
    assert list((tmp_path / "sgns").iterdir()) == [artifact]

    config["data"]["test_csv"] = str(test_csv)
    for freeze, variant in ((True, "static"), (False, "non_static")):
        config["model"]["freeze_embeddings"] = freeze
        checkpoint = torch.load(tmp_path / "models" / variant / "best_model.pt", weights_only=True)
        assert checkpoint["best_epoch"] == 1
        assert checkpoint["selection_metric"] == "validation_macro_f1"
        assert checkpoint["runtime"]["embedding_meta"] == meta
        trained_matrix = checkpoint["model_state_dict"]["embedding.weight"]
        assert torch.equal(trained_matrix, matrix) == freeze
        pipeline.evaluate(config)
        results = tmp_path / "results" / variant
        metrics = load_json(results / "metrics.json")
        assert metrics["samples"] == 48
        assert metrics["variant"] == variant
        assert len(metrics["confusion_matrix"]) == 4
        assert (results / "confusion_matrix.png").is_file()

    config["predict"]["input_text"] = "Đội tuyển Việt Nam chuẩn bị thi đấu"
    pipeline.predict(config)
    assert capsys.readouterr().out.count("softmax score=") == 3
    predict_csv = tmp_path / "predict.csv"
    pd.DataFrame({"title": [config["predict"]["input_text"], ""]}).to_csv(predict_csv, index=False)
    config["predict"]["input_csv"] = str(predict_csv)
    pipeline.predict(config)
    predictions = pd.read_csv(tmp_path / "results" / "non_static" / "predictions.csv")
    assert predictions.loc[0, "predicted_label"] in metrics["label_names"]
    assert predictions.loc[1, "error"] == "empty text"
