# CNN-SPE + shared utilities (YAML / 3-method group architecture)

**NLP Final Project — Vietnamese News Classification**  
Model owner: **Huyền**. Paper: Byoung-Doo Oh & Yu-Seop Kim, *Lightweight Text Classifier using Sinusoidal Positional Encoding*, AACL-IJCNLP 2020.  
Official paper: https://aclanthology.org/2020.aacl-main.8/

This is an **educational PyTorch reimplementation**, **not** the authors' official source code. It adapts their single-CNN + positional encoding architecture by training **Word2Vec from the group's training split** instead of using pretrained GloVe.

## 1. Organization

```text
Vietnamese-News-Classification/
├── run.py                         # ONE command for all 3 methods
├── configs/
│   ├── cnn_spe.yaml               
│   ├── cnn_spe_no_spe.yaml        # Optional ablation / same embedding
│   ├── method_1.yaml.example      # Two teammate placeholders
│   └── method_2.yaml.example
├── src/
│   ├── common/
│   │   ├── config.py              # Read YAML; resolve project paths
│   │   ├── data_utils.py          # Shared CSV + label mapping
│   │   └── metrics.py             # Shared Accuracy, Macro-F1, confusion matrix
│   └── models/
│       ├── method_1/pipeline.py   # PLACEHOLDER (not implemented)
│       ├── method_2/pipeline.py   # PLACEHOLDER (not implemented)
│       └── cnn_spe/
│           ├── model.py           # SPE, Conv1D, LayerNorm, max/avg pooling
│           ├── text_utils.py      # Vietnamese tokenizer, vocab, NewsDataset
│           ├── train_word2vec.py  # Word2Vec prepare() from train.csv
│           └── pipeline.py        # train/evaluate/predict and checkpoint loading
├── tests/
├── examples/                       # Synthetic smoke-test data ONLY
├── requirements-cnn-spe.txt
└── MERGE_INTO_GROUP_REPO.md
```

The group's original `data/`, `src/crawl.py`, `src/preprocess.py`, `labels.json`, and other members' models are **not replaced** by this package.

## 2. Requirements

Recommended: Python **3.10–3.12**, virtual environment. At the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cnn-spe.txt
```

On Windows, activate with `.venv\\Scripts\\activate` instead. For GPU use, install the appropriate PyTorch build for your CUDA environment; CPU also works.

## 3. Adapt YAML to your dataset

Open `configs/cnn_spe.yaml`. Check that these match the group's files:

```yaml
data:
  train_csv: data/train.csv
  validation_csv: data/validation.csv
  test_csv: data/test.csv
  text_column: title
  label_column: label          # Can be changed to label_id, category, etc.
  labels_file: labels.json
```

Supported `labels.json` examples:

```json
{"education": 0, "business": 1, "sports": 2, "health": 3}
```

Or `{"0": "education", "1": "business", ...}` or `{ "label_to_id": {...} }`. If your group's CSV already uses numeric class IDs, the shared file must map them to the right category names. When no `labels.json` exists, the code can derive a mapping from **training labels**, but for three-method comparisons **commit one shared mapping**.

`embedding.body_column: content` means Word2Vec will use the titles and article bodies from **train.csv only**. If `content` does not exist, it prints a warning and uses titles alone. Vietnamese raw text should use `tokenizer: underthesea`; `whitespace` is appropriate only for already word-segmented text and smoke tests.

## 4. Full pipeline: only TWO CLI parameters

```bash
# Train NEW Word2Vec exactly once (train split ONLY)
python run.py --config configs/cnn_spe.yaml --mode prepare

# Train CNN-SPE; select best epoch on validation Macro-F1
python run.py --config configs/cnn_spe.yaml --mode train

# Evaluate once on the untouched test split
python run.py --config configs/cnn_spe.yaml --mode evaluate

# Predict a new title interactively; program asks for the text
python run.py --config configs/cnn_spe.yaml --mode predict
```

Batch predict: edit `configs/cnn_spe.yaml` and set `predict.input_csv: path/to/unlabeled_teacher.csv` and optionally `predict.output_csv: results/cnn_spe/predictions.csv`; then run `--mode predict`. For one preconfigured title, set `predict.input_text: "<Vietnamese title>"` and leave `input_csv: null`.

Model artifacts after training:

```text
artifacts/cnn_spe/word2vec/
  word2vec.model
  embedding_matrix.pt
  embedding_meta.json
  vocab.json
artifacts/cnn_spe/main/
  best_model.pt
  config_used.yaml
  config.json
  labels.json
  vocab.json
  history.csv
  train_metrics.json
results/cnn_spe/
  metrics.json
  confusion_matrix.png
  predictions.csv       # after CSV predict
```

Evaluation and prediction recreate the model from **saved** checkpoint hyperparameters, avoiding mistakes if you edit the active YAML after training.

## 5. Optional CNN without SPE experiment

Both experiments use the **same Word2Vec embeddings**:

```bash
python run.py --config configs/cnn_spe_no_spe.yaml --mode train
python run.py --config configs/cnn_spe_no_spe.yaml --mode evaluate
```

The experiment directories are separate. Report the result as **CNN without SPE ablation**, not as a faithful reproduction of Yoon Kim's original TextCNN architecture.

## 6. Test before merging into the group repo

```bash
python -m unittest discover -s tests -v
bash run_smoke_test.sh
```

Smoke data in `examples/` is **fabricated for software testing**; it is not a training dataset for the instructor, and any metrics obtained from it are meaningless as experimental results. The output is deliberately written into `examples/smoke_outputs/` and excluded by `.gitignore`.

## 7. Paper architecture & implementation notes

```text
word segmentation → saved vocabulary → Word2Vec embedding (frozen)
→ add sinusoidal positional encoding to non-PAD tokens
→ ONE Conv1D (kernel 3, 128 filters, LINEAR activation)
→ LayerNorm → masked global Max + Average pooling
→ Concatenate → Dropout (0.1) → Dense logits
→ CrossEntropyLoss during training / Softmax at prediction
```

Paper settings that this code keeps by default: 1 CNN, 3-token filter width, 128 filters, linear activation, LayerNorm epsilon 1e-6, dual pooling, dropout 0.1, Adam learning rate 1e-4, batch size 40. Intentional adaptation: default 100-dimensional **self-trained Word2Vec** (the paper used frozen pretrained GloVe 300d). Some original implementation details, such as the normalization axis and padding handling, are not fully specified: this code applies LayerNorm across channels per valid time step and masks padded pooling windows. Mention these choices in the report.

**Academic integrity:** Gensim training Word2Vec from a new corpus does not mean implementing the Word2Vec optimizer from scratch. Confirm the instructor's requirements for the higher embedding score.

## 8. For the other two methods

`src/common/` is architecture-agnostic. The two other members implement their own `pipeline.py` exposing `prepare(config)`, `train(config)`, `evaluate(config)`, `predict(config)`; non-applicable operations may simply explain that they are unused. Train loops stay **inside each method**, NOT in common. `run.py` selects a pipeline once based on `config['method']`; there are no repeated `if method ==` branches.
