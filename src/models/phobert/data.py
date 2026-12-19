import unicodedata
from pathlib import Path
import py_vncorenlp
import torch
from torch.utils.data import DataLoader, TensorDataset
from src.common.data_utils import LABEL_COLUMN, resolve_label

def create_segmenter(tokenizer_type, vncorenlp_dir):
    if tokenizer_type == "vncorenlp":
        full_path = str(Path(vncorenlp_dir).resolve())
        return py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=full_path)
    return None

def segment_one_text(text, tokenizer_type, rdr_segmenter):
    clean_text = unicodedata.normalize("NFC", str(text).strip())
    if clean_text == "":
        return ""
    if tokenizer_type == "vncorenlp":
        words_list = rdr_segmenter.word_segment(clean_text)
        return " ".join(words_list)
    else:
        from underthesea import word_tokenize
        return word_tokenize(clean_text, format="text")

def create_dataloader(
    df,
    text_col,
    tokenizer,
    label_to_id,
    max_length,
    batch_size,
    shuffle,
    tokenizer_type,
    rdr_segmenter,
):
    texts = []
    for text in df[text_col]:
        segmented = segment_one_text(text, tokenizer_type, rdr_segmenter)
        texts.append(segmented)

    label_ids = []
    for raw_label in df[LABEL_COLUMN]:
        label_id = resolve_label(raw_label, label_to_id)
        label_ids.append(label_id)

    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    labels = torch.tensor(label_ids, dtype=torch.long)
    dataset = TensorDataset(encoded["input_ids"], encoded["attention_mask"], labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)