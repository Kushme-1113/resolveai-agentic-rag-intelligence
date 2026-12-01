"""NLP complaint classifiers: TF-IDF + LogReg, LinearSVC, and Fine-Tuned MiniLM Transformer."""

import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import PRODUCT_GROUPS, get_device, get_logger

logger = get_logger(__name__)
TRANSFORMER_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class _TextDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_len: int = 192):
        self.enc = tokenizer(
            texts, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt"
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def _eval_preds(y_true: np.ndarray, y_pred: np.ndarray, name: str, lat_ms: float) -> Dict[str, object]:
    acc = float(accuracy_score(y_true, y_pred))
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "model": name,
        "test_accuracy": round(acc, 4),
        "macro_precision": round(float(p), 4),
        "macro_recall": round(float(r), 4),
        "macro_f1": round(float(f1), 4),
        "test_inference_ms": round(lat_ms, 2),
    }


def train_and_benchmark_classifiers(
    corpus_df: pd.DataFrame, epochs: int = 3, seed: int = 42
) -> Dict[str, object]:
    """Train TF-IDF baselines and fine-tune MiniLM Transformer on temporal train/test split."""
    label_to_id = {lbl: i for i, lbl in enumerate(PRODUCT_GROUPS)}
    tr_df = corpus_df[corpus_df["split"] == "train"].reset_index(drop=True)
    te_df = corpus_df[corpus_df["split"] == "test"].reset_index(drop=True)

    X_tr = tr_df["narrative_clean"].tolist()
    y_tr = tr_df["product_group"].map(label_to_id).to_numpy()
    X_te = te_df["narrative_clean"].tolist()
    y_te = te_df["product_group"].map(label_to_id).to_numpy()

    rows = []
    preds_map = {}

    # 1. TF-IDF + Logistic Regression
    tfidf_lr = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")),
            ("clf", LogisticRegression(max_iter=1000, C=2.0, random_state=seed)),
        ]
    )
    tfidf_lr.fit(X_tr, y_tr)
    t0 = time.perf_counter()
    p_lr = tfidf_lr.predict(X_te)
    ms_lr = (time.perf_counter() - t0) * 1000.0
    rows.append(_eval_preds(y_te, p_lr, "TF-IDF + Logistic Regression", ms_lr))
    preds_map["TF-IDF + Logistic Regression"] = p_lr

    # 2. TF-IDF + LinearSVC
    tfidf_svc = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")),
            ("clf", LinearSVC(C=1.0, random_state=seed)),
        ]
    )
    tfidf_svc.fit(X_tr, y_tr)
    t0 = time.perf_counter()
    p_svc = tfidf_svc.predict(X_te)
    ms_svc = (time.perf_counter() - t0) * 1000.0
    rows.append(_eval_preds(y_te, p_svc, "TF-IDF + LinearSVC", ms_svc))
    preds_map["TF-IDF + LinearSVC"] = p_svc

    # 3. Fine-tuned MiniLM Transformer (MPS / CPU)
    torch.manual_seed(seed)
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_NAME)
    tr_ds = _TextDataset(X_tr, y_tr.tolist(), tokenizer, max_len=160)
    te_ds = _TextDataset(X_te, y_te.tolist(), tokenizer, max_len=160)
    tr_loader = DataLoader(tr_ds, batch_size=32, shuffle=True)
    te_loader = DataLoader(te_ds, batch_size=64, shuffle=False)

    trf_model = AutoModelForSequenceClassification.from_pretrained(
        TRANSFORMER_NAME, num_labels=len(PRODUCT_GROUPS)
    ).to(device)
    opt = torch.optim.AdamW(trf_model.parameters(), lr=3e-5, weight_decay=0.01)

    logger.info("Fine-tuning MiniLM Transformer on device=%s for %d epochs...", device.type, epochs)
    for ep in range(1, epochs + 1):
        trf_model.train()
        tot_loss = 0.0
        for batch in tr_loader:
            opt.zero_grad()
            out = trf_model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(trf_model.parameters(), 1.0)
            opt.step()
            tot_loss += float(out.loss.item())
        logger.info("MiniLM epoch %d/%d | avg_loss=%.4f", ep, epochs, tot_loss / len(tr_loader))

    trf_model.eval()
    p_trf_list = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in te_loader:
            logits = trf_model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            p_trf_list.append(logits.argmax(dim=1).cpu().numpy())
    if device.type == "mps":
        torch.mps.synchronize()
    ms_trf = (time.perf_counter() - t0) * 1000.0
    p_trf = np.concatenate(p_trf_list)
    rows.append(_eval_preds(y_te, p_trf, "MiniLM Transformer (Fine-Tuned)", ms_trf))
    preds_map["MiniLM Transformer (Fine-Tuned)"] = p_trf

    comp_df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    best_name = str(comp_df.iloc[0]["model"])
    best_preds = preds_map[best_name]
    cm = confusion_matrix(y_te, best_preds)
    cls_rep = classification_report(
        y_te, best_preds, target_names=PRODUCT_GROUPS, output_dict=True, zero_division=0
    )

    return {
        "comparison_df": comp_df,
        "best_model_name": best_name,
        "tfidf_lr_pipeline": tfidf_lr,
        "transformer_model": trf_model.to("cpu"),
        "tokenizer": tokenizer,
        "confusion_matrix": cm.tolist(),
        "per_class_report": {
            c: {k: round(float(v), 4) for k, v in cls_rep[c].items() if k != "support"}
            | {"support": int(cls_rep[c]["support"])}
            for c in PRODUCT_GROUPS
        },
        "sentiment_omission_note": (
            "CFPB complaint records lack ground-truth sentiment labels; sentiment classification was "
            "intentionally omitted rather than training on unvalidated heuristics."
        ),
    }
