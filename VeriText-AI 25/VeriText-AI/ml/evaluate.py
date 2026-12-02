"""Evaluate a detector on a held-out split.

    python ml/evaluate.py --model tfidf                         # TF-IDF + Logistic Regression baseline
    python ml/evaluate.py --model transformer --limit 500       # Hugging Face RoBERTa detector (slow on CPU)

Metrics: accuracy, precision, recall, F1, ROC-AUC and the confusion matrix.
Results are printed and saved to models/eval_<model>_<split>.json.

IMPORTANT: Hello-SimpleAI/chatgpt-detector-roberta was trained on HC3 itself. Scores for the
transformer on HC3 data may therefore overestimate how well it generalises to other text.
The two models are evaluated independently and their predictions are never combined.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
LABELS = ["Human-written (0)", "AI-generated (1)"]


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int], y_score: Sequence[float] | None = None) -> Dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    m = {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    if y_score is not None and len(set(y_true.tolist())) == 2:
        m["roc_auc"] = float(roc_auc_score(y_true, y_score))
    else:
        m["roc_auc"] = None
    return m


def format_report(name: str, split: str, m: Dict) -> str:
    cm = m["confusion_matrix"]
    auc = f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None else "n/a"
    lines = [
        "=" * 56,
        f" {name} - {split} split ({m['n_samples']:,} samples)",
        "=" * 56,
        f" Accuracy : {m['accuracy']:.4f}",
        f" Precision: {m['precision']:.4f}   (positive class = AI-generated)",
        f" Recall   : {m['recall']:.4f}",
        f" F1-score : {m['f1']:.4f}",
        f" ROC-AUC  : {auc}",
        "",
        " Confusion matrix (rows = actual, cols = predicted)",
        f"{'':<22}{'pred Human':>12}{'pred AI':>12}",
        f" {'actual Human':<21}{cm[0][0]:>12,}{cm[0][1]:>12,}",
        f" {'actual AI':<21}{cm[1][0]:>12,}{cm[1][1]:>12,}",
        "=" * 56,
    ]
    return "\n".join(lines)


def load_split(split: str, limit: int | None, seed: int = 42) -> pd.DataFrame:
    path = DATA_DIR / f"hc3_{split}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run `python ml/prepare_hc3.py` first.")
    df = pd.read_csv(path).dropna(subset=["text"])
    if limit and limit < len(df):
        df = df.sample(n=limit, random_state=seed)      # random (not head) so classes stay mixed
    return df.reset_index(drop=True)


def eval_tfidf(df: pd.DataFrame) -> Dict:
    import joblib

    vec_path, clf_path = MODEL_DIR / "tfidf_vectorizer.joblib", MODEL_DIR / "tfidf_logreg.joblib"
    if not (vec_path.exists() and clf_path.exists()):
        raise SystemExit("TF-IDF model not found. Run `python ml/train_tfidf.py` first.")
    vec, clf = joblib.load(vec_path), joblib.load(clf_path)
    X = vec.transform(df["text"])
    proba = clf.predict_proba(X)[:, 1]
    return compute_metrics(df["label"], (proba >= 0.5).astype(int), proba)


def eval_transformer(df: pd.DataFrame) -> Dict:
    sys.path.insert(0, str(ROOT / "backend"))
    from app.services.ml_detector import get_detector

    det = get_detector()
    det.load()
    texts = df["text"].tolist()
    scores = []
    for i in range(0, len(texts), 64):
        scores.extend(a for a, _ in det.predict_texts(texts[i:i + 64]))   # P(AI)
        print(f"  scored {min(i + 64, len(texts))}/{len(texts)}", end="\r")
    print()
    scores = np.asarray(scores)
    return compute_metrics(df["label"], (scores >= 0.5).astype(int), scores)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["tfidf", "transformer"], default="tfidf")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--limit", type=int, default=None, help="Random subset size (recommended for the transformer on CPU)")
    args = ap.parse_args()

    df = load_split(args.split, args.limit)
    metrics = eval_tfidf(df) if args.model == "tfidf" else eval_transformer(df)
    print(format_report(args.model, args.split, metrics))

    MODEL_DIR.mkdir(exist_ok=True)
    out = MODEL_DIR / f"eval_{args.model}_{args.split}.json"
    out.write_text(json.dumps(metrics, indent=2))
    print(f"Saved metrics to {out}")


if __name__ == "__main__":
    main()
