"""Train the TF-IDF + Logistic Regression baseline on the prepared HC3 data.

    python ml/prepare_hc3.py
    python ml/train_tfidf.py

Saves models/tfidf_vectorizer.joblib and models/tfidf_logreg.joblib, plus validation/test
metrics. This baseline is kept strictly separate from the Hugging Face transformer detector.
The vectorizer is fit on the training split only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from evaluate import compute_metrics, format_report

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"


def read(split: str) -> pd.DataFrame:
    path = DATA_DIR / f"hc3_{split}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run `python ml/prepare_hc3.py` first.")
    return pd.read_csv(path).dropna(subset=["text"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-features", type=int, default=200_000)
    ap.add_argument("--C", type=float, default=4.0, help="Inverse regularisation strength")
    args = ap.parse_args()

    train, val, test = read("train"), read("val"), read("test")
    print(f"train={len(train):,} val={len(val):,} test={len(test):,}")

    t0 = time.time()
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=args.max_features, min_df=2,
        sublinear_tf=True, lowercase=True, strip_accents=None,
    )
    X_train = vectorizer.fit_transform(train["text"])                 # fit on TRAIN only
    clf = LogisticRegression(C=args.C, max_iter=2000, class_weight="balanced", solver="liblinear")
    clf.fit(X_train, train["label"])
    print(f"Trained in {time.time() - t0:.1f}s ({X_train.shape[1]:,} features)")

    results = {}
    for name, df in (("val", val), ("test", test)):
        proba = clf.predict_proba(vectorizer.transform(df["text"]))[:, 1]
        results[name] = compute_metrics(df["label"], (proba >= 0.5).astype(int), proba)
        print(format_report("TF-IDF + Logistic Regression", name, results[name]))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(clf, MODEL_DIR / "tfidf_logreg.joblib")
    (MODEL_DIR / "tfidf_metrics.json").write_text(json.dumps(results, indent=2))
    print(f"Saved model, vectorizer and metrics to {MODEL_DIR}")


if __name__ == "__main__":
    main()
