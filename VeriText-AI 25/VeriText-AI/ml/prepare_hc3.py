"""Prepare the HC3 (Human-ChatGPT Comparison Corpus) dataset.

Output (in ../data by default):
    hc3_train.csv, hc3_val.csv, hc3_test.csv   columns: text,label,question_id,source
    hc3_stats.json                             split sizes and class balance

Labels: 0 = Human-written, 1 = AI-generated (ChatGPT)

Leakage control
---------------
HC3 pairs several human answers and several ChatGPT answers with each *question*.
Answers to the same question are topically near-duplicates, so splitting at the answer level
would leak information between train and test. We therefore split by **question**: every
answer to a question goes to exactly one split. We also drop any answer text that appears in
more than one split.

Usage:
    python ml/prepare_hc3.py                      # downloads all.jsonl from the Hugging Face Hub
    python ml/prepare_hc3.py --local-file path/to/all.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data"
HC3_REPO = "Hello-SimpleAI/HC3"
HC3_FILE = "all.jsonl"       # all domains: reddit_eli5, open_qa, wiki_csai, medicine, finance


def clean_text(text) -> str:
    """Light cleaning: unicode normalisation + whitespace. Punctuation/case are kept."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​‌‍﻿]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_raw(local_file: str | None) -> List[Dict]:
    if local_file:
        path = Path(local_file)
    else:
        from huggingface_hub import hf_hub_download

        print(f"Downloading {HC3_FILE} from {HC3_REPO} (cached after first run)...")
        path = Path(hf_hub_download(repo_id=HC3_REPO, filename=HC3_FILE, repo_type="dataset"))
    print(f"Reading {path}")
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_records(raw: List[Dict], min_words: int) -> List[Dict]:
    records = []
    for qid, row in enumerate(raw):
        source = row.get("source", "unknown")
        for label, key in ((0, "human_answers"), (1, "chatgpt_answers")):
            for ans in row.get(key, []) or []:
                text = clean_text(ans)
                if len(text.split()) < min_words:      # drops empty / trivially short records
                    continue
                records.append({"text": text, "label": label, "question_id": qid, "source": source})
    return records


def split_by_question(df: pd.DataFrame, val_frac: float, test_frac: float, seed: int) -> Dict[str, pd.DataFrame]:
    qids = sorted(df["question_id"].unique())
    rng = random.Random(seed)
    rng.shuffle(qids)
    n = len(qids)
    n_test, n_val = int(n * test_frac), int(n * val_frac)
    test_q = set(qids[:n_test])
    val_q = set(qids[n_test:n_test + n_val])
    split = df["question_id"].map(lambda q: "test" if q in test_q else "val" if q in val_q else "train")
    return {name: df[split == name].reset_index(drop=True) for name in ("train", "val", "test")}


def drop_cross_split_duplicates(splits: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Remove from train/val any text that also appears in a held-out split."""
    test_texts = set(splits["test"]["text"])
    val_texts = set(splits["val"]["text"])
    splits["val"] = splits["val"][~splits["val"]["text"].isin(test_texts)].reset_index(drop=True)
    splits["train"] = splits["train"][~splits["train"]["text"].isin(test_texts | val_texts)].reset_index(drop=True)
    return splits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local-file", help="Path to a local HC3 all.jsonl (skips download)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--min-words", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw = load_raw(args.local_file)
    records = extract_records(raw, args.min_words)
    if not records:
        raise SystemExit("No usable records were found in the dataset.")
    df = pd.DataFrame(records).drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
    print(f"{len(df):,} cleaned answers from {df['question_id'].nunique():,} questions "
          f"(human={int((df.label == 0).sum()):,}, ai={int((df.label == 1).sum()):,})")

    splits = drop_cross_split_duplicates(split_by_question(df, args.val_frac, args.test_frac, args.seed))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, part in splits.items():
        part.to_csv(out / f"hc3_{name}.csv", index=False)
        stats[name] = {
            "rows": int(len(part)),
            "human": int((part.label == 0).sum()),
            "ai": int((part.label == 1).sum()),
            "questions": int(part.question_id.nunique()),
        }
        print(f"  {name:<5} {stats[name]}")

    # sanity check: no question appears in two splits
    qsets = {k: set(v.question_id) for k, v in splits.items()}
    assert not (qsets["train"] & qsets["val"] or qsets["train"] & qsets["test"] or qsets["val"] & qsets["test"]), \
        "Question leakage detected between splits"
    (out / "hc3_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"Saved processed datasets to {out}")


if __name__ == "__main__":
    main()
