"""Preprocess raw Play Store reviews (Assignment PS-3, stage 2).

Steps, each logged to results/preprocessing_log.json:
  1. drop rows with missing / empty text
  2. unicode NFKC normalisation + strip control characters
  3. remove URLs, emails, @mentions, HTML entities
  4. spelling normalisation (small app-review specific fix map;
     the LLM prompt additionally instructs tolerance for typos/Hinglish)
  5. collapse repeated punctuation and whitespace
  6. exact dedupe on cleaned text, then near-dedupe on a normalised key
  7. minimum length filter (>= 3 chars)

Decision: emoji are KEPT because they carry sentiment signal ("good 👍");
all other "unnecessary characters" (control chars, excessive punctuation,
URLs, mentions) are removed.

Input : data/raw_reviews.csv
Output: data/clean_reviews.csv  (review_id, review_raw, review, rating, date, username)
Log   : results/preprocessing_log.json
"""
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
MENTION_RE = re.compile(r"@\w+")
HTML_ENT_RE = re.compile(r"&[a-zA-Z#0-9]{2,8};")
CTRL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
PUNCT_RUN_RE = re.compile(r"([!?.,;:])\1+")
WS_RE = re.compile(r"\s+")

# Deliberately small and honest: only obvious app-review misspellings.
# Everything else is left to the LLM (which is instructed to be typo-tolerant).
SPELLING_FIXES = {
    "swigy": "swiggy", "swyy": "swiggy", "swigg": "swiggy", "swiigy": "swiggy",
    "zomto": "zomato", "zomtao": "zomato",
    "delievery": "delivery", "delivary": "delivery", "delivey": "delivery",
    "recieve": "receive", "reciept": "receipt",
    "custmer": "customer", "custumer": "customer",
    "refund": "refund", "reffund": "refund",
    "aplication": "application",
}


def normalize_key(text: str) -> str:
    """Key used for near-duplicate detection: lowercase alnum-only."""
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    text = CTRL_RE.sub("", text)
    text = HTML_ENT_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    for wrong, right in SPELLING_FIXES.items():
        text = re.sub(rf"\b{wrong}\b", right, text, flags=re.IGNORECASE)
    text = PUNCT_RUN_RE.sub(r"\1", text)
    text = WS_RE.sub(" ", text).strip()
    return text


def main():
    df = pd.read_csv(DATA / "raw_reviews.csv")
    log = {"input_rows": len(df)}

    # keep the untouched original for the report / evidence display
    df["review_raw"] = df["review"]

    # 1. missing / empty
    df = df[df["review"].notna() & (df["review"].astype(str).str.strip() != "")]
    log["after_drop_missing"] = len(df)

    # 2-5. text cleaning
    df["review"] = df["review"].map(clean_text)
    df = df[df["review"].str.len() > 0]
    log["after_text_cleaning_nonempty"] = len(df)

    # 7. minimum length
    df = df[df["review"].str.len() >= 3]
    log["after_min_length_3"] = len(df)

    # 6a. exact duplicates
    before = len(df)
    df = df.drop_duplicates(subset=["review"])
    log["exact_duplicates_removed"] = before - len(df)

    # 6b. near duplicates (same text modulo punctuation/case)
    df["_dup_key"] = df["review"].map(normalize_key)
    before = len(df)
    df = df.drop_duplicates(subset=["_dup_key"])
    log["near_duplicates_removed"] = before - len(df)
    df = df.drop(columns="_dup_key")

    df = df.rename(columns={"review": "review"})  # cleaned text stays in `review`
    out_cols = ["review_id", "review_raw", "review", "rating", "date", "username"]
    df = df[[c for c in out_cols if c in df.columns]]

    DATA.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    path = DATA / "clean_reviews.csv"
    df.to_csv(path, index=False)

    log["output_rows"] = len(df)
    log["rating_distribution"] = df["rating"].value_counts().sort_index().to_dict()
    log["notes"] = [
        "emoji kept (sentiment signal)",
        "spelling fixes: small map only; LLM prompt handles residual typos/Hinglish",
        "near-dedupe key = lowercase alphanumeric",
    ]
    (RESULTS / "preprocessing_log.json").write_text(json.dumps(log, indent=2, default=str))

    print(json.dumps(log, indent=2, default=str))
    print(f"Saved -> {path}")


if __name__ == "__main__":
    main()