"""Run the LLM ABSA pipeline over the cleaned reviews (stage 3-4).

Usage:
    python src/analyze_reviews.py             # all reviews
    python src/analyze_reviews.py --limit 5   # quick smoke test

Output:
    results/reviews_results.json   one record per review
    results/cache.json             incremental response cache (keyed by review hash),
                                   so reruns are free and the run is resumable
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import pandas as pd

from llm_client import chat
from prompts import ASPECTS, build_review_messages

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

SENTIMENTS = {"Positive", "Negative", "Neutral"}


def cache_key(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16]


def extract_json(text: str):
    """Pull the first JSON object out of a model response (tolerates fences/preamble)."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in response")
    return json.loads(text[start:end + 1])


def validate(obj) -> list[str]:
    errs = []
    if obj.get("overall_sentiment") not in SENTIMENTS:
        errs.append(f"overall_sentiment={obj.get('overall_sentiment')!r}")
    conf = obj.get("confidence")
    if not isinstance(conf, (int, float)) or isinstance(conf, bool) or not 0 <= conf <= 1:
        errs.append(f"confidence={conf!r}")
    aspects = obj.get("aspects")
    if not isinstance(aspects, list):
        errs.append("aspects is not a list")
    else:
        for a in aspects:
            if not isinstance(a, dict):
                errs.append("aspect entry not an object")
                continue
            if a.get("aspect_name") not in ASPECTS:
                errs.append(f"aspect_name={a.get('aspect_name')!r}")
            if a.get("sentiment") not in SENTIMENTS:
                errs.append(f"aspect sentiment={a.get('sentiment')!r}")
            if not str(a.get("evidence", "")).strip():
                errs.append("empty evidence")
    if not isinstance(obj.get("key_topics"), list):
        errs.append("key_topics is not a list")
    return errs


def analyse(review_text: str):
    """One review -> (parsed dict, raw response). One corrective retry on bad output."""
    messages = build_review_messages(review_text)
    raw = chat(messages)
    obj = extract_json(raw)
    errs = validate(obj)
    if errs:
        messages += [
            {"role": "assistant", "content": raw},
            {"role": "user", "content":
                f"Your previous answer had problems: {', '.join(errs)}. "
                "Reply with ONLY the corrected JSON, same shape as requested."},
        ]
        raw = chat(messages)
        obj = extract_json(raw)
    return obj, raw


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None, help="only process first N reviews")
    ap.add_argument("--no-cache", action="store_true", help="ignore existing cache")
    ap.add_argument("--retry-errors", action="store_true",
                    help="re-attempt reviews whose cached entry is an error")
    args = ap.parse_args()

    df = pd.read_csv(DATA / "clean_reviews.csv")
    if args.limit:
        df = df.head(args.limit)

    RESULTS.mkdir(exist_ok=True)
    cache_path = RESULTS / "cache.json"
    cache = {} if args.no_cache else (
        json.loads(cache_path.read_text()) if cache_path.exists() else {})

    results, n_cached, n_err = [], 0, 0
    t0 = time.time()
    for i, row in enumerate(df.itertuples(index=False), 1):
        key = cache_key(row.review)
        cached_entry = cache.get(key)
        skip_cache = args.retry_errors and cached_entry is not None and "error" in cached_entry
        if cached_entry is not None and not skip_cache:
            entry = cached_entry
            n_cached += 1
        else:
            try:
                obj, raw = analyse(str(row.review))
                entry = {"parsed": obj, "raw": raw}
            except Exception as e:  # noqa: BLE001
                n_err += 1
                entry = {"error": str(e)}
                print(f"  [{i}] {row.review_id} FAILED: {e}")
            cache[key] = entry
            cache_path.write_text(json.dumps(cache, indent=1, ensure_ascii=False))

        rec = {
            "review_id": row.review_id,
            "rating": int(row.rating),
            "date": getattr(row, "date", ""),
            "review": row.review,
            "review_raw": getattr(row, "review_raw", row.review),
        }
        if "error" in entry:
            rec.update({"overall_sentiment": "Error", "aspects": [],
                        "key_topics": [], "confidence": 0.0, "error": entry["error"]})
        else:
            rec.update(entry["parsed"])
        results.append(rec)

        if i % 10 == 0 or i == len(df):
            el = time.time() - t0
            print(f"  {i}/{len(df)} done | cached={n_cached} errors={n_err} "
                  f"| {el:.0f}s elapsed | {el / max(i - n_cached, 1):.1f}s/live-review")

    out = RESULTS / "reviews_results.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    ok = sum(1 for r in results if r["overall_sentiment"] in SENTIMENTS)
    print(f"Wrote {len(results)} records -> {out} | valid: {ok} | errors: {n_err}")


if __name__ == "__main__":
    main()