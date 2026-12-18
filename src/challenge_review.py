"""Challenge task (2 marks): deep analysis of the given mixed-sentiment review.

Sends the review through the LLM with a challenge-specific prompt that asks for
aspects + sentiment, the overall verdict, the most critical issue, evidence and
confidence scores. Saves results/challenge_result.json.

Usage: python src/challenge_review.py
"""
from __future__ import annotations

import json
from pathlib import Path

from analyze_reviews import extract_json, validate
from llm_client import chat
from prompts import build_challenge_messages

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

CHALLENGE_REVIEW = (
    "The new design is attractive and navigation is much easier. "
    "Search is still slow, and the app freezes when I upload photos. "
    "I like the new sharing options, but I cannot recommend the app until "
    "the crashes are fixed."
)


def main():
    messages = build_challenge_messages(CHALLENGE_REVIEW)
    raw = chat(messages, temperature=0.0, max_tokens=1500)
    obj = extract_json(raw)

    # challenge schema uses "overall_confidence"; normalise for the shared validator
    if "confidence" not in obj and "overall_confidence" in obj:
        obj["confidence"] = obj["overall_confidence"]

    errs = validate(obj)
    out = {
        "review_id": "challenge-1",
        "review": CHALLENGE_REVIEW,
        "validation_errors": errs,
        "parsed": obj,
        "raw_response": raw,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "challenge_result.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))

    print("=== Challenge review ===")
    print(CHALLENGE_REVIEW)
    print("\n=== Parsed JSON ===")
    print(json.dumps(obj, indent=2, ensure_ascii=False))
    if errs:
        print(f"\nWARNING validation issues: {errs}")
    print(f"\nSaved -> {RESULTS / 'challenge_result.json'}")


if __name__ == "__main__":
    main()