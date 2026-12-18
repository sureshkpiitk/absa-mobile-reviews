"""Aggregate LLM results into insights + rating-vs-text comparison (stage 5).

Produces results/insights.json:
  - overall sentiment distribution
  - per-aspect mention/sentiment stats, strengths & weaknesses
  - top key topics
  - feature requests (regex on text + LLM topic tags)
  - usability issues (negative Ease-of-Use / confusing topics)
  - rating-vs-text mismatches (ratings are NOT ground truth)

Usage: python src/insights.py
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

SENTIMENTS = {"Positive", "Negative", "Neutral"}
ASPECT_ORDER = ["User Interface", "Performance", "Features", "Ease of Use",
                "Reliability", "Privacy", "Customer Support", "Other"]

# feature-request signals: LLM topic tags OR phrasing in the review text
REQUEST_TOPIC_RE = re.compile(r"request|feature|please add|add a|add the|bring back|wish|improve|new option", re.I)
REQUEST_TEXT_RE = re.compile(r"\b(please\s+add|add\s+(a|the|more|new)|wish\s+(there|it|you)|bring\s+back|"
                             r"need\s+(a|more|an)|request(ing)?|should\s+(add|have|include)|want\s+(a|more))\b", re.I)
USABILITY_RE = re.compile(r"confus|hard to|difficult|not user friendly|not easy|clutter|complicated|awkward|struggl", re.I)


def expected_sentiment(rating: int) -> str:
    """Naive expectation used ONLY to flag mismatches; never treated as truth."""
    if rating >= 4:
        return "Positive"
    if rating == 3:
        return "Neutral"
    return "Negative"


def main():
    results = json.loads((RESULTS / "reviews_results.json").read_text())
    valid = [r for r in results if r.get("overall_sentiment") in SENTIMENTS]
    n_errors = len(results) - len(valid)

    # --- overall sentiment ---
    overall = Counter(r["overall_sentiment"] for r in valid)

    # --- aspect stats + evidence pools ---
    aspect_stats = {a: Counter() for a in ASPECT_ORDER}
    evidence = {a: {"Positive": [], "Negative": []} for a in ASPECT_ORDER}
    for r in valid:
        for a in r.get("aspects", []):
            an, s = a.get("aspect_name"), a.get("sentiment")
            if an not in aspect_stats or s not in SENTIMENTS:
                continue
            aspect_stats[an][s] += 1
            aspect_stats[an]["mentioned"] += 1
            ev = str(a.get("evidence", "")).strip()
            if ev and len(evidence[an][s]) < 10:
                evidence[an][s].append({"review_id": r["review_id"], "evidence": ev})

    aspects_out = {}
    for an in ASPECT_ORDER:
        c = aspect_stats[an]
        aspects_out[an] = {
            "mentioned": c["mentioned"],
            "Positive": c["Positive"], "Negative": c["Negative"], "Neutral": c["Neutral"],
            "net": c["Positive"] - c["Negative"],
            "top_negative_evidence": evidence[an]["Negative"][:5],
            "top_positive_evidence": evidence[an]["Positive"][:3],
        }

    strengths = sorted([a for a, v in aspects_out.items() if v["net"] > 0],
                       key=lambda a: -aspects_out[a]["Positive"])
    weaknesses = sorted([a for a, v in aspects_out.items() if v["net"] < 0],
                        key=lambda a: -aspects_out[a]["Negative"])

    ACTION_HINTS = {
        "Customer Support": "Review refund/complaint-resolution workflows and response quality",
        "Reliability": "Fix crashes, order failures and Instamart availability errors",
        "Features": "Fix COD acceptance, offer availability and cancellation-fee policies",
        "Performance": "Investigate search latency and upload freezes",
        "User Interface": "Address reported UI pain points",
        "Ease of Use": "Simplify confusing search and navigation flows",
        "Privacy": "Review data-handling complaints",
        "Other": "Service-level feedback (fees, delivery, refunds) - route to operations rather than the app team",
    }

    # prioritized recommendations: most-complained aspects first
    recommendations = [
        {"priority": i + 1, "aspect": a,
         "negative_mentions": aspects_out[a]["Negative"],
         "action": ACTION_HINTS.get(a, f"Address {a.lower()} issues")}
        for i, a in enumerate(weaknesses[:5])
    ]

    # --- key topics ---
    topics = Counter()
    for r in valid:
        for t in r.get("key_topics", []):
            if isinstance(t, str) and t.strip():
                topics[t.strip().lower()] += 1
    top_topics = [{"topic": t, "count": n} for t, n in topics.most_common(15)]

    # --- feature requests ---
    feature_requests = []
    for r in valid:
        tag_hit = any(REQUEST_TOPIC_RE.search(str(t)) for t in r.get("key_topics", []) if isinstance(t, str))
        text_hit = REQUEST_TEXT_RE.search(r.get("review", ""))
        if tag_hit or text_hit:
            feature_requests.append({
                "review_id": r["review_id"],
                "rating": r["rating"],
                "snippet": (text_hit.group(0) if text_hit else
                            next((t for t in r.get("key_topics", []) if isinstance(t, str)), "")),
                "text": r["review"][:220],
            })

    # --- usability issues ---
    usability = []
    for r in valid:
        eo_neg = any(a.get("aspect_name") == "Ease of Use" and a.get("sentiment") == "Negative"
                     for a in r.get("aspects", []))
        topic_hit = any(USABILITY_RE.search(str(t)) for t in r.get("key_topics", []) if isinstance(t, str))
        text_hit = USABILITY_RE.search(r.get("review", ""))
        if eo_neg or topic_hit or text_hit:
            usability.append({"review_id": r["review_id"], "rating": r["rating"],
                              "text": r["review"][:220]})

    # --- rating vs text ---
    by_rating = defaultdict(Counter)
    mismatches = []
    for r in valid:
        exp = expected_sentiment(r["rating"])
        by_rating[r["rating"]][r["overall_sentiment"]] += 1
        if r["overall_sentiment"] != exp:
            mismatches.append({
                "review_id": r["review_id"], "rating": r["rating"],
                "rating_expected": exp, "text_says": r["overall_sentiment"],
                "confidence": r.get("confidence"), "text": r["review"][:220],
            })

    insights = {
        "total_reviews": len(results),
        "valid_reviews": len(valid),
        "llm_errors": n_errors,
        "overall_sentiment": dict(overall),
        "aspects": aspects_out,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "recommendations": recommendations,
        "top_topics": top_topics,
        "feature_requests": feature_requests,
        "usability_issues": usability,
        "rating_comparison": {
            "note": "Ratings are compared with text-derived sentiment but never treated as ground truth.",
            "by_rating": {str(k): dict(v) for k, v in sorted(by_rating.items())},
            "mismatch_count": len(mismatches),
            "mismatch_rate": round(len(mismatches) / max(len(valid), 1), 3),
            "mismatches": mismatches,
        },
    }
    (RESULTS / "insights.json").write_text(json.dumps(insights, indent=2, ensure_ascii=False))

    # --- console summary ---
    print(f"Reviews: {len(results)} (valid {len(valid)}, errors {n_errors})")
    print(f"Overall sentiment: {dict(overall)}")
    print("\nAspect stats (mentioned | pos | neg | net):")
    for an in ASPECT_ORDER:
        v = aspects_out[an]
        if v["mentioned"]:
            print(f"  {an:<16} {v['mentioned']:>4} | {v['Positive']:>3} | {v['Negative']:>3} | {v['net']:+d}")
    print(f"\nStrengths: {strengths}")
    print(f"Weaknesses: {weaknesses}")
    print(f"Feature requests: {len(feature_requests)} | Usability issues: {len(usability)}")
    print(f"Rating mismatches: {len(mismatches)} ({insights['rating_comparison']['mismatch_rate']:.1%})")
    print(f"Wrote -> {RESULTS / 'insights.json'}")


if __name__ == "__main__":
    main()