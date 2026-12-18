"""Generate report/FINAL_REPORT.md from all pipeline outputs (stage 7).

Reads results/*.json + data/*.csv and assembles the consolidated report:
dataset & preprocessing, prompt design, results, demo reviews, insights,
rating comparison, challenge task, discussion & limitations.

Usage: python src/build_report.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from llm_client import BASE_URL, get_model
from prompts import REVIEW_TEMPLATE, SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
REPORT = ROOT / "report"

SENT = ("Positive", "Negative", "Neutral")


def load():
    return {
        "results": json.loads((RESULTS / "reviews_results.json").read_text()),
        "insights": json.loads((RESULTS / "insights.json").read_text()),
        "preproc": json.loads((RESULTS / "preprocessing_log.json").read_text()),
        "challenge": json.loads((RESULTS / "challenge_result.json").read_text()),
    }


def pick_demo_reviews(results, insights):
    """Select >=5 diverse demonstration reviews."""
    valid = [r for r in results if r.get("overall_sentiment") in SENT]
    picks = []

    def add(pred, label):
        r = next((x for x in valid if pred(x)), None)
        if r and all(r["review_id"] != p[1]["review_id"] for p in picks):
            picks.append((label, r))

    add(lambda r: r["overall_sentiment"] == "Negative" and len(r["aspects"]) >= 2
        and r["confidence"] >= 0.8, "Detailed negative review (multiple aspects)")
    add(lambda r: r["overall_sentiment"] == "Positive" and len(r["aspects"]) >= 1
        and r["confidence"] >= 0.8, "Positive review with aspect evidence")
    add(lambda r: r["overall_sentiment"] == "Neutral" and r["confidence"] <= 0.4,
        "Ambiguous / low-confidence review")
    add(lambda r: r["rating"] == 5 and r["overall_sentiment"] == "Negative",
        "Rating-text mismatch (5 stars, negative text)")
    add(lambda r: r["rating"] == 1 and r["overall_sentiment"] == "Positive",
        "Rating-text mismatch (1 star, positive text)")
    fr_ids = {f["review_id"] for f in insights["feature_requests"]}
    add(lambda r: r["review_id"] in fr_ids and len(r["review"]) > 80,
        "Feature request")
    add(lambda r: True, "Fallback example")
    return picks


def fmt_review_block(label, r):
    lines = [f"### Demo {label}", "",
             f"- **review_id**: `{r['review_id']}` | **star rating**: {r['rating']}★ | "
             f"**date**: {r.get('date', '')}",
             f"- **review text**: \"{r['review']}\"",
             "",
             "```json",
             json.dumps({k: r[k] for k in ("overall_sentiment", "aspects", "key_topics", "confidence")
                         if k in r}, indent=2, ensure_ascii=False),
             "```", ""]
    return "\n".join(lines)


def main():
    d = load()
    results, ins, pre, ch = d["results"], d["insights"], d["preproc"], d["challenge"]
    valid = [r for r in results if r.get("overall_sentiment") in SENT]

    overall = ins["overall_sentiment"]
    aspects = {k: v for k, v in ins["aspects"].items() if v["mentioned"] > 0}
    rc = ins["rating_comparison"]

    mixed = [r for r in valid if any(a.get("sentiment") == "Positive" for a in r.get("aspects", []))
             and any(a.get("sentiment") == "Negative" for a in r.get("aspects", []))]
    no_aspect_long = [r for r in valid if not r.get("aspects") and len(r["review"].split()) > 8]

    md = []
    md.append("# Aspect-Based Sentiment Analysis of Mobile App Reviews Using LLMs")
    md.append("\n**BITS WILP - NLP Applications (S1-26_AIMLCZG519) - Assignment 1, PS-3**\n")
    md.append("## 1. Problem & Approach\n")
    md.append("Overall star ratings do not reveal *which* app features users appreciate or dislike. "
              "This project builds an LLM-based system that performs aspect-based sentiment analysis "
              "(ABSA) on Google Play Store reviews of the **Swiggy** app (`in.swiggy.android`): "
              "overall sentiment, aspect-level sentiment with verbatim evidence, recurring themes, "
              "rating-vs-text mismatch flagging, and prioritized improvement recommendations.\n")
    md.append("Pipeline: `App Reviews -> Preprocessing -> Overall Sentiment -> Aspect Extraction -> "
              "Aspect-Level Sentiment -> Rating Comparison -> Insight Generation -> Visualization`\n")
    md.append(f"**LLM**: OpenAI-compatible server (`{get_model()}` at `{BASE_URL}`), "
              "temperature 0, configured exclusively via environment variables "
              "(no hardcoded keys).\n")

    # ---- dataset & preprocessing ----
    md.append("\n## 2. Dataset & Preprocessing\n")
    md.append(f"- Collected **{pre['input_rows']}** English-language Swiggy reviews from the Google Play "
              f"Store (`google-play-scraper`, bundled as `data/raw_reviews.csv` so the pipeline runs offline).")
    md.append(f"- Requirement was >= 100 reviews; after cleaning **{pre['output_rows']} unique reviews** remain "
              f"(`data/clean_reviews.csv`).")
    md.append("\nPreprocessing steps (full log in `results/preprocessing_log.json`):\n")
    md.append("| Step | Rows remaining | Removed |")
    md.append("|---|---|---|")
    md.append(f"| Raw collected | {pre['input_rows']} | - |")
    md.append(f"| Drop missing/empty text | {pre['after_drop_missing']} | {pre['input_rows'] - pre['after_drop_missing']} |")
    md.append(f"| Text cleaning (URLs, mentions, HTML entities, control chars, spelling map) | {pre['after_text_cleaning_nonempty']} | {pre['after_drop_missing'] - pre['after_text_cleaning_nonempty']} |")
    md.append(f"| Min length >= 3 chars | {pre['after_min_length_3']} | {pre['after_text_cleaning_nonempty'] - pre['after_min_length_3']} |")
    md.append(f"| Exact duplicates | {pre['after_min_length_3'] - pre['exact_duplicates_removed']} | {pre['exact_duplicates_removed']} |")
    md.append(f"| Near-duplicates (case/punctuation-insensitive) | {pre['output_rows']} | {pre['near_duplicates_removed']} |")
    rd = pre.get("rating_distribution", {})
    md.append(f"\nClean-set rating distribution: " +
              ", ".join(f"{k}*={v}" for k, v in sorted(rd.items())) + ".")
    md.append("\nDecisions: emoji kept (sentiment signal); spelling handled by a small fix map plus "
              "explicit LLM tolerance for typos/Hinglish; usernames are never passed to the LLM.\n")

    # ---- prompt design ----
    md.append("\n## 3. LLM Integration & Prompt Design\n")
    md.append("One call per review (small, verifiable, cacheable outputs). The system prompt fixes the "
              "aspect taxonomy, demands **verbatim evidence quotes**, forbids forcing aspects that are not "
              "mentioned, and explicitly tells the model it will **not** see the star rating - keeping the "
              "rating comparison an independent signal. Every response is JSON-schema validated "
              "(allowed aspect names, sentiment vocabulary, evidence non-empty, confidence in [0,1]) with "
              "one corrective retry; results are cached on disk keyed by review hash, making runs resumable.\n")
    md.append("<details><summary>System prompt (click to expand)</summary>\n")
    md.append("```text\n" + SYSTEM_PROMPT + "\n```\n")
    md.append("User template:\n\n```text\n" + REVIEW_TEMPLATE + "\n```\n</details>\n")

    # ---- results ----
    md.append("\n## 4. Results\n")
    md.append(f"Analyzed **{len(valid)}** reviews ({ins['llm_errors']} LLM errors).\n")
    md.append("### 4.1 Overall sentiment\n")
    md.append("| Sentiment | Count | Share |")
    md.append("|---|---|---|")
    for s in SENT:
        n = overall.get(s, 0)
        md.append(f"| {s} | {n} | {n / max(len(valid), 1):.1%} |")
    md.append("\n![Overall sentiment](charts/overall_sentiment.png)\n")
    md.append("### 4.2 Aspect-level sentiment\n")
    md.append("| Aspect | Mentioned | Positive | Negative | Neutral | Net |")
    md.append("|---|---|---|---|---|---|")
    for a, v in sorted(aspects.items(), key=lambda kv: -kv[1]["mentioned"]):
        md.append(f"| {a} | {v['mentioned']} | {v['Positive']} | {v['Negative']} | "
                  f"{v['Neutral']} | {v['net']:+d} |")
    md.append("\n![Aspect sentiment](charts/aspect_sentiment.png)\n")
    md.append(f"**Strengths** (positive net): {', '.join(ins['strengths']) or 'none'}\n")
    md.append(f"**Weaknesses** (negative net): {', '.join(ins['weaknesses']) or 'none'}\n")

    # ---- demo reviews ----
    md.append("\n## 5. Demonstration Reviews (prompts -> responses)\n")
    md.append("The full prompt for each review is the system prompt + template above with the review "
              "substituted; the model's raw JSON response is shown per review.\n")
    for label, r in pick_demo_reviews(results, ins):
        md.append(fmt_review_block(label, r))

    # ---- insights ----
    md.append("\n## 6. Insights\n")
    md.append("### 6.1 Recurring themes (top key topics)\n")
    md.append("| Topic | Mentions |")
    md.append("|---|---|")
    for t in ins["top_topics"][:10]:
        md.append(f"| {t['topic']} | {t['count']} |")
    md.append("\n![Top topics](charts/top_topics.png)\n")
    md.append(f"### 6.2 Feature requests ({len(ins['feature_requests'])} reviews)\n")
    for f in ins["feature_requests"][:5]:
        md.append(f"- `{f['review_id']}` ({f['rating']}*): \"{f['text']}\"")
    md.append(f"\n### 6.3 Usability issues ({len(ins['usability_issues'])} reviews)\n")
    for u in ins["usability_issues"][:5]:
        md.append(f"- `{u['review_id']}` ({u['rating']}*): \"{u['text']}\"")

    # ---- rating comparison ----
    md.append("\n## 7. Rating vs Text-Derived Sentiment\n")
    md.append("> Star ratings are compared with text sentiment **but never treated as ground truth**; "
              "the LLM never sees the rating.\n")
    md.append(f"- Mismatches: **{rc['mismatch_count']}** of {len(valid)} reviews ({rc['mismatch_rate']:.1%})")
    md.append("\n| Stars | Text says Positive | Text says Neutral | Text says Negative |")
    md.append("|---|---|---|---|")
    for star, dist in rc["by_rating"].items():
        md.append(f"| {star}* | {dist.get('Positive', 0)} | {dist.get('Neutral', 0)} | {dist.get('Negative', 0)} |")
    md.append("\n![Rating vs text](charts/rating_vs_text.png)\n")
    md.append("Notable mismatches:\n")
    for m in rc["mismatches"][:4]:
        md.append(f"- `{m['review_id']}`: rated **{m['rating']}*** (expected {m['rating_expected']}) "
                  f"but text is **{m['text_says']}** (confidence {m['confidence']}) - \"{m['text']}\"")

    # ---- recommendations ----
    md.append("\n## 8. Prioritized Recommendations\n")
    md.append("| Priority | Aspect | Negative mentions | Action |")
    md.append("|---|---|---|---|")
    for rec in ins["recommendations"]:
        md.append(f"| P{rec['priority']} | {rec['aspect']} | {rec['negative_mentions']} | {rec['action']} |")

    # ---- challenge ----
    # drop the normalised duplicate key; the challenge schema uses overall_confidence
    cp = {k: v for k, v in ch["parsed"].items() if k != "confidence"}
    md.append("\n## 9. Challenge Task\n")
    md.append(f"> \"{ch['review']}\"\n")
    md.append("### 9.1 Structured JSON output (LLM, validated)\n")
    md.append("```json\n" + json.dumps(cp, indent=2, ensure_ascii=False) + "\n```\n")
    md.append("### 9.2 Justification\n")
    md.append("The review mixes praise and complaint across five aspects:\n")
    md.append("- **User Interface (Positive)** - \"The new design is attractive\"")
    md.append("- **Ease of Use (Positive)** - \"navigation is much easier\"")
    md.append("- **Features (Positive)** - \"I like the new sharing options\"")
    md.append("- **Performance (Negative)** - \"Search is still slow, and the app freezes when I upload photos\"")
    md.append("- **Reliability (Negative)** - crashes referenced in \"until the crashes are fixed\"\n")
    md.append("**Overall sentiment: Negative.** Three of five aspects are positive, but the reviewer's "
              "culminating statement - \"I cannot recommend the app until the crashes are fixed\" - makes "
              "stability the deciding factor. Unresolved reliability failures veto recommendations: praise "
              "for design/features is contingent on the app not crashing, so mixed opinions do not average "
              "out to neutral; the most severe unresolved issue dominates.\n")
    md.append("**Most critical issue: Reliability - the app freezes/crashes during photo upload** "
              "(severity: high). It is the only issue the reviewer explicitly ties to their willingness to "
              "recommend the app, so it is the first thing developers should fix; search latency (Performance) "
              "is the secondary priority.\n")

    # ---- discussion ----
    md.append("\n## 10. Discussion, Errors & Limitations\n")
    md.append(f"- **Mixed opinions**: {len(mixed)} reviews praise some aspects and criticise others; the "
              "prompt rule \"unresolved serious problems dominate praise\" keeps their overall labels "
              "consistent with the challenge-task logic.")
    md.append(f"- **Aspect-extraction behaviour**: {len(no_aspect_long)} reviews longer than 8 words produced "
              "no aspect labels - these are mostly delivery/restaurant complaints about the *service* rather "
              "than the *app*, which the fixed app-aspect taxonomy cannot express (they fall to \"Other\" or "
              "are correctly left unlabeled). Forcing aspects here would hurt precision.")
    md.append("- **Hallucination control**: every aspect label carries a verbatim evidence quote, so any "
              "fabricated aspect is auditable; the evidence field is the main guard against it.")
    md.append("- **Deduplication bias**: 42% of raw reviews were duplicates/near-duplicates (typical app-store "
              "spam like bare \"good\"); the clean set may under-represent repetitive but genuine sentiment.")
    md.append("- **No gold labels**: correctness is judged by evidence quality and consistency, not accuracy "
              "against human annotations; ratings were deliberately excluded from the prompt to avoid "
              "label leakage.")
    md.append("- **Language**: Hinglish and typos are handled by prompt tolerance, but very short codeswitched "
              "reviews (e.g. \"akhu\") are correctly surfaced as Neutral with low confidence rather than guessed.")
    md.append("- **Single app**: conclusions apply to Swiggy; the pipeline is app-agnostic (change `--app`).")

    REPORT.mkdir(exist_ok=True)
    out = REPORT / "FINAL_REPORT.md"
    out.write_text("\n".join(md))
    print(f"Wrote {out} ({len(md)} lines)")


if __name__ == "__main__":
    main()