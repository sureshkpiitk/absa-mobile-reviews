"""Visualize overall + aspect-level sentiment and rating comparison (stage 6).

Reads results/insights.json and results/reviews_results.json.
Writes PNG charts to report/charts/.

Usage: python src/visualize.py
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CHARTS = ROOT / "report" / "charts"

COLORS = {"Positive": "#2e7d32", "Negative": "#c62828", "Neutral": "#9e9e9e"}
SENTIMENTS = ["Positive", "Negative", "Neutral"]


def chart_overall(insights):
    dist = insights["overall_sentiment"]
    labels = [s for s in SENTIMENTS if dist.get(s)]
    vals = [dist[s] for s in labels]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, vals, color=[COLORS[s] for s in labels])
    ax.bar_label(bars, padding=3)
    ax.set_title(f"Overall sentiment - {insights['valid_reviews']} Swiggy reviews")
    ax.set_ylabel("reviews")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(CHARTS / "overall_sentiment.png", dpi=150)
    plt.close(fig)


def chart_aspects(insights):
    aspects = {k: v for k, v in insights["aspects"].items() if v["mentioned"] > 0}
    order = ["User Interface", "Performance", "Features", "Ease of Use",
             "Reliability", "Privacy", "Customer Support", "Other"]
    names = [a for a in order if a in aspects]
    pos = [aspects[a]["Positive"] for a in names]
    neu = [aspects[a]["Neutral"] for a in names]
    neg = [aspects[a]["Negative"] for a in names]

    fig, ax = plt.subplots(figsize=(9, 5))
    y = range(len(names))
    ax.barh(y, pos, color=COLORS["Positive"], label="Positive")
    ax.barh(y, neu, left=pos, color=COLORS["Neutral"], label="Neutral")
    ax.barh(y, neg, left=[p + n for p, n in zip(pos, neu)], color=COLORS["Negative"], label="Negative")
    for i, (p, n) in enumerate(zip(pos, neg)):
        ax.text(p + n + 1, i, str(p + n), va="center", fontsize=9, color="#555")
    ax.set_yticks(list(y))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_title("Aspect-level sentiment distribution")
    ax.set_xlabel("mentions")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(CHARTS / "aspect_sentiment.png", dpi=150)
    plt.close(fig)


def chart_rating_vs_text(results):
    """Stacked bars: star rating (x) vs text-derived sentiment (colors)."""
    by_rating = defaultdict(Counter)
    for r in results:
        s = r.get("overall_sentiment")
        if s in SENTIMENTS:
            by_rating[r["rating"]][s] += 1
    ratings = sorted(by_rating)
    fig, ax = plt.subplots(figsize=(8, 5))
    bottom = [0] * len(ratings)
    for s in SENTIMENTS:
        vals = [by_rating[rt][s] for rt in ratings]
        if not any(vals):
            continue
        ax.bar([str(rt) for rt in ratings], vals, bottom=bottom,
               color=COLORS[s], label=s, width=0.6)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_title("Star rating vs text-derived sentiment (mismatches = color blocks away from dominant)")
    ax.set_xlabel("star rating")
    ax.set_ylabel("reviews")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(CHARTS / "rating_vs_text.png", dpi=150)
    plt.close(fig)


def chart_topics(insights):
    top = insights["top_topics"][:10][::-1]
    names = [t["topic"] for t in top]
    vals = [t["count"] for t in top]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(names, vals, color="#1565c0")
    ax.set_title("Top key topics across reviews")
    ax.set_xlabel("mentions")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(CHARTS / "top_topics.png", dpi=150)
    plt.close(fig)


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    insights = json.loads((RESULTS / "insights.json").read_text())
    results = json.loads((RESULTS / "reviews_results.json").read_text())
    chart_overall(insights)
    chart_aspects(insights)
    chart_rating_vs_text(results)
    chart_topics(insights)
    print(f"Wrote 4 charts -> {CHARTS}")


if __name__ == "__main__":
    main()