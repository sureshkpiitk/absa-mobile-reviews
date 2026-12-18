"""Collect Google Play Store reviews for a chosen app (Zomato by default).

Usage:
    python src/collect_reviews.py --app com.zomato --count 200

Writes data/raw_reviews.csv with columns:
    review_id, review, rating, date, username, app, thumbsUpCount
"""
import argparse
import csv
import time
from pathlib import Path

from google_play_scraper import reviews, Sort

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

SORT_MAP = {"newest": Sort.NEWEST, "relevant": Sort.MOST_RELEVANT, "rating": Sort.RATING}


def collect(app: str, count: int, sort: Sort):
    """Page through the Play Store review endpoint until `count` rows or exhaustion."""
    out, token = [], None
    while len(out) < count:
        batch, token = reviews(
            app,
            lang="en",
            country="in",
            sort=sort,
            count=min(100, count - len(out)),
            continuation_token=token,
        )
        if not batch:
            break
        for r in batch:
            out.append({
                "review_id": r["reviewId"],
                "review": (r.get("content") or "").strip(),
                "rating": r.get("score"),
                "date": r.get("at").strftime("%Y-%m-%d") if r.get("at") else "",
                "username": r.get("userName") or "",
                "app": app,
                "thumbsUpCount": r.get("thumbsUpCount", 0),
            })
        if token is None:
            break
        time.sleep(1.5)  # be polite to the endpoint
    return out[:count]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--app", default="com.zomato", help="Play Store package name")
    ap.add_argument("--count", type=int, default=200, help="number of reviews to collect")
    ap.add_argument("--sort", default="newest", choices=list(SORT_MAP))
    args = ap.parse_args()

    rows = collect(args.app, args.count, SORT_MAP[args.sort])
    if not rows:
        raise SystemExit("No reviews collected - endpoint blocked or app id wrong.")

    DATA.mkdir(exist_ok=True)
    path = DATA / "raw_reviews.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ratings = [r["rating"] for r in rows]
    print(f"Collected {len(rows)} reviews -> {path}")
    print(f"Rating distribution: 5*={ratings.count(5)} 4*={ratings.count(4)} "
          f"3*={ratings.count(3)} 2*={ratings.count(2)} 1*={ratings.count(1)}")


if __name__ == "__main__":
    main()