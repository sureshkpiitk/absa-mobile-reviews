# Aspect-Based Sentiment Analysis of Mobile App Reviews Using LLMs

BITS WILP - M.Tech AIML - NLP Applications (S1-26_AIMLCZG519), Assignment 1, Problem Statement 3.

LLM-based aspect-based sentiment analysis (ABSA) over Google Play Store reviews of the
**Swiggy** app (`in.swiggy.android`), using a **locally hosted OpenAI-compatible LLM**
(default endpoint `http://localhost:8000/v1`). No API keys are hardcoded anywhere;
all configuration is read from environment variables (`.env`).

## Pipeline

```
App Reviews -> Preprocessing -> Overall Sentiment -> Aspect Extraction
            -> Aspect-Level Sentiment -> Rating Comparison -> Insights -> Visualization
```

## Project layout

```
absa-mobile-reviews/
├── data/
│   ├── raw_reviews.csv            # 500 reviews collected from Google Play (Swiggy)
│   └── clean_reviews.csv          # 289 preprocessed reviews (deduped, cleaned)
├── src/
│   ├── collect_reviews.py         # stage 1: dataset collection (google-play-scraper)
│   ├── preprocess.py              # stage 2: cleaning + dedupe, logs every step
│   ├── llm_client.py              # OpenAI-compatible client (env-var config, retries)
│   ├── prompts.py                 # prompt templates + fixed aspect taxonomy
│   ├── analyze_reviews.py         # stages 3-4: batch ABSA -> structured JSON per review
│   ├── insights.py                # stage 5: aggregation, feature requests, rating comparison
│   ├── visualize.py               # stage 6: charts
│   └── challenge_review.py        # challenge task (2 marks)
├── results/
│   ├── reviews_results.json       # per-review output (sentiment, aspects, evidence, topics, confidence)
│   ├── insights.json              # consolidated insights + mismatch analysis
│   ├── challenge_result.json      # challenge task output
│   ├── preprocessing_log.json     # counts at every preprocessing step
│   └── cache.json                 # resumable LLM response cache (keyed by review hash)
├── report/
│   ├── charts/*.png
│   └── FINAL_REPORT.md
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

Requires **Python 3.14** (tested on 3.14.4).

```bash
python3.14 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env               # then edit if your server differs
```

Environment variables (never hardcode keys):

| Variable      | Default                      | Meaning                                |
|---------------|------------------------------|----------------------------------------|
| `LLM_BASE_URL`| `http://localhost:8000/v1`   | OpenAI-compatible server base URL      |
| `LLM_API_KEY` | `local`                      | API key (local servers ignore it)      |
| `LLM_MODEL`   | first model served           | Model id override                      |

## Run

```bash
# 1. dataset (optional - data/*.csv are already included)
python src/collect_reviews.py --app in.swiggy.android --count 500

# 2. preprocessing
python src/preprocess.py

# 3. LLM analysis (cached + resumable; ~4 s/review on first run)
python src/analyze_reviews.py
#    after fixing an LLM endpoint, retry only previously failed reviews:
python src/analyze_reviews.py --retry-errors

# 4. insights, charts, challenge task
python src/insights.py
python src/visualize.py
python src/challenge_review.py
```

## Running in a different environment (AWS, virtual lab, another machine)

The project is fully portable - no absolute paths, no machine-specific state. What changes:

1. **Recreate the virtualenv** (never copy `.venv` between machines):
   `python3.14 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
   (Python 3.10+ works; tested on 3.14.)
2. **Point `.env` at an LLM server.** `http://localhost:8000/v1` only exists where your
   local server runs. Any OpenAI-compatible endpoint works - set `LLM_BASE_URL` and
   `LLM_API_KEY` (e.g. vLLM/Ollama/llama.cpp on a GPU instance, or a cloud API).
   No code changes needed.
3. **Offline / no-LLM option:** copy `results/` along with the project. `cache.json`
   holds every LLM response, so `analyze_reviews.py` replays all 289 results with zero
   live calls - the full report can be regenerated anywhere without any LLM at all.
   (Use `--no-cache` when you want fresh live calls instead.)
4. `collect_reviews.py` is the only stage needing internet (Google Play); the dataset
   CSVs are bundled, so skip it on restricted networks.
5. Matplotlib uses the headless `Agg` backend - charts render fine on servers without
   a display.

## Notes on methodology

- **Dataset**: 500 English-language Swiggy reviews collected from the Google Play Store
  (requirement was >= 100); after cleaning/dedup **289 unique reviews** remain.
  Raw and clean CSVs are bundled so the pipeline runs without network access.
- **Aspect taxonomy** (fixed): User Interface, Performance, Features, Ease of Use,
  Reliability, Privacy, Customer Support, Other. An aspect is labelled **only when the
  review contains evidence**, and every label carries a verbatim evidence quote -
  no forced labels.
- **Ratings vs text**: star ratings are compared with text-derived sentiment to flag
  mismatches, but are explicitly **not treated as ground truth**; the LLM never sees
  the rating.
- **Robustness**: temperature 0, JSON-schema validation with one corrective retry,
  exponential-backoff retries, and an on-disk cache make runs cheap and resumable.