# Aspect-Based Sentiment Analysis of Mobile App Reviews Using LLMs

**BITS WILP - NLP Applications (S1-26_AIMLCZG519) - Assignment 1, PS-3**

## 1. Problem & Approach

Overall star ratings do not reveal *which* app features users appreciate or dislike. This project builds an LLM-based system that performs aspect-based sentiment analysis (ABSA) on Google Play Store reviews of the **Swiggy** app (`in.swiggy.android`): overall sentiment, aspect-level sentiment with verbatim evidence, recurring themes, rating-vs-text mismatch flagging, and prioritized improvement recommendations.

Pipeline: `App Reviews -> Preprocessing -> Overall Sentiment -> Aspect Extraction -> Aspect-Level Sentiment -> Rating Comparison -> Insight Generation -> Visualization`

**LLM**: OpenAI-compatible server (`Qwen4-35B-A3B-oQ4e-mtp` at `http://localhost:8000/v1`), temperature 0, configured exclusively via environment variables (no hardcoded keys).


## 2. Dataset & Preprocessing

- Collected **500** English-language Swiggy reviews from the Google Play Store (`google-play-scraper`, bundled as `data/raw_reviews.csv` so the pipeline runs offline).
- Requirement was >= 100 reviews; after cleaning **289 unique reviews** remain (`data/clean_reviews.csv`).

Preprocessing steps (full log in `results/preprocessing_log.json`):

| Step | Rows remaining | Removed |
|---|---|---|
| Raw collected | 500 | - |
| Drop missing/empty text | 500 | 0 |
| Text cleaning (URLs, mentions, HTML entities, control chars, spelling map) | 500 | 0 |
| Min length >= 3 chars | 474 | 26 |
| Exact duplicates | 315 | 159 |
| Near-duplicates (case/punctuation-insensitive) | 289 | 26 |

Clean-set rating distribution: 1*=133, 2*=7, 3*=5, 4*=17, 5*=127.

Decisions: emoji kept (sentiment signal); spelling handled by a small fix map plus explicit LLM tolerance for typos/Hinglish; usernames are never passed to the LLM.


## 3. LLM Integration & Prompt Design

One call per review (small, verifiable, cacheable outputs). The system prompt fixes the aspect taxonomy, demands **verbatim evidence quotes**, forbids forcing aspects that are not mentioned, and explicitly tells the model it will **not** see the star rating - keeping the rating comparison an independent signal. Every response is JSON-schema validated (allowed aspect names, sentiment vocabulary, evidence non-empty, confidence in [0,1]) with one corrective retry; results are cached on disk keyed by review hash, making runs resumable.

<details><summary>System prompt (click to expand)</summary>

```text
You are an expert sentiment analyst for mobile app reviews.
Analyse ONE app review and reply with STRICT JSON only - no markdown fences, no commentary.

Aspect taxonomy (use these exact names, nothing else):
- User Interface
- Performance
- Features
- Ease of Use
- Reliability
- Privacy
- Customer Support
- Other (only when a clearly app-related topic fits none of the above)

Rules:
1. "overall_sentiment" is the sentiment of the review as a whole: Positive, Negative or Neutral.
2. "aspects": include ONLY aspects the review actually gives evidence about.
   Never force or invent an aspect. For each aspect provide:
   - "sentiment": Positive, Negative or Neutral
   - "evidence": a short VERBATIM quote from the review supporting that label
3. "key_topics": 1-4 short tags (e.g. "delivery delay", "refund", "crash", "offers").
4. "confidence": float 0.0-1.0 for the overall sentiment decision.
5. Reviews too short or ambiguous to judge (e.g. "ok", "akhu"):
   overall_sentiment "Neutral", confidence <= 0.3, aspects [].
6. Be tolerant of spelling mistakes and Hinglish (Hindi-English mix).
7. Judge only from the text - you are NOT given the star rating; do not guess it.
8. A review can praise some aspects and criticise others; overall_sentiment
   reflects the dominant or culminating impression (unresolved serious problems
   usually dominate praise).
```

User template:

```text
Respond with JSON exactly in this shape:
{{
  "overall_sentiment": "Positive|Negative|Neutral",
  "aspects": [
    {{"aspect_name": "<one of the taxonomy>", "sentiment": "Positive|Negative|Neutral", "evidence": "<verbatim quote>"}}
  ],
  "key_topics": ["<topic>"],
  "confidence": <float 0.0-1.0>
}}

Review text:
"""
{review}
"""
```
</details>


## 4. Results

Analyzed **289** reviews (0 LLM errors).

### 4.1 Overall sentiment

| Sentiment | Count | Share |
|---|---|---|
| Positive | 116 | 40.1% |
| Negative | 134 | 46.4% |
| Neutral | 39 | 13.5% |

![Overall sentiment](charts/overall_sentiment.png)

### 4.2 Aspect-level sentiment

| Aspect | Mentioned | Positive | Negative | Neutral | Net |
|---|---|---|---|---|---|
| Other | 126 | 22 | 104 | 0 | -82 |
| Customer Support | 63 | 2 | 61 | 0 | -59 |
| Features | 39 | 16 | 23 | 0 | -7 |
| Reliability | 23 | 0 | 23 | 0 | -23 |
| User Interface | 7 | 5 | 2 | 0 | +3 |
| Ease of Use | 7 | 4 | 3 | 0 | +1 |
| Performance | 6 | 6 | 0 | 0 | +6 |
| Privacy | 1 | 0 | 1 | 0 | -1 |

![Aspect sentiment](charts/aspect_sentiment.png)

**Strengths** (positive net): Performance, User Interface, Ease of Use

**Weaknesses** (negative net): Other, Customer Support, Features, Reliability, Privacy


## 5. Demonstration Reviews (prompts -> responses)

The full prompt for each review is the system prompt + template above with the review substituted; the model's raw JSON response is shown per review.

### Demo Detailed negative review (multiple aspects)

- **review_id**: `e9f61614-2dae-419f-aff1-321e5260a20d` | **star rating**: 1★ | **date**: 2026-12-17
- **review text**: "Tons of unnecessary extra charges. "Late night fees", "Small cart fees". Why am I paying a fees for having less items on my list or ordering late night? What's the point of the app if I have to pay for it to be convenient? And tell me why is something always wrong with Instamart when I'm trying to order? Either it doesn't accept COD or the offers I HAVE are not available. Fix your goddamn app"

```json
{
  "overall_sentiment": "Negative",
  "aspects": [
    {
      "aspect_name": "Other",
      "sentiment": "Negative",
      "evidence": "Tons of unnecessary extra charges. \"Late night fees\", \"Small cart fees\""
    },
    {
      "aspect_name": "Reliability",
      "sentiment": "Negative",
      "evidence": "And tell me why is something always wrong with Instamart when I'm trying to order?"
    },
    {
      "aspect_name": "Features",
      "sentiment": "Negative",
      "evidence": "Either it doesn't accept COD or the offers I HAVE are not available"
    }
  ],
  "key_topics": [
    "extra charges",
    "fees",
    "COD not accepted",
    "offers not working"
  ],
  "confidence": 0.95
}
```

### Demo Positive review with aspect evidence

- **review_id**: `825bf79b-2271-45cb-99ce-163127a604f8` | **star rating**: 5★ | **date**: 2026-12-17
- **review text**: "awesome app delivery in village that good point"

```json
{
  "overall_sentiment": "Positive",
  "aspects": [
    {
      "aspect_name": "Features",
      "sentiment": "Positive",
      "evidence": "delivery in village that good point"
    }
  ],
  "key_topics": [
    "village delivery",
    "service coverage",
    "general praise"
  ],
  "confidence": 0.85
}
```

### Demo Ambiguous / low-confidence review

- **review_id**: `1aaf62f6-bb1e-4c5a-a9cc-86aa654ce309` | **star rating**: 5★ | **date**: 2026-12-17
- **review text**: "akhu"

```json
{
  "overall_sentiment": "Neutral",
  "aspects": [],
  "key_topics": [
    "unclear",
    "no clear topic"
  ],
  "confidence": 0.1
}
```

### Demo Rating-text mismatch (5 stars, negative text)

- **review_id**: `971dcec6-0c16-4795-b82a-ad3d92bb97a9` | **star rating**: 5★ | **date**: 2026-12-16
- **review text**: "fast Karo delevery"

```json
{
  "overall_sentiment": "Negative",
  "aspects": [
    {
      "aspect_name": "Other",
      "sentiment": "Negative",
      "evidence": "fast Karo delevery"
    }
  ],
  "key_topics": [
    "slow delivery",
    "delivery speed"
  ],
  "confidence": 0.6
}
```

### Demo Feature request

- **review_id**: `61c43ec7-6e41-4594-bbdd-e2735b966117` | **star rating**: 1★ | **date**: 2026-12-17
- **review text**: "Worst experience with Swiggy! I haven't even received or eaten the food, so why should I pay a cancellation fee of ₹230? I cancelled the order, and now you're forcing me to pay a penalty on my next order. This is completely unfair and unacceptable. I request you to remove this cancellation charge immediately. Please explain why I'm being charged for an order I never received. Very disappointing service!"

```json
{
  "overall_sentiment": "Negative",
  "aspects": [
    {
      "aspect_name": "Other",
      "sentiment": "Negative",
      "evidence": "why should I pay a cancellation fee of ₹230?"
    },
    {
      "aspect_name": "Other",
      "sentiment": "Negative",
      "evidence": "now you're forcing me to pay a penalty on my next order"
    },
    {
      "aspect_name": "Reliability",
      "sentiment": "Negative",
      "evidence": "I haven't even received or eaten the food"
    },
    {
      "aspect_name": "Customer Support",
      "sentiment": "Negative",
      "evidence": "Please explain why I'm being charged for an order I never received."
    }
  ],
  "key_topics": [
    "cancellation fee",
    "order not received",
    "unfair penalty",
    "refund request"
  ],
  "confidence": 0.95
}
```


## 6. Insights

### 6.1 Recurring themes (top key topics)

| Topic | Mentions |
|---|---|
| general praise | 75 |
| delivery delay | 17 |
| food quality | 12 |
| order cancellation | 11 |
| unclear | 10 |
| delivery | 9 |
| customer support | 9 |
| offers | 8 |
| late delivery | 8 |
| order not delivered | 7 |

![Top topics](charts/top_topics.png)

### 6.2 Feature requests (7 reviews)

- `61c43ec7-6e41-4594-bbdd-e2735b966117` (1*): "Worst experience with Swiggy! I haven't even received or eaten the food, so why should I pay a cancellation fee of ₹230? I cancelled the order, and now you're forcing me to pay a penalty on my next order. This is complet"
- `f6ae4d8f-623f-48c2-8abb-c4c08306fa35` (1*): "one day I am add a burger 🍔 on my card it's cost is 9 ruppee but when I am paying so the amount increege 89 rupee very bad aap"
- `889b710b-e416-4a5f-bb30-10d4f96e8187` (1*): "I placed an order on Swiggy and completed the online payment successfully. However, the delivery person took my order and left without delivering it to me. My payment has already been deducted, but I haven't received my "
- `025f9f90-9cbc-40c0-ad5f-96675af731d9` (1*): "most orders are delivered delayed!. Swiggys delivery system is verry poor. it's feel disgusting that a order is delivered around one hour! bad experience and they have adding no improvement at all."
- `41629bc9-3da1-4f5e-808a-6fc2e2ab5e87` (1*): "I am trying to upload photos as proof, but the Swiggy app keeps showing an error. Please help me resolve this issue. My complaint is regarding the inadequate portion size of the Chicken Biryani. Kindly review my complain"

### 6.3 Usability issues (3 reviews)

- `8043dfad-6004-473a-8c59-46d71e1f2795` (1*): "This is one of the most frustrating issues I've experienced in a food delivery app. When I'm searching for something like shawarma, I need to scroll through the restaurant list from top to bottom to compare ratings, pric"
- `6795dcf5-60c2-4280-adbf-3e2c75d713e5` (2*): "In the world of AI, it is very disheartening to see that Swiggy is relying on text based search. It leads to consistent confusion and repeatedly get lost in exploring through the search results."
- `14d9bfcb-cf77-467e-b48b-660acf4c7af2` (1*): "Just uninstalled Swiggy after using it since launch,Swiggy POP was a life saver back then.But now it seems like outright scamming.In past 30 days,5-6 times my order gets picked up,drivers either don't move or magically t"

## 7. Rating vs Text-Derived Sentiment

> Star ratings are compared with text sentiment **but never treated as ground truth**; the LLM never sees the rating.

- Mismatches: **48** of 289 reviews (16.6%)

| Stars | Text says Positive | Text says Neutral | Text says Negative |
|---|---|---|---|
| 1* | 0 | 8 | 125 |
| 2* | 1 | 1 | 5 |
| 3* | 4 | 0 | 1 |
| 4* | 14 | 3 | 0 |
| 5* | 97 | 27 | 3 |

![Rating vs text](charts/rating_vs_text.png)

Notable mismatches:

- `1aaf62f6-bb1e-4c5a-a9cc-86aa654ce309`: rated **5*** (expected Positive) but text is **Neutral** (confidence 0.1) - "akhu"
- `21440b40-648f-41b5-a5d3-54a830dd4d99`: rated **1*** (expected Negative) but text is **Neutral** (confidence 0.2) - "irrespectable person"
- `5cc5ef06-79b8-4578-b5f4-17fac7a793d3`: rated **5*** (expected Positive) but text is **Neutral** (confidence 0.1) - "not"
- `b25903c6-fb2a-4b89-927f-df96a7c959e7`: rated **2*** (expected Negative) but text is **Neutral** (confidence 0.25) - "no orders"

## 8. Prioritized Recommendations

| Priority | Aspect | Negative mentions | Action |
|---|---|---|---|
| P1 | Other | 104 | Service-level feedback (fees, delivery, refunds) - route to operations rather than the app team |
| P2 | Customer Support | 61 | Review refund/complaint-resolution workflows and response quality |
| P3 | Features | 23 | Fix COD acceptance, offer availability and cancellation-fee policies |
| P4 | Reliability | 23 | Fix crashes, order failures and Instamart availability errors |
| P5 | Privacy | 1 | Review data-handling complaints |

## 9. Challenge Task

> "The new design is attractive and navigation is much easier. Search is still slow, and the app freezes when I upload photos. I like the new sharing options, but I cannot recommend the app until the crashes are fixed."

### 9.1 Structured JSON output (LLM, validated)

```json
{
  "overall_sentiment": "Negative",
  "aspects": [
    {
      "aspect_name": "User Interface",
      "sentiment": "Positive",
      "evidence": "The new design is attractive"
    },
    {
      "aspect_name": "Ease of Use",
      "sentiment": "Positive",
      "evidence": "navigation is much easier"
    },
    {
      "aspect_name": "Features",
      "sentiment": "Positive",
      "evidence": "I like the new sharing options"
    },
    {
      "aspect_name": "Performance",
      "sentiment": "Negative",
      "evidence": "Search is still slow, and the app freezes when I upload photos"
    },
    {
      "aspect_name": "Reliability",
      "sentiment": "Negative",
      "evidence": "I cannot recommend the app until the crashes are fixed"
    }
  ],
  "key_topics": [
    "app crashes",
    "slow search",
    "photo upload freeze",
    "new design"
  ],
  "critical_issue": {
    "aspect": "Reliability",
    "description": "The app crashes and freezes, notably during photo uploads, which the reviewer says blocks any recommendation of the app.",
    "evidence": "I cannot recommend the app until the crashes are fixed",
    "severity": "high"
  },
  "overall_confidence": 0.88,
  "explanation": "The reviewer clearly praises the redesign, easier navigation and new sharing options, but pairs each compliment with unresolved performance and stability problems. The closing statement that they cannot recommend the app until crashes are fixed makes the reliability failures the dominant, culminating impression, so the overall verdict is negative despite the positive design feedback."
}
```

### 9.2 Justification

The review mixes praise and complaint across five aspects:

- **User Interface (Positive)** - "The new design is attractive"
- **Ease of Use (Positive)** - "navigation is much easier"
- **Features (Positive)** - "I like the new sharing options"
- **Performance (Negative)** - "Search is still slow, and the app freezes when I upload photos"
- **Reliability (Negative)** - crashes referenced in "until the crashes are fixed"

**Overall sentiment: Negative.** Three of five aspects are positive, but the reviewer's culminating statement - "I cannot recommend the app until the crashes are fixed" - makes stability the deciding factor. Unresolved reliability failures veto recommendations: praise for design/features is contingent on the app not crashing, so mixed opinions do not average out to neutral; the most severe unresolved issue dominates.

**Most critical issue: Reliability - the app freezes/crashes during photo upload** (severity: high). It is the only issue the reviewer explicitly ties to their willingness to recommend the app, so it is the first thing developers should fix; search latency (Performance) is the secondary priority.


## 10. Discussion, Errors & Limitations

- **Mixed opinions**: 2 reviews praise some aspects and criticise others; the prompt rule "unresolved serious problems dominate praise" keeps their overall labels consistent with the challenge-task logic.
- **Aspect-extraction behaviour**: 5 reviews longer than 8 words produced no aspect labels - these are mostly delivery/restaurant complaints about the *service* rather than the *app*, which the fixed app-aspect taxonomy cannot express (they fall to "Other" or are correctly left unlabeled). Forcing aspects here would hurt precision.
- **Hallucination control**: every aspect label carries a verbatim evidence quote, so any fabricated aspect is auditable; the evidence field is the main guard against it.
- **Deduplication bias**: 42% of raw reviews were duplicates/near-duplicates (typical app-store spam like bare "good"); the clean set may under-represent repetitive but genuine sentiment.
- **No gold labels**: correctness is judged by evidence quality and consistency, not accuracy against human annotations; ratings were deliberately excluded from the prompt to avoid label leakage.
- **Language**: Hinglish and typos are handled by prompt tolerance, but very short codeswitched reviews (e.g. "akhu") are correctly surfaced as Neutral with low confidence rather than guessed.
- **Single app**: conclusions apply to Swiggy; the pipeline is app-agnostic (change `--app`).