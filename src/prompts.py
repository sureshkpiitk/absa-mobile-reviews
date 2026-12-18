"""Prompt templates for the ABSA pipeline (Assignment PS-3).

Design notes (for the report):
- One LLM call per review: small, verifiable outputs; cheap to cache and retry.
- Temperature 0 for reproducibility.
- Fixed aspect taxonomy so downstream aggregation is deterministic.
- `evidence` must be a verbatim quote from the review -> makes any
  hallucinated aspect auditable.
- The model is explicitly told NOT to use star ratings, so the later
  rating-vs-text comparison stays an honest independent signal.
"""

ASPECTS = [
    "User Interface",
    "Performance",
    "Features",
    "Ease of Use",
    "Reliability",
    "Privacy",
    "Customer Support",
    "Other",
]

SYSTEM_PROMPT = f"""You are an expert sentiment analyst for mobile app reviews.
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
   usually dominate praise)."""

REVIEW_TEMPLATE = """Respond with JSON exactly in this shape:
{{
  "overall_sentiment": "Positive|Negative|Neutral",
  "aspects": [
    {{"aspect_name": "<one of the taxonomy>", "sentiment": "Positive|Negative|Neutral", "evidence": "<verbatim quote>"}}
  ],
  "key_topics": ["<topic>"],
  "confidence": <float 0.0-1.0>
}}

Review text:
\"\"\"
{review}
\"\"\""""

CHALLENGE_TEMPLATE = """Analyse this app review in depth and reply with STRICT JSON only.

{{
  "overall_sentiment": "Positive|Negative|Neutral",
  "aspects": [
    {{"aspect_name": "<one of the taxonomy>", "sentiment": "Positive|Negative|Neutral", "evidence": "<verbatim quote>"}}
  ],
  "key_topics": ["<topic>"],
  "critical_issue": {{"aspect": "<aspect name>", "description": "<what is broken>", "evidence": "<verbatim quote>", "severity": "high|medium|low"}},
  "overall_confidence": <float 0.0-1.0>,
  "explanation": "<2-3 sentences: how the mixed aspect opinions combine into the overall verdict>"
}}

Rule: the most critical issue is the one most likely to make the reviewer stop
using the app or recommend it against (severity high beats praise).

Review text:
\"\"\"
{review}
\"\"\""""


def build_review_messages(review: str):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": REVIEW_TEMPLATE.format(review=review)},
    ]


def build_challenge_messages(review: str):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": CHALLENGE_TEMPLATE.format(review=review)},
    ]