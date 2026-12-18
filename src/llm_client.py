"""Minimal OpenAI-compatible chat client for the local LLM server.

All configuration comes from environment variables (optionally a .env file
in the project root). Keys/URLs are NEVER hardcoded in source.

Environment variables:
  LLM_BASE_URL  OpenAI-compatible base URL  (default: http://localhost:8000/v1)
  LLM_API_KEY   API key                     (default: "local"; ignored by local servers)
  LLM_MODEL     model id                    (default: first model served by the server)
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1").rstrip("/")
API_KEY = os.environ.get("LLM_API_KEY", "local")

_MODEL_CACHE: str | None = None


def get_model() -> str:
    """Resolve the model id: env var first, else the first model the server serves."""
    global _MODEL_CACHE
    if _MODEL_CACHE:
        return _MODEL_CACHE
    env_model = os.environ.get("LLM_MODEL")
    if env_model:
        _MODEL_CACHE = env_model
        return _MODEL_CACHE
    r = requests.get(f"{BASE_URL}/models", timeout=15)
    r.raise_for_status()
    _MODEL_CACHE = r.json()["data"][0]["id"]
    return _MODEL_CACHE


def chat(messages, temperature: float = 0.0, max_tokens: int = 1200,
         retries: int = 3, timeout: int = 180) -> str:
    """One chat completion; retries with exponential backoff on failures."""
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": get_model(),
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.post(f"{BASE_URL}/chat/completions", json=payload,
                              headers=headers, timeout=timeout)
            if r.status_code >= 500:
                raise RuntimeError(f"server error {r.status_code}: {r.text[:200]}")
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception as e:  # noqa: BLE001 - retry any transport/server failure
            last_err = e
            if attempt < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"LLM request failed after {retries} attempts: {last_err}")