"""Pool of free-tier Gemini models.

Free-tier quotas are per model and small (e.g. 20 requests/day), and some models are often overloaded (503).
The pool rotates through models: a model that hits its daily quota is skipped for the rest of the process,
an overloaded model is retried briefly and then the next model is used.
"""

import os
import re
import threading
import time
from collections import Counter

DEFAULT_MODELS = (
    "gemini-3-flash-preview,gemini-4-hydrogen,gemini-3.7-flash,gemini-3.8-flash,gemini-flash-latest,"
    "gemini-3.6-flash,gemini-3.5-flash,gemini-3.5-flash-lite,gemini-flash-lite-latest,gemini-3.1-flash-lite"
)
TRANSIENT_STATUS = {500, 502, 503, 504}

_lock = threading.Lock()
_exhausted: set[str] = set()
usage: Counter = Counter()


class AllModelsExhausted(RuntimeError):
    pass


def model_pool() -> list[str]:
    raw = os.getenv("GEMINI_MODELS") or DEFAULT_MODELS
    return [m.strip() for m in raw.split(",") if m.strip()]


def available_models() -> list[str]:
    with _lock:
        return [m for m in model_pool() if m not in _exhausted]


def mark_exhausted(model: str, reason: str = "") -> None:
    with _lock:
        if model not in _exhausted:
            _exhausted.add(model)
            print(f"[pool] {model} exhausted for today {reason}".rstrip(), flush=True)


def record_use(model: str) -> None:
    with _lock:
        usage[model] += 1


def _error_details(error: Exception) -> tuple[int | None, str]:
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    text = str(error)
    response = getattr(error, "response", None)
    if response is not None:
        try:
            text += " " + response.text
        except Exception:
            pass
    return (status if isinstance(status, int) else None), text


def classify_error(error: Exception) -> str:
    """Returns 'daily' (quota exhausted for the day), 'rate' (per-minute limit), 'transient' or 'fatal'."""
    status, text = _error_details(error)
    low = text.lower()
    if status == 429 or "resource_exhausted" in low:
        return "daily" if ("per day" in low or "perday" in low) else "rate"
    if status == 404:
        return "daily"  # model not available for this key: skip it like an exhausted one
    if status in TRANSIENT_STATUS:
        return "transient"
    name = type(error).__name__.lower()
    if any(s in name + low for s in ("timeout", "timed out", "overloaded", "unavailable", "connection")):
        return "transient"
    return "fatal"


def call_with_pool(fn, attempts_per_model: int = 2):
    """Calls fn(model_id) rotating through the pool until one succeeds."""
    last_error: Exception | None = None
    for model in available_models():
        for attempt in range(attempts_per_model):
            try:
                result = fn(model)
                record_use(model)
                return result
            except Exception as e:
                kind = classify_error(e)
                if kind == "fatal":
                    raise
                last_error = e
                if kind == "daily":
                    mark_exhausted(model)
                    break
                if attempt + 1 < attempts_per_model:
                    wait = 30 if kind == "rate" else 10 * (attempt + 1)
                    print(f"[pool] {model}: {kind} error, retrying in {wait}s", flush=True)
                    time.sleep(wait)
        else:
            print(f"[pool] {model}: still failing, switching model", flush=True)
    raise AllModelsExhausted(f"No Gemini model available right now (last error: {last_error})")
