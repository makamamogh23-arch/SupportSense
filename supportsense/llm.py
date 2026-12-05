"""Minimal client for Groq's OpenAI-compatible chat API.

The API key is read from the GROQ_API_KEY environment variable or the project's .env.
It is never logged or printed.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class DailyLimitReached(RuntimeError):
    """Free-tier quota is used up for now; re-run later and the job resumes."""


def _api_key() -> str:
    key = os.environ.get("GROQ_API_KEY")
    if not key and ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            if line.startswith("GROQ_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise RuntimeError("GROQ_API_KEY not set (environment or .env)")
    return key


def _seconds(value: str | None) -> float:
    """Parse Groq reset values like '7.66s', '1m26.4s', '2h3m'."""
    if not value:
        return 0.0
    total, num = 0.0, ""
    for ch in value:
        if ch.isdigit() or ch == ".":
            num += ch
            continue
        unit = {"h": 3600, "m": 60, "s": 1}.get(ch)
        if unit and num:
            total += float(num) * unit
        num = ""
    return total + (float(num) if num else 0.0)


def chat_json(
    model: str,
    system: str,
    user: str,
    *,
    reasoning_effort: str | None = "low",
    max_tokens: int = 2048,
    max_wait_s: float = 1800.0,
    retries: int = 200,
) -> dict:
    """One chat call at temperature 0 that must return a JSON object."""
    import httpx

    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
        body["include_reasoning"] = False
    headers = {"Authorization": f"Bearer {_api_key()}"}

    for attempt in range(retries):
        resp = httpx.post(GROQ_URL, json=body, headers=headers, timeout=120)
        if resp.status_code == 429:
            wait = _seconds(resp.headers.get("retry-after")) or _seconds(
                resp.headers.get("x-ratelimit-reset-tokens")
            )
            try:
                reason = resp.json()["error"]["message"]
            except (ValueError, KeyError, TypeError):
                reason = resp.text[:200]
            reason = re.sub(r"org_[A-Za-z0-9]+", "org_…", reason)  # never log account ids
            print(f"{time.strftime('%H:%M:%S')} 429, waiting {wait:.0f}s: {reason}", flush=True)
            if wait > max_wait_s:
                raise DailyLimitReached(f"rate limit resets in {wait:.0f}s")
            time.sleep(max(wait, 2.0) + 0.5)
            continue
        if resp.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        if resp.status_code == 400 and "json_validate_failed" in resp.text:
            time.sleep(1)
            continue
        resp.raise_for_status()
        data = resp.json()
        if os.environ.get("SUPPORTSENSE_LOG_USAGE"):
            u = data.get("usage", {})
            print(f"usage prompt={u.get('prompt_tokens')} completion={u.get('completion_tokens')}", flush=True)
        content = data["choices"][0]["message"]["content"]
        return json.loads(content)
    raise RuntimeError(f"Groq call failed after {retries} attempts")
