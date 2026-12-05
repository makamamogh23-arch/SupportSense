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


LABEL_SCHEMA = {
    "type": "object",
    "properties": {
        "labels": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "i": {"type": "integer"},
                    "sentiment": {"type": "string", "enum": ["negative", "neutral", "positive"]},
                    "escalation": {"type": "integer", "enum": [0, 1]},
                },
                "required": ["i", "sentiment", "escalation"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["labels"],
    "additionalProperties": False,
}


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


def _load_env_key(name: str) -> None:
    """Copy a key from .env into the environment if it is not already set."""
    if os.environ.get(name) or not ENV_FILE.exists():
        return
    for line in ENV_FILE.read_text().splitlines():
        if line.startswith(f"{name}="):
            os.environ[name] = line.split("=", 1)[1].strip().strip('"').strip("'")


_claude_client = None


def chat_json_claude(
    model: str,
    system: str,
    user: str,
    *,
    reasoning_effort: str | None = "low",
    max_tokens: int = 8000,
) -> dict:
    """One Claude call whose reply is constrained to LABEL_SCHEMA (structured outputs).

    `reasoning_effort` maps to output_config.effort. The key comes from ANTHROPIC_API_KEY
    in the environment or .env and is never logged.
    """
    import anthropic

    global _claude_client
    if _claude_client is None:
        _load_env_key("ANTHROPIC_API_KEY")
        _claude_client = anthropic.Anthropic(max_retries=8)

    output_config: dict = {"format": {"type": "json_schema", "schema": LABEL_SCHEMA}}
    if reasoning_effort:
        output_config["effort"] = reasoning_effort
    try:
        response = _claude_client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config=output_config,
        )
    except anthropic.RateLimitError as exc:
        raise DailyLimitReached(f"Anthropic rate limit: {exc.message}") from exc

    if os.environ.get("SUPPORTSENSE_LOG_USAGE"):
        u = response.usage
        print(f"usage prompt={u.input_tokens} completion={u.output_tokens}", flush=True)
    if response.stop_reason != "end_turn":
        print(f"stop_reason={response.stop_reason}; batch skipped", flush=True)
        return {"labels": []}
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)
