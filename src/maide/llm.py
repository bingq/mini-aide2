"""Model calls through Databricks Model Serving (trusted side only; never inside a sandbox).

Prices are ASSUMED public list prices in USD per 1M tokens [design]; billed cost on the workspace
is not visible to us. Output tokens are taken as total - prompt, so hidden thinking tokens are
billed as output.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time

import requests

PROFILE = os.environ.get(
    "MAIDE_PROFILE",
    "DEFAULT",
)
INNER_MODEL = "databricks-gemini-3-flash"
OUTER_MODEL = "databricks-claude-opus-4-7"
PRICES = {  # (input, output) USD per 1M tokens, assumed list prices
    INNER_MODEL: (0.50, 3.00),
    OUTER_MODEL: (5.00, 25.00),
}

_cfg = None
_lock = threading.Lock()


def _headers() -> tuple[str, dict]:
    global _cfg
    with _lock:
        if _cfg is None:
            from databricks.sdk.core import Config

            _cfg = Config(profile=PROFILE)
        return _cfg.host, _cfg.authenticate()


def text_of(content) -> str:
    """Gemini returns a list of parts; Claude a string."""
    if isinstance(content, str):
        s = content.strip()
        if s.startswith("[{") and '"type"' in s:
            try:
                content = json.loads(s)
            except json.JSONDecodeError:
                return content
        else:
            return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content or "")


def cost_of(model: str, usage: dict) -> float:
    pin, pout = PRICES[model]
    p = usage.get("prompt_tokens", 0) or 0
    t = usage.get("total_tokens", 0) or 0
    out = max(t - p, usage.get("completion_tokens", 0) or 0)
    return (p * pin + out * pout) / 1e6


def chat(model: str, messages: list[dict], max_tokens: int = 8000, temperature: float = 0.7,
         timeout: float = 300, retries: int = 6, max_rate_wait: float = 1800) -> dict:
    """Returns {text, usage, cost, seconds}. Retries transient errors `retries` times; rate limits
    (HTTP 429) are retried separately with jittered backoff for up to `max_rate_wait` seconds."""
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    last = None
    attempt, rate_n, rate_wait = 0, 0, 0.0
    while attempt < retries:
        host, h = _headers()
        t0 = time.time()
        try:
            r = requests.post(f"{host}/serving-endpoints/{model}/invocations", headers=h,
                              json=body, timeout=timeout)
            if r.status_code == 200:
                j = r.json()
                usage = j.get("usage") or {}
                return {
                    "text": text_of(j["choices"][0]["message"].get("content")),
                    "usage": usage,
                    "cost": cost_of(model, usage),
                    "seconds": round(time.time() - t0, 2),
                    "rate_wait": round(rate_wait, 1),
                }
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code == 429 or "REQUEST_LIMIT_EXCEEDED" in r.text:
                if rate_wait < max_rate_wait:
                    d = min(90.0, 5.0 * 2 ** min(rate_n, 5)) * (0.5 + random.random())
                    time.sleep(d)
                    rate_wait += d
                    rate_n += 1
                    continue
                break
            if r.status_code in (400, 401, 403, 404) and "rate" not in r.text.lower():
                if r.status_code == 401 and attempt < 2:
                    global _cfg
                    with _lock:
                        _cfg = None
                    attempt += 1
                    continue
                break
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(min(60, 5 * 2**attempt))
        attempt += 1
    raise RuntimeError(f"model call failed: {last}")
