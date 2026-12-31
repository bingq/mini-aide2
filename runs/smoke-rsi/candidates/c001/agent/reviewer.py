"""Reviewer: parse PUBLIC_SCORE from output directly when possible; LLM-review only if ambiguous."""

import json
import re

from client import llm

PROMPT = """You review the result of running a candidate solution.

# Task
{task}

# Execution output (tail)
{output}

Respond with only a JSON object: {{"is_bug": true or false, "metric": the number printed after
PUBLIC_SCORE (or null if missing or the run failed), "summary": "one short sentence"}}"""

_SCORE_RE = re.compile(r"PUBLIC_SCORE\s*[:=]\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")


def _extract_score(output: str):
    matches = _SCORE_RE.findall(output)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def _short_summary(output: str, metric, is_bug: bool) -> str:
    if is_bug:
        # Grab last non-empty stderr-ish line for a hint.
        lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
        tail = lines[-1] if lines else ""
        return f"bug/no-score: {tail[:180]}"
    return f"metric={metric}"


def review(task_md: str, code: str, output: str, exit_code: int = 0, timed_out: bool = False) -> dict:
    # Fast path: if we can parse PUBLIC_SCORE and the process exited cleanly, skip the LLM call.
    metric = _extract_score(output)
    if timed_out:
        return {"is_bug": True, "metric": None,
                "summary": "timed out"}
    if metric is not None and exit_code == 0:
        return {"is_bug": False, "metric": metric,
                "summary": _short_summary(output, metric, False)}
    if metric is not None and exit_code != 0:
        # Score printed but process failed afterwards -- still usable, but flag.
        return {"is_bug": False, "metric": metric,
                "summary": f"metric={metric} (nonzero exit {exit_code})"}
    # Fall back to an LLM review for ambiguous cases.
    try:
        reply = llm([{"role": "user", "content": PROMPT.format(task=task_md[:2000],
                                                                output=output[-3000:])}],
                    max_tokens=400, temperature=0.0, purpose="review")
    except Exception:
        return {"is_bug": True, "metric": None, "summary": "review failed"}
    m = re.search(r"\{.*\}", reply, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    val = d.get("metric")
    try:
        val = float(val) if val is not None else None
    except (TypeError, ValueError):
        val = None
    is_bug = bool(d.get("is_bug", val is None)) or val is None
    return {"is_bug": is_bug, "metric": None if is_bug else val,
            "summary": str(d.get("summary", ""))[:300]}
