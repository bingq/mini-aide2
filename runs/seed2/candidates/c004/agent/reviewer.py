"""Reviewer: parse PUBLIC_SCORE deterministically; fall back to one LLM call only if needed."""

import json
import re

from client import llm, BudgetExhausted

_SCORE_RE = re.compile(r"PUBLIC_SCORE\s*[:=]\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")


def parse_public_score(output: str):
    scores = _SCORE_RE.findall(output)
    if not scores:
        return None
    try:
        return float(scores[-1])
    except ValueError:
        return None


PROMPT = """You review the result of running a candidate solution.

# Task
{task}

# Execution output (tail)
{output}

Respond with only a JSON object: {{"is_bug": true or false, "metric": the number printed after
PUBLIC_SCORE (or null if missing or the run failed), "summary": "one short sentence"}}"""


def review(task_md: str, code: str, output: str, exit_code: int = 0, timed_out: bool = False) -> dict:
    # Deterministic path: if we have a parseable score and no failure, trust it.
    score = parse_public_score(output)
    if score is not None and exit_code == 0 and not timed_out:
        return {"is_bug": False, "metric": score, "summary": f"PUBLIC_SCORE={score}"}
    if timed_out:
        return {"is_bug": True, "metric": None, "summary": "execution timed out"}
    if exit_code != 0 and score is None:
        # cheap summary without LLM
        tail = output[-400:].replace("\n", " ")
        return {"is_bug": True, "metric": None, "summary": f"exit {exit_code}: {tail}"}
    # Ambiguous: one LLM call fallback.
    try:
        reply = llm([{"role": "user", "content": PROMPT.format(task=task_md, output=output[-3000:])}],
                    max_tokens=400, temperature=0.0, purpose="review")
    except BudgetExhausted:
        return {"is_bug": score is None, "metric": score, "summary": ""}
    m = re.search(r"\{.*\}", reply, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    metric = d.get("metric", score)
    try:
        metric = float(metric) if metric is not None else None
    except (TypeError, ValueError):
        metric = score
    is_bug = bool(d.get("is_bug", metric is None)) or metric is None
    return {"is_bug": is_bug, "metric": None if is_bug else metric,
            "summary": str(d.get("summary", ""))[:300]}
