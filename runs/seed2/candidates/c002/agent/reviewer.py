"""Cheap reviewer: parse PUBLIC_SCORE from stdout; LLM only as fallback."""

import json
import re

from client import llm, BudgetExhausted

_SCORE_RE = re.compile(r"PUBLIC_SCORE\s*[:=]\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")


def _parse_score(stdout: str):
    matches = _SCORE_RE.findall(stdout or "")
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


_FALLBACK_PROMPT = """You review a candidate program's run output. Was it a bug/failure, or did it run but omit the PUBLIC_SCORE line?

# Execution output (tail)
{output}

Reply with only a JSON object: {{"is_bug": true|false, "summary": "one short sentence"}}"""


def review(task_md, code, output, exit_code=0, timed_out=False):
    score = _parse_score(output)
    if score is not None and exit_code == 0 and not timed_out:
        return {"is_bug": False, "metric": score, "summary": f"ran, PUBLIC_SCORE={score:g}"}
    if timed_out:
        return {"is_bug": True, "metric": None, "summary": "timed out"}
    if exit_code != 0:
        # Short, deterministic bug summary; no LLM call.
        tail = (output or "").splitlines()
        last = tail[-1] if tail else ""
        return {"is_bug": True, "metric": None, "summary": f"exit {exit_code}: {last[:160]}"}
    # exit 0 but no score: ambiguous; one cheap LLM call.
    try:
        reply = llm([{"role": "user", "content": _FALLBACK_PROMPT.format(output=(output or '')[-2500:])}],
                    max_tokens=200, temperature=0.0, purpose="review")
    except BudgetExhausted:
        return {"is_bug": True, "metric": None, "summary": "no PUBLIC_SCORE line; budget exhausted"}
    m = re.search(r"\{.*\}", reply, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    return {"is_bug": bool(d.get("is_bug", True)), "metric": None,
            "summary": str(d.get("summary", "no PUBLIC_SCORE"))[:200]}
