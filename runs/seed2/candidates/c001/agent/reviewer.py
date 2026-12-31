"""Reviewer: parse PUBLIC_SCORE deterministically; only use LLM for ambiguous bug diagnosis."""

import json
import re

from client import llm, BudgetExhausted

SCORE_RE = re.compile(r"PUBLIC_SCORE\s*:\s*([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)")

PROMPT = """You review the result of running a candidate solution.

# Task
{task}

# Code (truncated)
```python
{code}
```

# Execution output (tail)
{output}

Respond with only a JSON object: {{"is_bug": true or false, "summary": "one short sentence on what went wrong or what the solution does"}}"""


def _parse_score(output: str):
    matches = SCORE_RE.findall(output)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def review(task_md: str, code: str, output: str, exit_code: int = 0, timed_out: bool = False) -> dict:
    score = _parse_score(output)
    if score is not None and not timed_out and exit_code == 0:
        # Clean success: skip LLM call entirely.
        return {"is_bug": False, "metric": score, "summary": f"ran, PUBLIC_SCORE={score:.6g}"}
    # Buggy / missing score -> ask LLM for a short bug summary (useful for debug prompts).
    try:
        reply = llm([{"role": "user", "content": PROMPT.format(
            task=task_md[:2000], code=code[:2000], output=output[-3000:])}],
            max_tokens=400, temperature=0.0, purpose="review")
    except BudgetExhausted:
        return {"is_bug": True, "metric": score,
                "summary": f"no PUBLIC_SCORE (exit={exit_code}, timed_out={timed_out})"}
    m = re.search(r"\{.*\}", reply, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    summary = str(d.get("summary", ""))[:300] or f"no PUBLIC_SCORE (exit={exit_code})"
    is_bug = score is None or bool(d.get("is_bug", True))
    return {"is_bug": is_bug, "metric": None if is_bug else score, "summary": summary}
