"""Reviewer: one model call over the execution output; extracts bug flag, metric and feedback."""

import json
import re

from client import llm

PROMPT = """You review the result of running a candidate solution.

# Task
{task}

# Code
```python
{code}
```

# Execution output
{output}

Respond with only a JSON object: {{"is_bug": true or false, "metric": the number printed after
PUBLIC_SCORE (or null if missing or the run failed), "summary": "one or two sentences"}}"""


def review(task_md: str, code: str, output: str) -> dict:
    reply = llm([{"role": "user", "content": PROMPT.format(task=task_md, code=code,
                                                          output=output[-4000:])}],
                max_tokens=2000, temperature=0.0, purpose="review")
    m = re.search(r"\{.*\}", reply, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    metric = d.get("metric")
    try:
        metric = float(metric) if metric is not None else None
    except (TypeError, ValueError):
        metric = None
    is_bug = bool(d.get("is_bug", metric is None)) or metric is None
    return {"is_bug": is_bug, "metric": None if is_bug else metric,
            "summary": str(d.get("summary", ""))[:500]}
