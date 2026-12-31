"""Prompt construction for the operators."""

import re

ROLE = ("You are an expert software engineer and researcher. You improve a program against a "
        "measurable metric (higher is better).")
FORMAT = ("Reply with a short plan (3 to 6 sentences) followed by ONE complete Python code block "
          "containing the entire new solution.py. Do not use the network.")


def _short_history(nodes: list[dict], max_nodes: int = 8) -> str:
    if not nodes:
        return "(none yet)"
    # Show the best few and the most recent few.
    good = [n for n in nodes if not n["is_bug"] and n["metric"] is not None]
    good_sorted = sorted(good, key=lambda n: -n["metric"])[:4]
    recent = nodes[-4:]
    seen = set()
    show = []
    for n in good_sorted + recent:
        if n["id"] in seen:
            continue
        seen.add(n["id"])
        show.append(n)
    show = show[:max_nodes]
    parts = []
    for n in show:
        res = "BUG" if n["is_bug"] else f"metric={n['metric']}"
        plan = (n.get("plan") or "").strip()[:400]
        summary = (n.get("summary") or "").strip()[:300]
        parts.append(f"## Attempt {n['id']} ({n['op']}) -> {res}\n"
                     f"Plan: {plan}\nSummary: {summary}")
    return "\n\n".join(parts)


def _best_code_snippet(nodes: list[dict], max_chars: int = 6000) -> str:
    good = [n for n in nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
    if not good:
        return ""
    best = max(good, key=lambda n: n["metric"])
    code = best["code"]
    if len(code) > max_chars:
        code = code[:max_chars] + "\n# ... (truncated)\n"
    return f"# Current best (attempt {best['id']}, metric={best['metric']}):\n```python\n{code}\n```"


def draft_prompt(task_md: str, starter: str, nodes: list[dict]) -> str:
    history = _short_history(nodes)
    best = _best_code_snippet(nodes)
    extra = (f"\n\n# Best code so far\n{best}" if best else "")
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Existing code (solution.py)\n```python\n{starter}\n"
            f"```\n\n# Previous attempts (compact)\n{history}{extra}\n\n# Instructions\n"
            f"Propose a NEW solution exploring a DIFFERENT approach from previous attempts. "
            f"Aim for robustness and a strong metric.\n{FORMAT}")


def improve_prompt(task_md: str, node: dict, nodes: list[dict]) -> str:
    history = _short_history(nodes)
    code = node['code']
    if len(code) > 8000:
        code = code[:8000] + "\n# ... (truncated)\n"
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Previous attempts (compact)\n{history}\n\n"
            f"# Attempt to improve: {node['id']} (metric={node['metric']})\n```python\n{code}\n```\n\n"
            f"# Instructions\nMake ONE specific, well-motivated change that is likely to increase "
            f"the metric. Avoid changes that risk timeouts or crashes. Keep what works.\n{FORMAT}")


def debug_prompt(task_md: str, node: dict) -> str:
    code = node['code']
    if len(code) > 8000:
        code = code[:8000] + "\n# ... (truncated)\n"
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Buggy solution\n```python\n{code}\n```\n\n"
            f"# Execution output (tail)\n{node['output'][-3000:]}\n\n"
            f"# Instructions\nFix the bug. Keep the approach but make it run correctly within the "
            f"time limit. Output the full corrected solution.py.\n{FORMAT}")


def extract_code(reply: str):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", reply, re.S)
    plan = reply.split("```")[0].strip()[:1500]
    return plan, (max(blocks, key=len).strip() + "\n") if blocks else None
