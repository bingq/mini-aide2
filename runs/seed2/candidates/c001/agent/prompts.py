"""Prompt construction for the operators. Compact history to save tokens."""

import re

ROLE = ("You are an expert software engineer and researcher. You improve a program against a "
        "measurable metric (higher is better).")
FORMAT = ("Reply with a short plan (2 to 5 sentences) followed by ONE complete Python code block "
          "containing the entire new solution.py. Do not use the network.")


def _short_history(nodes: list[dict], max_items: int = 12) -> str:
    """One line per past attempt: id, op, metric, short summary. No code, no output."""
    if not nodes:
        return "(none yet)"
    recent = nodes[-max_items:]
    lines = []
    for n in recent:
        if n["is_bug"]:
            tag = "BUG"
        else:
            tag = f"metric={n['metric']:.4f}" if isinstance(n['metric'], (int, float)) else "metric=?"
        summary = (n.get('summary') or '').replace('\n', ' ')[:200]
        lines.append(f"- {n['id']} ({n['op']}, parent={n.get('parent')}): {tag}. {summary}")
    prefix = "" if len(nodes) <= max_items else f"(showing last {max_items} of {len(nodes)} attempts)\n"
    return prefix + "\n".join(lines)


def draft_prompt(task_md: str, starter: str, nodes: list[dict]) -> str:
    hist = _short_history(nodes)
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Starter code (solution.py)\n```python\n{starter}\n"
            f"```\n\n# Previous attempts (summary)\n{hist}\n\n# Instructions\nPropose a NEW solution "
            f"using an approach meaningfully different from previous attempts. Favor approaches "
            f"likely to score well on HELD-OUT data (robust, not overfit to the public metric).\n{FORMAT}")


def improve_prompt(task_md: str, parent: dict, nodes: list[dict]) -> str:
    hist = _short_history([n for n in nodes if n['id'] != parent['id']])
    parent_metric = f"{parent['metric']:.4f}" if isinstance(parent.get('metric'), (int, float)) else "?"
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Current best to improve (id={parent['id']}, "
            f"metric={parent_metric})\n```python\n{parent['code']}\n```\n\n# Other attempts (summary)\n"
            f"{hist}\n\n# Instructions\nMake ONE specific, well-motivated change to the code above "
            f"to improve the metric. Avoid changes that merely overfit the public score.\n{FORMAT}")


def debug_prompt(task_md: str, node: dict) -> str:
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Buggy solution (id={node['id']})\n```python\n"
            f"{node['code']}\n```\n\n# Execution output (tail)\n{node['output'][-3000:]}\n\n"
            f"# Reviewer note\n{node.get('summary','')}\n\n# Instructions\nFix the bug. "
            f"Return the full corrected solution.py.\n{FORMAT}")


def extract_code(reply: str):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", reply, re.S)
    plan = reply.split("```")[0].strip()[:1200]
    return plan, (max(blocks, key=len).strip() + "\n") if blocks else None
