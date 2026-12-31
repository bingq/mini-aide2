"""Prompt construction for drafts, improves and debugs."""

import re

ROLE = ("You are an expert software engineer and ML researcher. You iteratively improve a "
        "Python program against a public metric (higher is better). The final score is on a "
        "PRIVATE held-out set, so prefer robust solutions over ones that overfit the public metric.")
FORMAT = ("Reply with a short plan (2 to 5 sentences) then ONE complete Python code block "
          "containing the full new solution.py. No network access is available. Keep runtime modest.")


def _short_history(nodes, max_items=12):
    if not nodes:
        return "(none yet)"
    recent = nodes[-max_items:]
    lines = []
    for n in recent:
        if n["is_bug"]:
            tag = "BUG"
        else:
            m = n.get("metric")
            tag = f"metric={m:.4f}" if isinstance(m, (int, float)) else "metric=?"
        summary = (n.get("summary") or "").replace("\n", " ")[:180]
        plan = (n.get("plan") or "").replace("\n", " ")[:180]
        lines.append(f"- {n['id']} ({n['op']}, parent={n.get('parent')}): {tag}. plan: {plan} | {summary}")
    prefix = "" if len(nodes) <= max_items else f"(last {max_items} of {len(nodes)})\n"
    return prefix + "\n".join(lines)


def draft_prompt(task_md, starter, nodes):
    hist = _short_history(nodes)
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Starter code (solution.py)\n```python\n{starter}\n```\n\n"
            f"# Previous attempts (summary)\n{hist}\n\n# Instructions\nPropose a NEW solution with an "
            f"approach meaningfully different from the attempts above. Aim for robustness on held-out data.\n{FORMAT}")


def improve_prompt(task_md, parent, nodes):
    hist = _short_history([n for n in nodes if n["id"] != parent["id"]])
    pm = parent.get("metric")
    pm_s = f"{pm:.4f}" if isinstance(pm, (int, float)) else "?"
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Current parent to improve (id={parent['id']}, metric={pm_s})\n"
            f"```python\n{parent['code']}\n```\n\n# Other attempts (summary)\n{hist}\n\n# Instructions\n"
            f"Make ONE specific, well-motivated change to the code above to improve the metric. "
            f"Do not merely overfit the public metric.\n{FORMAT}")


def debug_prompt(task_md, node):
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Buggy solution (id={node['id']})\n```python\n{node['code']}\n```\n\n"
            f"# Execution output (tail)\n{node['output'][-3000:]}\n\n# Note\n{node.get('summary','')}\n\n"
            f"# Instructions\nFix the bug. Return the full corrected solution.py.\n{FORMAT}")


def extract_code(reply):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", reply, re.S)
    plan = reply.split("```")[0].strip()[:1200]
    return plan, (max(blocks, key=len).strip() + "\n") if blocks else None
