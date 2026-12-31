"""Prompt construction for the operators."""

import re

ROLE = ("You are an expert software engineer and researcher. You improve a program against a "
        "measurable metric (higher is better). The public evaluator prints a line `PUBLIC_SCORE: <float>`.")
FORMAT = ("Reply with a short plan (3 to 6 sentences) followed by ONE complete Python code block "
          "containing the entire new solution.py. Do not use the network. Respect any time/CPU limit "
          "stated in the task; a crash or timeout scores zero.")


def draft_prompt(task_md: str, starter: str, history: str) -> str:
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Existing code (solution.py)\n```python\n{starter}\n"
            f"```\n\n# Previous attempts (summaries)\n{history}\n\n# Instructions\nPropose a NEW "
            f"solution using a qualitatively different algorithmic approach from the previous "
            f"attempts. Prefer approaches likely to generalize (the public metric is computed on a "
            f"small sample; avoid overfitting to it). Be concrete and complete.\n{FORMAT}")


def _top_k_summary(nodes, k, exclude_id=None):
    good = [n for n in nodes if not n.get("is_bug") and n.get("metric") is not None
            and n.get("id") != exclude_id]
    if not good:
        return ""
    good_sorted = sorted(good, key=lambda n: n["metric"], reverse=True)[:k]
    lines = []
    for n in good_sorted:
        plan = (n.get("plan", "") or "").replace("\n", " ")[:220]
        lines.append(f"- {n['id']} (metric={n['metric']}): {plan}")
    return "\n".join(lines)


def improve_prompt(task_md: str, node: dict, history: str, all_nodes=None) -> str:
    top_section = ""
    if all_nodes:
        top = _top_k_summary(all_nodes, k=3, exclude_id=node.get("id"))
        if top:
            top_section = f"# Top-3 prior attempts by metric (study what they did well)\n{top}\n\n"
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Previous attempts (summaries)\n{history}\n\n"
            f"{top_section}"
            f"# Current best solution (attempt {node['id']}, metric={node['metric']})\n"
            f"```python\n{node['code']}\n```\n\n# Instructions\nMake ONE specific, well-motivated "
            f"improvement that is different from changes already tried in Previous attempts. "
            f"Preserve what works — do not regress. Consider borrowing a strong idea from one of "
            f"the Top-3 prior attempts if appropriate. The public metric is estimated on a small "
            f"sample, so prefer changes that look robust (better algorithm, better hyperparameters, "
            f"ensembling, more careful handling of edge cases) over changes that merely fit the "
            f"public sample. Output the COMPLETE new solution.py (not a diff).\n{FORMAT}")


def debug_prompt(task_md: str, node: dict) -> str:
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Buggy solution\n```python\n{node['code']}\n```\n\n"
            f"# Execution output\n{node['output'][-4000:]}\n\n# Instructions\nFix the bug. Output the "
            f"COMPLETE corrected solution.py.\n{FORMAT}")


def extract_code(reply: str):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", reply, re.S)
    plan = reply.split("```")[0].strip()[:1500]
    return plan, (max(blocks, key=len).strip() + "\n") if blocks else None
