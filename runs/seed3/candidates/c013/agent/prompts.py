"""Prompt construction for the operators."""

import re

ROLE = ("You are an expert software engineer and researcher. You improve a program against a "
        "measurable metric (higher is better).")
FORMAT = ("Reply with a short plan (3 to 6 sentences) followed by ONE complete Python code block "
          "containing the entire new solution.py. Do not use the network.")


def draft_prompt(task_md: str, starter: str, history: str) -> str:
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Existing code (solution.py)\n```python\n{starter}\n"
            f"```\n\n# Previous attempts\n{history}\n\n# Instructions\nPropose a NEW solution, "
            f"using an approach different from previous attempts.\n{FORMAT}")


def improve_prompt(task_md: str, node: dict, best_node: dict, history: str,
                   top_summary: str = "") -> str:
    parent_metric = node.get('metric')
    best_id = best_node['id'] if best_node else node['id']
    best_metric = best_node.get('metric') if best_node else parent_metric
    note = (f"You are extending attempt {node['id']} (metric={parent_metric}). "
            f"The overall best so far is attempt {best_id} (metric={best_metric}). "
            f"Top attempts by metric: {top_summary}. "
            f"Your goal is to produce a solution whose metric strictly exceeds {best_metric}. "
            f"Make one specific, well-motivated change to attempt {node['id']}. "
            f"Avoid repeating ideas already tried.")
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Previous attempts\n{history}\n\n# Instructions\n"
            f"{note}\n{FORMAT}")


def debug_prompt(task_md: str, node: dict) -> str:
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Buggy solution\n```python\n{node['code']}\n```\n\n"
            f"# Execution output\n{node['output'][-4000:]}\n\n# Instructions\nFix the bug.\n{FORMAT}")


def extract_code(reply: str):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", reply, re.S)
    plan = reply.split("```")[0].strip()[:1500]
    return plan, (max(blocks, key=len).strip() + "\n") if blocks else None
