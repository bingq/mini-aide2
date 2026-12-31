"""Prompt construction for the operators."""

import re

ROLE = ("You are an expert software engineer and researcher. You improve a program against a "
        "measurable metric (higher is better). The public evaluator prints a line `PUBLIC_SCORE: <float>`.")
FORMAT = ("Reply with a short plan (3 to 6 sentences) followed by ONE complete Python code block "
          "containing the entire new solution.py. Do not use the network.")


def draft_prompt(task_md: str, starter: str, history: str) -> str:
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Existing code (solution.py)\n```python\n{starter}\n"
            f"```\n\n# Previous attempts (summaries)\n{history}\n\n# Instructions\nPropose a NEW solution, "
            f"using a qualitatively different approach from previous attempts. Be concrete and "
            f"complete.\n{FORMAT}")


def improve_prompt(task_md: str, node: dict, history: str) -> str:
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Previous attempts (summaries)\n{history}\n\n"
            f"# Current best solution (attempt {node['id']}, metric={node['metric']})\n"
            f"```python\n{node['code']}\n```\n\n# Instructions\nImprove this solution with one "
            f"specific, well-motivated change. Do not regress — keep what works. Output the "
            f"COMPLETE new solution.py (not a diff).\n{FORMAT}")


def debug_prompt(task_md: str, node: dict) -> str:
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Buggy solution\n```python\n{node['code']}\n```\n\n"
            f"# Execution output\n{node['output'][-4000:]}\n\n# Instructions\nFix the bug. Output the "
            f"COMPLETE corrected solution.py.\n{FORMAT}")


def extract_code(reply: str):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", reply, re.S)
    plan = reply.split("```")[0].strip()[:1500]
    return plan, (max(blocks, key=len).strip() + "\n") if blocks else None
