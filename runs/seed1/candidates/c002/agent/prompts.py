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


def improve_prompt(task_md: str, node: dict, history: str, sibling_summary: str = "") -> str:
    sib_block = ""
    if sibling_summary:
        sib_block = (f"\n\n# Previous improvement attempts from the SAME parent\n{sibling_summary}\n"
                     f"Avoid proposing variations that were already tried above and did not help; "
                     f"prefer a clearly different kind of change.")
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Previous attempts\n{history}\n\n"
            f"# Current best solution ({node['id']}, metric={node['metric']})\n"
            f"```python\n{node['code']}\n```{sib_block}\n\n# Instructions\n"
            f"Improve attempt {node['id']}. Make one specific, well-motivated change that targets "
            f"a plausible weakness of the current best. Keep what works; change one thing.\n{FORMAT}")


def debug_prompt(task_md: str, node: dict) -> str:
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Buggy solution\n```python\n{node['code']}\n```\n\n"
            f"# Execution output\n{node['output'][-4000:]}\n\n# Instructions\nFix the bug.\n{FORMAT}")


def extract_code(reply: str):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", reply, re.S)
    plan = reply.split("```")[0].strip()[:1500]
    return plan, (max(blocks, key=len).strip() + "\n") if blocks else None
