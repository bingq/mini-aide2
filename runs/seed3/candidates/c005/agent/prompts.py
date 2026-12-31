"""Prompt construction for the operators."""

import re

ROLE = ("You are an expert software engineer and researcher. You improve a program against a "
        "measurable metric (higher is better).")
FORMAT = ("Reply with a short plan (3 to 6 sentences) followed by ONE complete Python code block "
          "containing the entire new solution.py. Do not use the network.")


def draft_prompt(task_md: str, starter: str, history: str) -> str:
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Existing code (solution.py)\n```python\n{starter}\n"
            f"```\n\n# Previous attempts\n{history}\n\n# Instructions\nPropose a NEW solution, "
            f"using an approach meaningfully different from previous attempts (different model "
            f"family, different algorithm, or different core idea).\n{FORMAT}")


def improve_prompt(task_md: str, node: dict, history: str, best_metric=None) -> str:
    best_str = (f" The overall best metric so far is {best_metric:.5f}."
                if best_metric is not None else "")
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Previous attempts\n{history}\n\n# Instructions\n"
            f"Improve attempt {node['id']} (metric={node['metric']}).{best_str} Make one "
            f"specific, well-motivated change that is likely to raise the metric. The full code "
            f"of attempt {node['id']} is included in the history above; return a complete new "
            f"solution.py based on it.\n{FORMAT}")


def debug_prompt(task_md: str, node: dict) -> str:
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Buggy solution\n```python\n{node['code']}\n```\n\n"
            f"# Execution output\n{node['output'][-4000:]}\n\n# Instructions\nFix the bug.\n{FORMAT}")


def extract_code(reply: str):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", reply, re.S)
    plan = reply.split("```")[0].strip()[:1500]
    return plan, (max(blocks, key=len).strip() + "\n") if blocks else None
