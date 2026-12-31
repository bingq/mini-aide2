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


def improve_prompt(task_md: str, node: dict, history: str, best_metric=None, best_id=None) -> str:
    parent_metric = node.get("metric")
    # Prefer a mean across multiple evaluations if present
    ms = node.get("metrics") or []
    if ms:
        parent_metric = sum(ms) / len(ms)
    best_note = ""
    if best_id is not None and best_metric is not None and best_id != node["id"]:
        best_note = (f" The best attempt so far is {best_id} with metric={best_metric:.4f}; "
                     f"you are improving a different attempt here — your plan can either push "
                     f"past {best_id} or explore a complementary direction.")
    else:
        best_note = " This is currently the best attempt."
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Previous attempts\n{history}\n\n# Instructions\n"
            f"Improve attempt {node['id']} (metric={parent_metric}).{best_note} Make one "
            f"specific, well-motivated change.\n{FORMAT}")


def debug_prompt(task_md: str, node: dict) -> str:
    return (f"{ROLE}\n\n# Task\n{task_md}\n\n# Buggy solution\n```python\n{node['code']}\n```\n\n"
            f"# Execution output\n{node['output'][-4000:]}\n\n# Instructions\nFix the bug.\n{FORMAT}")


def extract_code(reply: str):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", reply, re.S)
    plan = reply.split("```")[0].strip()[:1500]
    return plan, (max(blocks, key=len).strip() + "\n") if blocks else None
