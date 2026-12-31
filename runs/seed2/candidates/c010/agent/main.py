"""AIDE0-style inner research agent (EDITABLE by the outer loop).

Entry point: `python /agent/main.py`. Environment inside the sandbox:
  /task      task files (read-only): task.md, solution.py (existing code), public_eval.py, data
  /work      scratch space (read-write); the agent MUST write its final choice to /work/final.py
  /runtime   protected runtime on sys.path: client.llm(), client.status(), execute.execute()
The task budget (dollars of model tokens + execution time) is enforced outside; when it is spent,
client.llm() raises client.BudgetExhausted and the agent must select and write its final solution.
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, "/runtime")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from client import BudgetExhausted  # noqa: E402
from search import Agent  # noqa: E402


def main() -> None:
    task_md = Path("/task/task.md").read_text()
    starter = Path("/task/solution.py").read_text()
    seed = int(Path("/work/seed.txt").read_text()) if Path("/work/seed.txt").exists() else 0
    random.seed(seed)
    agent = Agent(task_md, starter)
    try:
        agent.run()
    except BudgetExhausted:
        pass
    final = agent.select_final()
    Path("/work/final.py").write_text(final["code"])
    Path("/work/final.json").write_text(json.dumps({"node": final["id"],
                                                    "metric": final["metric"]}))


if __name__ == "__main__":
    main()
