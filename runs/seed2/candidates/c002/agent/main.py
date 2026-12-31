"""Inner research agent entry point."""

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
    except Exception as e:
        # Last-ditch: write best-so-far or starter.
        try:
            Path("/work/agent_error.txt").write_text(repr(e))
        except Exception:
            pass
    final = agent.select_final()
    Path("/work/final.py").write_text(final["code"])
    try:
        Path("/work/final.json").write_text(json.dumps({"node": final["id"],
                                                        "metric": final["metric"]}))
    except Exception:
        pass


if __name__ == "__main__":
    main()
