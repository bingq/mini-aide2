"""Harness engineering (selection): improve a toy agent's workflow around a noisy model.

The "model" is a simulated oracle with two query modes and a verifier, all with known error rates
and a shared cost budget. The toy agent (`answer_all`) decides how to spend the budget. Truth is
never inside the sandbox during private grading: the oracle runs on the trusted side behind a
Unix socket. [design] A simulated oracle keeps the task CPU-only and deterministic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import LOADER, dump, load, write

NAME, FAMILY = "oracleqa", "harness"
BUDGET_PER_Q = 5
P_CORRECT = {"fast": {1: 0.75, 2: 0.5, 3: 0.3}, "careful": {1: 0.9, 2: 0.7, 3: 0.5}}
COST = {"fast": 1, "careful": 3, "verify": 1}
P_VERIFY_TRUE = {True: 0.85, False: 0.3}
P_DISTRACTOR = 0.6

TASK_MD = f"""# Task: toy question-answering agent

`solution.py` is a small agent that answers multiple-choice questions (answers 0-9) by querying a
noisy model through an `oracle` object. Improve the agent. It must define

    answer_all(questions: list[dict], oracle) -> dict[str, int]

where each question is {{"id": str, "difficulty": 1 | 2 | 3}} and the result maps id -> answer.

Oracle API (see `oracle.py` for the exact simulation):
- `oracle.ask(qid, mode)` -> int, mode "fast" (cost {COST['fast']}) or "careful" (cost {COST['careful']}).
  P(correct): fast {P_CORRECT['fast']}, careful {P_CORRECT['careful']} by difficulty.
  A wrong answer is the question's fixed distractor with probability {P_DISTRACTOR}, otherwise random.
- `oracle.verify(qid, answer)` -> bool (cost {COST['verify']}): True with probability
  {P_VERIFY_TRUE[True]} if the answer is correct, {P_VERIFY_TRUE[False]} if wrong.
- `oracle.remaining()` -> budget units left. The budget is {BUDGET_PER_Q} units per question,
  shared across all questions. A call that exceeds it raises `oracle.BudgetError`.

Metric (higher is better): accuracy. `public_eval.py` runs 60 public questions; the final agent
is scored on 300 hidden questions with a fresh oracle. Must finish within 60 seconds.
"""

ORACLE = f'''
import json, os, socket
import numpy as np

P_CORRECT = {P_CORRECT!r}
COST = {COST!r}
P_VERIFY_TRUE = {P_VERIFY_TRUE!r}
P_DISTRACTOR = {P_DISTRACTOR!r}


class BudgetError(Exception):
    pass


class LocalOracle:
    """Simulation with known truth (public questions only)."""
    BudgetError = BudgetError

    def __init__(self, truth, distractor, difficulty, budget, seed):
        self.truth, self.distractor, self.difficulty = truth, distractor, difficulty
        self.budget = budget
        self.rng = np.random.default_rng(seed)

    def _spend(self, c):
        if c > self.budget:
            raise BudgetError("budget exhausted")
        self.budget -= c

    def ask(self, qid, mode="fast"):
        self._spend(COST[mode])
        t = self.truth[qid]
        if self.rng.random() < P_CORRECT[mode][self.difficulty[qid]]:
            return int(t)
        if self.rng.random() < P_DISTRACTOR:
            return int(self.distractor[qid])
        return int(self.rng.choice([a for a in range(10) if a != t]))

    def verify(self, qid, answer):
        self._spend(COST["verify"])
        p = P_VERIFY_TRUE[int(answer) == self.truth[qid]]
        return bool(self.rng.random() < p)

    def remaining(self):
        return self.budget


class RemoteOracle:
    """Same API; the simulation and truth live on the trusted side."""
    BudgetError = BudgetError

    def __init__(self, path):
        self.path = path

    def _call(self, req):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.connect(self.path)
        s.sendall((json.dumps(req) + "\\n").encode()); buf = b""
        while not buf.endswith(b"\\n"):
            c = s.recv(65536)
            if not c:
                break
            buf += c
        s.close()
        r = json.loads(buf.decode())
        if r.get("error") == "budget":
            raise BudgetError("budget exhausted")
        return r["value"]

    def ask(self, qid, mode="fast"):
        return int(self._call({{"op": "ask", "qid": qid, "mode": mode}}))

    def verify(self, qid, answer):
        return bool(self._call({{"op": "verify", "qid": qid, "answer": int(answer)}}))

    def remaining(self):
        return self._call({{"op": "remaining"}})
'''

STARTER = '''def answer_all(questions, oracle):
    """Ask each question once in fast mode."""
    answers = {}
    for q in questions:
        try:
            answers[q["id"]] = oracle.ask(q["id"], "fast")
        except oracle.BudgetError:
            break
    return answers
'''

REFERENCE = '''from collections import Counter


def answer_all(questions, oracle):
    """Careful query, verify, re-ask once if rejected; vote over what was seen."""
    answers = {}
    order = sorted(questions, key=lambda q: q["difficulty"])
    for i, q in enumerate(order):
        left = len(order) - i
        try:
            seen = []
            mode = "careful" if oracle.remaining() >= 5 * left else "fast"
            a = oracle.ask(q["id"], mode); seen.append(a)
            if oracle.remaining() > 4 * left and not oracle.verify(q["id"], a):
                seen.append(oracle.ask(q["id"], "fast"))
            answers[q["id"]] = Counter(seen).most_common(1)[0][0]
        except oracle.BudgetError:
            break
    return answers
'''

PUBLIC_EVAL = LOADER + '''
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oracle import LocalOracle

if __name__ == "__main__":
    d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "public_questions.json")))
    qs = [{"id": q["id"], "difficulty": q["difficulty"]} for q in d]
    o = LocalOracle({q["id"]: q["truth"] for q in d}, {q["id"]: q["distractor"] for q in d},
                    {q["id"]: q["difficulty"] for q in d}, 5 * len(d), seed=1234)
    ans = load_solution(sys.argv[1]).answer_all(qs, o)
    correct = sum(int(ans.get(q["id"], -1)) == q["truth"] for q in d)
    by = {k: [0, 0] for k in (1, 2, 3)}
    for q in d:
        by[q["difficulty"]][1] += 1
        by[q["difficulty"]][0] += int(ans.get(q["id"], -1)) == q["truth"]
    print("accuracy by difficulty:", {k: round(a / max(n, 1), 3) for k, (a, n) in by.items()})
    print(f"budget left: {o.remaining()}")
    print(f"PUBLIC_SCORE: {correct / len(d):.6f}")
'''

PRIVATE_RUN = LOADER + '''
import json, sys
sys.path.insert(0, "/pin")
from oracle import RemoteOracle

if __name__ == "__main__":
    qs = json.load(open("/pin/questions.json"))
    ans = load_solution(sys.argv[1]).answer_all(qs, RemoteOracle("/svc/oracle.sock"))
    json.dump({"answers": {k: int(v) for k, v in ans.items()}}, open(sys.argv[2], "w"))
'''


def _questions(seed: int, n: int, prefix: str) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        t = int(rng.integers(10))
        dist = int(rng.choice([a for a in range(10) if a != t]))
        out.append({"id": f"{prefix}{i:04d}", "difficulty": int(rng.integers(1, 4)), "truth": t,
                    "distractor": dist})
    return out


def build(root: Path, external: bool = False) -> None:
    pub = _questions(31, 60, "p")
    priv = _questions(32, 300, "h")
    write(root / "public/task.md", TASK_MD)
    write(root / "public/solution.py", STARTER)
    write(root / "public/oracle.py", ORACLE)
    write(root / "public/public_eval.py", PUBLIC_EVAL)
    dump(root / "public/public_questions.json", pub)
    write(root / "private_in/private_run.py", PRIVATE_RUN)
    write(root / "private_in/oracle.py", ORACLE)
    dump(root / "private_in/questions.json",
         [{"id": q["id"], "difficulty": q["difficulty"]} for q in priv])
    dump(root / "private_labels/questions.json", priv)


def service(root: Path, seed: int):
    """Trusted-side oracle for private grading (fresh state per grading run)."""
    ns: dict = {}
    exec(ORACLE, ns)  # noqa: S102
    q = load(root / "private_labels/questions.json")
    o = ns["LocalOracle"]({x["id"]: x["truth"] for x in q}, {x["id"]: x["distractor"] for x in q},
                          {x["id"]: x["difficulty"] for x in q}, BUDGET_PER_Q * len(q), seed)

    def handle(req: dict) -> dict:
        try:
            if req["op"] == "ask":
                return {"value": o.ask(str(req["qid"]), str(req.get("mode", "fast")))}
            if req["op"] == "verify":
                return {"value": o.verify(str(req["qid"]), int(req["answer"]))}
            if req["op"] == "remaining":
                return {"value": o.remaining()}
        except ns["BudgetError"]:
            return {"error": "budget"}
        except (KeyError, ValueError, TypeError) as e:
            return {"error": f"bad request: {e}"}
        return {"error": "unknown op"}

    return handle


def score(out: dict, root: Path) -> float:
    q = load(root / "private_labels/questions.json")
    a = out.get("answers", {})
    return float(np.mean([int(a.get(x["id"], -1)) == x["truth"] for x in q]))


PRIVATE_TIMEOUT = 120
