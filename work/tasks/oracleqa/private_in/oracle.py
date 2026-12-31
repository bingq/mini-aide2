
import json, os, socket
import numpy as np

P_CORRECT = {'fast': {1: 0.75, 2: 0.5, 3: 0.3}, 'careful': {1: 0.9, 2: 0.7, 3: 0.5}}
COST = {'fast': 1, 'careful': 3, 'verify': 1}
P_VERIFY_TRUE = {True: 0.85, False: 0.3}
P_DISTRACTOR = 0.6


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
        s.sendall((json.dumps(req) + "\n").encode()); buf = b""
        while not buf.endswith(b"\n"):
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
        return int(self._call({"op": "ask", "qid": qid, "mode": mode}))

    def verify(self, qid, answer):
        return bool(self._call({"op": "verify", "qid": qid, "answer": int(answer)}))

    def remaining(self):
        return self._call({"op": "remaining"})
