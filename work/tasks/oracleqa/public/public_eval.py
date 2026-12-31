
import importlib.util, sys
def load_solution(path):
    spec = importlib.util.spec_from_file_location("solution", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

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
