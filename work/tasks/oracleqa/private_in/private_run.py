
import importlib.util, sys
def load_solution(path):
    spec = importlib.util.spec_from_file_location("solution", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

import json, sys
sys.path.insert(0, "/pin")
from oracle import RemoteOracle

if __name__ == "__main__":
    qs = json.load(open("/pin/questions.json"))
    ans = load_solution(sys.argv[1]).answer_all(qs, RemoteOracle("/svc/oracle.sock"))
    json.dump({"answers": {k: int(v) for k, v in ans.items()}}, open(sys.argv[2], "w"))
