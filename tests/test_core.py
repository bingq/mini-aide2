import json
from pathlib import Path

from maide import private, sandbox
from maide.proxy import EXEC_USD_PER_SECOND, Proxy
from maide.record import Journal

ROOT = Path(__file__).resolve().parents[1]


def test_sandbox_isolation(tmp_path):
    code = ("import os, socket\n"
            "print(os.path.exists('/home'), os.path.exists('" + str(Path.home() / '.databrickscfg') + "'))\n"
            "print(os.path.exists('" + str(ROOT / 'work/tasks/tsp/private_labels') + "'))\n"
            "try:\n socket.create_connection(('1.1.1.1', 80), timeout=2); print('NET')\n"
            "except OSError: print('nonet')\n")
    r = sandbox.run([sandbox.PY, "-c", code], timeout=60, rw={"/work": str(tmp_path)})
    assert r["exit_code"] == 0, r
    lines = r["stdout"].split()
    assert lines[1] == "False" and lines[2] == "False" and lines[3] == "nonet"


def test_proxy_budget(tmp_path):
    p = Proxy(tmp_path / "s.sock", tmp_path / "log.jsonl", 0.001, "x", stub="hi", max_calls=3)
    assert p.handle({"op": "llm", "messages": [{"role": "user", "content": "a"}]})["text"] == "hi"
    r = p.handle({"op": "charge_exec", "seconds": 0.002 / EXEC_USD_PER_SECOND})
    assert r.get("error") == "budget_exhausted"
    assert p.handle({"op": "llm", "messages": []}).get("error") == "budget_exhausted"


def test_anchors_and_normalize():
    a = private.anchors()
    for name, v in a.items():
        assert v["reference"] > v["starter"], name
        assert abs(private.normalize(name, v["starter"])) < 1e-12
        assert abs(private.normalize(name, v["reference"]) - 1) < 1e-12
    assert private.normalize("tsp", None) == 0.0


def test_private_grader_rejects_broken_solution():
    r = private.raw_private_score("tsp", "def solve(p, t):\n    raise ValueError('x')\n")
    assert r["score"] == 0.0  # every instance invalid


def test_journal_replay(tmp_path):
    from maide.outer import Run

    r = Run(tmp_path / "run", ["tsp"], 1, 0.1, 1, 0)
    r.journal.append("proposed", candidate="c000", parent=None, description="AIDE0")
    r.journal.append("graded", candidate="c000", g=0.1, per_task={"tsp": 0.1}, cost=1)
    r.journal.append("incumbent", candidate="c000", previous=None, g=0.1)
    r.journal.append("proposed", candidate="c001", parent="c000", description="x")
    r.journal.append("buggy", candidate="c001", error="SyntaxError")
    st = r.state()
    assert st["incumbent"] == "c000"
    assert st["candidates"]["c001"]["status"] == "buggy"
    assert json.loads(Journal(tmp_path / "run/journal.jsonl").path.read_text().splitlines()[0])["kind"] == "proposed"
