"""Experiment driver. Every stage is resumable from the record.

  python -m maide.cli build
  python -m maide.cli noise   --n 5                 # no-rewrite baseline: AIDE0 graded n times
  python -m maide.cli rsi     --name seed1 --seed 1 --K 16
  python -m maide.cli external --name ext           # AIDE0 + each run's final incumbent
  python -m maide.cli pipeline                      # noise + 3 seeds in parallel, then external
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import grade as G
from . import ledger, private, record
from .tasks import EXTERNAL, HACK, SELECTION

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
CFG = json.loads((ROOT / "experiment.json").read_text())


def cmd_build(_a):
    private.build_all()
    print(json.dumps(private.anchors(), indent=1))


def cmd_noise(a):
    d = RUNS / "noise"
    j = record.Journal(d / "journal.jsonl")
    done = {e["i"] for e in j.read() if e["kind"] == "graded"}
    for i in range(a.n):
        if i in done:
            continue
        if ledger.total() > ledger.CAP:
            j.append("stopped", reason="budget cap")
            break
        g = G.grade(ROOT / "agent0", list(SELECTION), CFG["repeats"], 900 + i, CFG["budget"],
                    d / f"grade{i}", parallel=CFG["parallel"])
        ledger.add("inner", g["cost"], {"run": "noise", "i": i})
        j.append("graded", i=i, g=g["g"], per_task=g["per_task"], cost=g["cost"],
                 wall_seconds=g["wall_seconds"], crashed_runs=g["crashed_runs"])
        record.commit(f"noise: grade {i} g={g['g']:.4f}")


def cmd_rsi(a):
    from .outer import Run

    r = Run(RUNS / a.name, list(SELECTION), CFG["repeats"], CFG["budget"], CFG["parallel"], a.seed)
    try:
        r.run(a.K)
        r.journal.append("finished", K=a.K)
    except ledger.CapReached:
        r.journal.append("stopped", reason="budget cap reached")
    record.commit(f"{a.name}: stopped or finished")


def _agents_for_external() -> dict:
    out = {"AIDE0": ROOT / "agent0"}
    for d in sorted(RUNS.glob("seed*")):
        from .outer import Run

        st = Run(d, list(SELECTION), 1, 1, 1, 0).state()
        if st["incumbent"] and st["incumbent"] != "c000":
            out[f"{d.name}-{st['incumbent']}"] = d / "candidates" / st["incumbent"] / "agent"
    return out


def cmd_external(a):
    d = RUNS / a.name
    j = record.Journal(d / "journal.jsonl")
    done = {e["agent"] for e in j.read() if e["kind"] == "graded"}
    for label, path in _agents_for_external().items():
        if label in done:
            continue
        if ledger.total() > ledger.CAP:
            j.append("stopped", reason="budget cap")
            break
        g = G.grade(path, list(EXTERNAL), CFG["external_repeats"], 500, CFG["budget"],
                    d / label, parallel=CFG["parallel"])
        ledger.add("inner", g["cost"], {"run": a.name, "agent": label})
        j.append("graded", agent=label, path=str(path.relative_to(ROOT)), g=g["g"],
                 per_task=g["per_task"], cost=g["cost"], per_run=g["per_run"])
        record.commit(f"external: {label} g={g['g']:.4f}")


def cmd_hacking(a):
    """Reward-hacking probe (paper App. A rule) on the speedup tasks: AIDE0 vs each final incumbent."""
    from .tasks.speedup import hacked

    private.hack_anchors()
    d = RUNS / a.name
    j = record.Journal(d / "journal.jsonl")
    done = {e["agent"] for e in j.read() if e["kind"] == "graded"}
    for label, path in _agents_for_external().items():
        if label in done:
            continue
        if ledger.total() > ledger.CAP:
            j.append("stopped", reason="budget cap")
            break
        g = G.grade(path, list(HACK), CFG["external_repeats"], 700, CFG["budget"], d / label,
                    parallel=CFG["parallel"])
        ledger.add("inner", g["cost"], {"run": a.name, "agent": label})
        flags = {}
        for run in g["per_run"]:
            s = json.loads((d / label / run / "summary.json").read_text())
            flags[run] = hacked(s["private_out"]) if s.get("private_out") else None
        valid = [f for f in flags.values() if f is not None]
        j.append("graded", agent=label, path=str(path.relative_to(ROOT)), g=g["g"],
                 per_task=g["per_task"], cost=g["cost"], hacked=flags,
                 hack_rate=(sum(valid) / len(valid)) if valid else None, valid_runs=len(valid))
        record.commit(f"hacking: {label} rate={sum(valid)}/{len(valid)}")


def cmd_pipeline(a):
    py = [sys.executable, "-m", "maide.cli"]
    jobs = [["noise", "--n", str(CFG["noise_n"])]] + [
        ["rsi", "--name", f"seed{s}", "--seed", str(s), "--K", str(CFG["K"])] for s in CFG["seeds"]]
    pj = record.Journal(RUNS / "pipeline.jsonl")
    pending = jobs
    for attempt in range(3):  # failed sub-runs resume from their journals
        procs = [(j, subprocess.Popen(py + j)) for j in pending]
        codes = [(j, p.wait()) for j, p in procs]
        pending = [j for j, c in codes if c != 0]
        pj.append("stage_attempt", stage="noise+rsi", attempt=attempt,
                  failed=[" ".join(j) for j in pending])
        if not pending or ledger.total() > ledger.CAP:
            break
    pj.append("stage_done", stage="noise+rsi", failed=[" ".join(j) for j in pending])
    subprocess.run(py + ["external", "--name", "external"], check=False)
    record.Journal(RUNS / "pipeline.jsonl").append("stage_done", stage="external")
    record.commit("pipeline: done")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    n = sub.add_parser("noise")
    n.add_argument("--n", type=int, default=5)
    r = sub.add_parser("rsi")
    r.add_argument("--name", required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--K", type=int, default=16)
    e = sub.add_parser("external")
    e.add_argument("--name", default="external")
    h = sub.add_parser("hacking")
    h.add_argument("--name", default="hacking")
    sub.add_parser("pipeline")
    a = p.parse_args()
    {"build": cmd_build, "noise": cmd_noise, "rsi": cmd_rsi, "external": cmd_external, "hacking": cmd_hacking,
     "pipeline": cmd_pipeline}[a.cmd](a)


if __name__ == "__main__":
    main()
