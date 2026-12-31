#!/usr/bin/env bash
# Print a compact status of the overnight run. With --wait N: block up to N seconds, return early if
# a traceback appears in a log or the pipeline process is gone.
cd "$(dirname "$0")/.."
if [ "$1" = "--wait" ]; then
  end=$(( $(date +%s) + $2 ))
  base=$(cat logs/*.log 2>/dev/null | grep -c Traceback)
  while [ "$(date +%s)" -lt "$end" ]; do
    now=$(cat logs/*.log 2>/dev/null | grep -c Traceback)
    [ "$now" -gt "$base" ] && echo "NEW TRACEBACK" && break
    pgrep -f "maide.cli pipeline" >/dev/null || { echo "PIPELINE NOT RUNNING"; break; }
    sleep 30
  done
fi
date -u +%FT%TZ
PYTHONPATH=src .venv/bin/python - <<'EOF'
import json
from pathlib import Path
from maide import ledger
print(f"spent ${ledger.total():.2f} of cap ${ledger.CAP}")
for d in sorted(Path("runs").glob("*")):
    j = d / "journal.jsonl"
    if not j.exists():
        continue
    ev = [json.loads(x) for x in j.read_text().splitlines() if x.strip()]
    gr = [e for e in ev if e["kind"] == "graded"]
    inc = [e for e in ev if e["kind"] == "incumbent"]
    bug = [e for e in ev if e["kind"] == "buggy"]
    last = ev[-1]["kind"] if ev else "-"
    gs = ", ".join(f"{e.get('candidate', e.get('i', e.get('agent')))}:{e['g']:.3f}" for e in gr)
    print(f"{d.name}: graded {len(gr)} buggy {len(bug)} accepted {len(inc)} last={last} | {gs}")
EOF
pgrep -af "maide.cli" | cut -c1-100
