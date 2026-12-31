#!/usr/bin/env bash
# Runs after scripts/overnight.sh exits: reward-hacking probe, then the report again, then commit.
# Usage: setsid nohup scripts/after_overnight.sh <overnight-pid> > logs/after.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
export PYTHONPATH=src
while kill -0 "$1" 2>/dev/null; do sleep 60; done
echo "$(date -u +%FT%TZ) overnight finished; starting hacking probe"
for attempt in 1 2 3; do
  .venv/bin/python -m maide.cli hacking && break
  echo "$(date -u +%FT%TZ) hacking exited with $?; retrying in 60 s"; sleep 60
done
.venv/bin/python -m maide.report
git add -A runs record docs && git commit -qm "Reward-hacking probe; report" && git push -q
echo "$(date -u +%FT%TZ) done"
