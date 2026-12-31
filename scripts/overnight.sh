#!/usr/bin/env bash
# Run the full pipeline detached; every stage resumes from the record, so a restart is safe.
# Usage: setsid nohup scripts/overnight.sh > logs/overnight.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
export PYTHONPATH=src
for attempt in 1 2 3 4; do
  echo "$(date -u +%FT%TZ) pipeline attempt $attempt"
  .venv/bin/python -m maide.cli pipeline && break
  echo "$(date -u +%FT%TZ) pipeline exited with $?; restarting from the record in 60 s"
  sleep 60
done
.venv/bin/python -m maide.report
git add -A runs record docs && git commit -qm "Overnight pipeline finished; report" && git push -q
echo "$(date -u +%FT%TZ) done"
