"""Persistent record: append-only journals in Git (pushed to the private repo), MLflow best effort."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_LOCK = ROOT / "work" / ".git.lock"


class Journal:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, kind: str, **data) -> dict:
        e = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "kind": kind, **data}
        with self.path.open("a") as f:
            f.write(json.dumps(e) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return e

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text().splitlines() if x.strip()]


def commit(msg: str, push: bool = True) -> None:
    """Commit the record (runs/, record/) and push. Never raises: the run must not stop on Git."""
    if os.environ.get("MAIDE_NO_GIT"):
        return
    _LOCK.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK.open("a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            subprocess.run(["git", "add", "-A", "runs", "record"], cwd=ROOT, capture_output=True,
                           timeout=120)
            r = subprocess.run(["git", "commit", "-q", "-m", msg], cwd=ROOT, capture_output=True,
                               timeout=120)
            if push and r.returncode == 0:
                subprocess.run(["git", "push", "-q"], cwd=ROOT, capture_output=True, timeout=300)
        except (subprocess.SubprocessError, OSError):
            pass
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


_mlflow_ok = None


def log_mlflow(run_name: str, candidate: str, info: dict, g: dict) -> None:
    """Best effort: one MLflow run per graded candidate in the workspace experiment."""
    global _mlflow_ok
    if _mlflow_ok is False or os.environ.get("MAIDE_NO_MLFLOW"):
        return
    try:
        import mlflow

        from .llm import PROFILE

        if _mlflow_ok is None:
            os.environ.setdefault("DATABRICKS_CONFIG_PROFILE", PROFILE)
            mlflow.set_tracking_uri("databricks")
            from databricks.sdk import WorkspaceClient

            me = WorkspaceClient(profile=PROFILE).current_user.me().user_name
            mlflow.set_experiment(f"/Users/{me}/mini-aide2")
            _mlflow_ok = True
        with mlflow.start_run(run_name=f"{run_name}-{candidate}"):
            mlflow.set_tags({"run": run_name, "candidate": candidate,
                             "parent": str(info.get("parent")), "accepted": str(info.get("accepted",
                                                                                       False))})
            mlflow.log_metrics({"g": g["g"], "cost_usd": g["cost"], "wall_seconds": g["wall_seconds"],
                                "crashed_runs": g["crashed_runs"],
                                "mean_prompt_chars": g["mean_prompt_chars"],
                                **{f"norm_{k}": v for k, v in g["per_task"].items()}})
            mlflow.log_text(str(info.get("description", "")), "description.txt")
    except Exception as e:  # noqa: BLE001
        _mlflow_ok = False
        (ROOT / "work" / "mlflow_error.txt").write_text(repr(e)[:2000])
