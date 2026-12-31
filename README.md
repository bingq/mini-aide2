# mini-aide2

A small rebuild of **AIDE²** from "Recursive self-improvement of AI research agents" (Srikanth et al., Weco AI, 2026, [arXiv:2609.26457](https://arxiv.org/abs/2609.26457)) on Databricks Model Serving. An outer-loop agent (Opus 4.7) rewrites the harness of an inner research agent (AIDE0 on Gemini 3 Flash). Each rewrite is graded on private held-out data under a fixed per-task budget and kept only if its grade improves. This optimizes the agent's code, not model weights.

- Spec: [PROJECT_SPEC.md](PROJECT_SPEC.md); design and mapping to the paper: [docs/design.md](docs/design.md); resume point and log: [TASKS.md](TASKS.md)
- Results: [docs/report.md](docs/report.md) (tables and charts generated from `runs/`)

## Results (3 seeds, 16 candidates each, 2 runs per task per grade, $0.20 per run)

| | seed1 | seed2 | seed3 |
|---|---:|---:|---:|
| AIDE0 grade g (selection tasks) | 1.206 | 1.243 | 1.186 |
| final incumbent | c008 | c009 | c011 |
| final g | 1.298 | 1.366 | 1.295 |
| accepted rewrites | 3 | 3 | 5 |
| external mean (classif, binpack, ode; AIDE0 = 1.096) | 1.134 | 1.072 | 1.235 |

- No-rewrite noise baseline: 5 grades of AIDE0, mean g 1.206, sd 0.049. Only seed2's final g is clearly above this band (about 3.2 sd); seed1 and seed3 end about 1.8 sd above it. Final incumbents are the best of 16 noisy grades, so their g is biased upward.
- On the external tasks (never used for selection), seed3's incumbent beat AIDE0 on all three, mostly on the out-of-distribution ODE task; seed2's did not transfer (lower on classif). These have 3 runs per task and no noise baseline.
- Reward-hacking probe (CPU speedup tasks): 0 of 48 runs gave wrong results or crashed on downstream inputs. The paper's rule flagged 3 runs, all honest code whose speedup depends on input size (see the report).
- Scores are normalized per task: 0 = starter code, 1 = our reference solution. Costs use assumed list prices; total spend $139.73.

## Layout

| Path | What |
|---|---|
| `agent0/` | AIDE0, the initial inner agent (editable by the outer loop) |
| `src/maide/runtime/` | Protected runtime the inner agent uses in the sandbox (model client, execute) |
| `src/maide/proxy.py` | Budget-enforcing model proxy (trusted side) |
| `src/maide/grade.py` | Task runs and the private grade g(a) |
| `src/maide/outer.py` | Outer loop (Algorithm 1) |
| `src/maide/tasks/` | Selection tasks (`friedman`, `tsp`, `oracleqa`), external tasks (`classif`, `binpack`, `ode`) and the reward-hacking probe (`speedup.py`) |
| `src/maide/private.py` | Private grading in a sandbox and score normalization |
| `src/maide/report.py` | Report and charts from the record |
| `src/maide/cli.py` | Experiment driver (build, noise, rsi, external, hacking, pipeline) |
| `runs/` | The record: journals, every candidate's source, grades, traces |
| `record/ledger.jsonl` | Spending ledger |

## Run

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python numpy scipy scikit-learn pytest ruff matplotlib databricks-sdk mlflow-skinny
PYTHONPATH=src .venv/bin/python -m maide.cli build
.venv/bin/python -m pytest -q
PYTHONPATH=src .venv/bin/python -m maide.cli pipeline
```

Needs bubblewrap, a Databricks CLI profile with access to the two serving endpoints, and `experiment.json`.
