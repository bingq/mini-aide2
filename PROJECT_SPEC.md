# Project: Mini-AIDE² — Recursive Self-Improvement of AI Research Agents on Databricks

(Pasted by the operator on 2026-12-30. Kept verbatim.)

## 1. Objective

Build a small-scale experimental environment on Databricks based on the paper:

**Recursive Self-Improvement of AI Research Agents**

https://arxiv.org/pdf/2609.26457

This is my third RSI research project, following STaR and Mini-Athanor.

Unlike Mini-Athanor, this project focuses on optimizing the **Agent Harness rather than model weights**.

Read the paper before implementing the system, particularly Sections 2.1, 2.2, 3.2–3.6 and Appendix A.

The goal is to reproduce the core experimental methodology, not the full eight-day experiment.

## 2. Architecture

Implement a bi-level optimization system consisting of two nested loops.

### Outer Loop

- Use a fixed, capable LLM as the outer-loop optimizer.
- Propose modifications to the current best inner-loop agent's source code.
- Review previous agent versions, evaluation scores, and experimental artifacts.
- Evaluate each proposed agent under identical constraints.
- Accept a candidate only when its aggregate private score exceeds the incumbent's recorded score.
- Preserve rejected candidates and their experimental results.
- Repeat autonomously within a predefined experiment budget.

### Inner Loop

Start with a minimal research agent, inspired by AIDE₀, containing:

- Draft operator
- Debug operator
- Improve operator
- Greedy search policy
- Basic experiment history management
- Reviewer mechanism
- Candidate solution selection

The agent should iteratively modify task code, execute it, observe public evaluation results, and select its final solution.

**The inner-loop agent's harness must be editable by the outer-loop agent.**

Both loops must use fixed underlying LLMs throughout each experiment.

## 3. Editable and Protected Components

Editable components:

- Search policy
- Exploration and exploitation strategies
- Drafting strategies
- Prompt construction
- Memory management
- Context compression
- Error diagnosis and recovery
- Final solution selection
- Reviewer implementation

Protected components:

- Private evaluation functions and datasets
- Budget enforcement
- Outer-loop acceptance criteria
- Experiment orchestration
- External benchmarks
- Execution security controls

Run generated code in an isolated, least-privilege environment with execution timeouts, resource limits, and restricted filesystem and network access. Generated code must not have access to credentials or private evaluation data.

## 4. Benchmark Design

Initially use lightweight CPU-based tasks.

### Selection Benchmark

Include tasks from three families:

| Family | Example |
|---|---|
| ML Engineering | Improve classification or regression model performance |
| Heuristic Algorithm Engineering | TSP, bin packing, or scheduling optimization |
| Harness Engineering | Improve a toy agent's search or reasoning workflow |

Start with approximately 3–5 tasks.

Each task must have:

- Initial executable codebase
- Public evaluation metric
- Independent private evaluator
- Fixed execution and token budget
- Reproducible evaluation seeds

Normalize task scores before aggregation so that different task families have comparable influence.

### External Benchmarks

Prepare independent tasks that never influence outer-loop candidate selection.

Include:

- In-distribution tasks from familiar task families.
- Out-of-distribution tasks from a different domain.

For an inexpensive OOD experiment, consider numerical simulation or scientific-computing optimization.

Do not expose external benchmark results to the optimization loop.

## 5. Evaluation Methodology

Follow the paper's four equations and Algorithm 1.

- Equation 1: Inner-loop candidate generation.
- Equation 2: Aggregate private grading.
- Equation 3: Outer-loop agent generation.
- Equation 4: Incumbent selection.

Separate public optimization feedback from private evaluation.

Compare all agent versions under the same per-task budget, model configuration, and evaluation protocol.

Track:

- Public and private scores
- Aggregate agent grade
- Accepted and rejected rewrites
- Token consumption
- LLM costs
- Compute costs and execution time
- Number of experiments
- Prompt size over time
- Candidate execution failures
- Mean and standard error across independent runs

Where feasible, include a held-out reward-hacking test that compares proxy-metric improvements with actual downstream improvements.

## 6. Databricks Infrastructure

Use Databricks as the experiment orchestration and tracking platform.

| Component | Purpose |
|---|---|
| Lakeflow Jobs | Experiment orchestration and parallel evaluation |
| MLflow | Experiment tracking, metrics, costs, and artifacts |
| Delta Tables | Agent lineage, candidate scores, and experiment history |
| Unity Catalog Volumes | Persistent source snapshots and experimental artifacts |
| Model Serving or approved LLM API | Outer-loop and inner-loop model inference |
| Git | Source code version control |

Verify available compute resources, model endpoints, permissions, and storage locations before deployment.

Do not rely on notebooks or ephemeral cluster storage as the only location of important artifacts. Previous research environments were affected by workspace retention policies.

Implement checkpointing and experiment resume functionality.

## 7. Initial Experiment

Suggested starting configuration:

| Parameter | Initial target |
|---|---|
| Outer-loop proposals | 10–20 |
| Selection tasks | 3–5 |
| Initial validation | 1 seed for smoke testing |
| Scientific evaluation | At least 3 independent seeds |
| Compute | CPU-first |
| Target runtime | 4–8 hours |
| Budget | Configurable, with hard limits |

These are preliminary targets rather than guaranteed runtime estimates.

Run a smoke test and measure the actual cost of evaluating one candidate before starting the autonomous experiment.

## 8. Important Research Constraint

Do not pre-implement the improvements discovered by AIDE₈₅, including:

- UCB1 or Bandit-based strategy selection
- Periodic forking
- Advanced context compression
- Root-cause diagnosis requirements
- Adaptive strategy demotion

The initial agent should remain deliberately simple.

The purpose of this experiment is to determine whether the outer-loop agent can independently discover useful improvements.

Also include a no-rewrite baseline evaluated repeatedly to estimate how much apparent improvement could arise from evaluation noise alone.

## 9. Research Questions

### Phase 1: Feasibility

Can an autonomous outer-loop agent repeatedly improve the research efficiency of a simple inner-loop agent?

### Phase 2: Generalization

Do the accepted improvements transfer to unseen tasks and unfamiliar task domains?

### Phase 3: Behavioral Analysis

Does RSI improve context efficiency, execution reliability, or reward-hacking behavior without explicitly targeting these properties?

### Phase 4: Recursive Optimizer Improvement

Can a self-improved inner-loop agent subsequently serve as a more effective outer-loop optimizer under controlled evaluation?

## 10. Expected Deliverables

- Reusable Python research framework.
- Databricks deployment configuration.
- Initial inner-loop and outer-loop agents.
- Public and private benchmark evaluators.
- Secure candidate execution environment.
- Agent lineage and checkpoint management.
- Autonomous optimization workflow.
- MLflow experiment tracking.
- Replayable evaluation scripts.

Produce visualizations comparable to the paper:

- Incumbent score versus outer-loop iteration.
- All candidate scores and failed proposals.
- Accepted rewrite descriptions.
- External benchmark comparisons.
- Prompt length and cost evolution.
- Reward-hacking rate, if implemented.

## 11. Implementation Approach

First inspect the existing environment and propose the repository structure, architecture, benchmark design, execution isolation, and estimated cost.

Then implement incrementally:

1. Benchmark and verifier.
2. Initial inner-loop agent.
3. Baseline evaluation.
4. Outer-loop optimization.
5. Persistence and experiment tracking.
6. End-to-end smoke test.
7. Autonomous RSI experiment.

Do not launch an expensive or long-running experiment until the evaluation pipeline has been validated and the experiment budget has been explicitly approved.

Prioritize scientific validity, reproducibility, simplicity, and measurable improvement over engineering complexity.
