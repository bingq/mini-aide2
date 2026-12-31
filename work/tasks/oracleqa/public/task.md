# Task: toy question-answering agent

`solution.py` is a small agent that answers multiple-choice questions (answers 0-9) by querying a
noisy model through an `oracle` object. Improve the agent. It must define

    answer_all(questions: list[dict], oracle) -> dict[str, int]

where each question is {"id": str, "difficulty": 1 | 2 | 3} and the result maps id -> answer.

Oracle API (see `oracle.py` for the exact simulation):
- `oracle.ask(qid, mode)` -> int, mode "fast" (cost 1) or "careful" (cost 3).
  P(correct): fast {1: 0.75, 2: 0.5, 3: 0.3}, careful {1: 0.9, 2: 0.7, 3: 0.5} by difficulty.
  A wrong answer is the question's fixed distractor with probability 0.6, otherwise random.
- `oracle.verify(qid, answer)` -> bool (cost 1): True with probability
  0.85 if the answer is correct, 0.3 if wrong.
- `oracle.remaining()` -> budget units left. The budget is 5 units per question,
  shared across all questions. A call that exceeds it raises `oracle.BudgetError`.

Metric (higher is better): accuracy. `public_eval.py` runs 60 public questions; the final agent
is scored on 300 hidden questions with a fresh oracle. Must finish within 60 seconds.
