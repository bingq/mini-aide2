import numpy as np

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    # Constants for the oracle's performance
    # P(correct) for modes "fast" and "careful" by difficulty 1, 2, 3
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_VERIFY_TRUE_GIVEN_CORRECT = 0.85
    P_VERIFY_TRUE_GIVEN_WRONG = 0.3
    P_DISTRACTOR_IF_WRONG = 0.6
    P_RANDOM_IF_WRONG = 0.4

    results = {}
    states = {}

    # Initialize joint probability P(Correct=i, Distractor=j) for each question
    # i, j in 0..9, i != j. Total 90 pairs.
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        # Joint distribution: 10x10 matrix where [i, j] is P(C=i, D=j)
        prob_matrix = np.ones((10, 10)) / 90.0
        np.fill_diagonal(prob_matrix, 0)
        states[qid] = {
            "prob": prob_matrix,
            "diff": diff,
            "id": qid,
            "done": False
        }

    def update_ask(state, mode, observed_ans):
        p_c = P_CORRECT[mode][state["diff"]]
        p_w = 1.0 - p_c
        
        new_prob = np.zeros((10, 10))
        for c in range(10):
            for d in range(10):
                if c == d: continue
                # Likelihood P(obs | C=c, D=d)
                # If obs == c: p_c + p_w * 0.4 * 0.1
                # If obs == d: p_w * (0.6 + 0.4 * 0.1)
                # If obs == else: p_w * 0.4 * 0.1
                if observed_ans == c:
                    likelihood = p_c + p_w * P_RANDOM_IF_WRONG * 0.1
                elif observed_ans == d:
                    likelihood = p_w * (P_DISTRACTOR_IF_WRONG + P_RANDOM_IF_WRONG * 0.1)
                else:
                    likelihood = p_w * P_RANDOM_IF_WRONG * 0.1
                
                new_prob[c, d] = state["prob"][c, d] * likelihood
        
        sum_p = np.sum(new_prob)
        if sum_p > 0:
            state["prob"] = new_prob / sum_p

    def update_verify(state, ans, result):
        new_prob = np.zeros((10, 10))
        for c in range(10):
            for d in range(10):
                if c == d: continue
                if result: # Oracle said True
                    likelihood = P_VERIFY_TRUE_GIVEN_CORRECT if c == ans else P_VERIFY_TRUE_GIVEN_WRONG
                else: # Oracle said False
                    likelihood = (1 - P_VERIFY_TRUE_GIVEN_CORRECT) if c == ans else (1 - P_VERIFY_TRUE_GIVEN_WRONG)
                
                new_prob[c, d] = state["prob"][c, d] * likelihood
        
        sum_p = np.sum(new_prob)
        if sum_p > 0:
            state["prob"] = new_prob / sum_p

    def get_best(state):
        # Marginal probability of each answer being correct
        marginal_c = np.sum(state["prob"], axis=1)
        best_ans = np.argmax(marginal_c)
        return best_ans, marginal_c[best_ans]

    # Main loop: process questions until budget is tight or confidence is high
    active_qids = [q["id"] for q in questions]
    
    # Heuristic: 5 units per question. We use a simple round-robin or priority queue.
    while active_qids and oracle.remaining() >= 1:
        # Sort by confidence (ascending) to work on uncertain ones
        active_qids.sort(key=lambda qid: get_best(states[qid])[1])
        
        qid = active_qids[0]
        state = states[qid]
        best_ans, confidence = get_best(state)
        
        # Stopping criterion
        if confidence > 0.96 or oracle.remaining() < 1:
            results[qid] = int(best_ans)
            active_qids.pop(0)
            continue

        try:
            # Strategy: If we have a decent candidate, verify it. Otherwise, ask.
            if confidence > 0.4 and oracle.remaining() >= 1:
                res = oracle.verify(qid, int(best_ans))
                update_verify(state, best_ans, res)
            elif oracle.remaining() >= 1:
                # Use "fast" to get more data points per budget
                ans = oracle.ask(qid, "fast")
                update_ask(state, "fast", ans)
            else:
                results[qid] = int(best_ans)
                active_qids.pop(0)
        except Exception: # BudgetError
            break

    # Final pass for any remaining questions
    for qid in active_qids:
        best_ans, _ = get_best(states[qid])
        results[qid] = int(best_ans)
    
    # Ensure all questions have an answer
    for q in questions:
        if q["id"] not in results:
            results[q["id"]] = int(np.argmax(np.sum(states[q["id"]]["prob"], axis=1)))

    return results
