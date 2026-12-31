import numpy as np

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    # Constants for the oracle model
    P_ASK = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_VERIFY_CORRECT = 0.85
    P_VERIFY_WRONG = 0.30
    P_DISTRACTOR_IF_WRONG = 0.6
    
    num_questions = len(questions)
    # State: probs[q_idx][c][d] where c is correct answer, d is distractor
    # c in 0-9, d in 0-9, c != d. Total 90 states per question.
    states = []
    for q in questions:
        p = np.zeros((10, 10))
        for c in range(10):
            for d in range(10):
                if c != d:
                    p[c, d] = 1.0 / 90.0
        states.append(p)

    def update_ask(q_idx, mode, answer):
        diff = questions[q_idx]["difficulty"]
        p_corr = P_ASK[mode][diff]
        p_wrong = 1.0 - p_corr
        
        new_p = np.zeros((10, 10))
        for c in range(10):
            for d in range(10):
                if c == d: continue
                if answer == c:
                    likelihood = p_corr
                elif answer == d:
                    likelihood = p_wrong * (P_DISTRACTOR_IF_WRONG + (1 - P_DISTRACTOR_IF_WRONG) / 9)
                else:
                    likelihood = p_wrong * ((1 - P_DISTRACTOR_IF_WRONG) / 9)
                new_p[c, d] = states[q_idx][c, d] * likelihood
        
        sum_p = np.sum(new_p)
        if sum_p > 0:
            states[q_idx] = new_p / sum_p

    def update_verify(q_idx, answer, result):
        new_p = np.zeros((10, 10))
        for c in range(10):
            for d in range(10):
                if c == d: continue
                if answer == c:
                    likelihood = P_VERIFY_CORRECT if result else (1 - P_VERIFY_CORRECT)
                else:
                    likelihood = P_VERIFY_WRONG if result else (1 - P_VERIFY_WRONG)
                new_p[c, d] = states[q_idx][c, d] * likelihood
        
        sum_p = np.sum(new_p)
        if sum_p > 0:
            states[q_idx] = new_p / sum_p

    def get_best(q_idx):
        c_probs = np.sum(states[q_idx], axis=1)
        best_c = np.argmax(c_probs)
        return best_c, c_probs[best_c]

    # Strategy: Iteratively improve the least confident questions
    active_q = list(range(num_questions))
    
    while oracle.remaining() > 0 and active_q:
        # Sort active questions by confidence (lowest first)
        active_q.sort(key=lambda idx: get_best(idx)[1])
        
        q_idx = active_q[0]
        qid = questions[q_idx]["id"]
        diff = questions[q_idx]["difficulty"]
        best_c, confidence = get_best(q_idx)
        
        # Stop working on this question if confidence is very high
        if confidence > 0.96:
            active_q.pop(0)
            continue

        try:
            rem = oracle.remaining()
            if confidence < 0.4:
                # Need initial info
                if diff == 1 and rem >= 1:
                    ans = oracle.ask(qid, "fast")
                    update_ask(q_idx, "fast", ans)
                elif diff >= 2 and rem >= 3:
                    ans = oracle.ask(qid, "careful")
                    update_ask(q_idx, "careful", ans)
                elif rem >= 1:
                    ans = oracle.ask(qid, "fast")
                    update_ask(q_idx, "fast", ans)
                else:
                    break
            else:
                # Verify the current best guess
                if rem >= 1:
                    res = oracle.verify(qid, int(best_c))
                    update_verify(q_idx, int(best_c), res)
                else:
                    break
        except Exception:
            break

    results = {}
    for i, q in enumerate(questions):
        best_c, _ = get_best(i)
        results[q["id"]] = int(best_c)
    
    return results
