import math

def answer_all(questions, oracle):
    """
    A Bayesian adaptive agent that models the joint probability of the correct answer 
    and the fixed distractor, using a dynamic priority-based budget allocation.
    """
    # Constants from the problem description
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_DISTRACTOR_IF_WRONG = 0.6
    P_VERIFY_CORRECT = 0.85
    P_VERIFY_WRONG = 0.3

    # Initialize beliefs: P(Answer=a, Distractor=d)
    # 10 choices, Answer != Distractor => 90 states.
    beliefs = {}
    for q in questions:
        qid = q["id"]
        prob = 1.0 / 90.0
        state = {}
        for a in range(10):
            for d in range(10):
                if a == d: continue
                state[(a, d)] = prob
        beliefs[qid] = state

    def update_ask(qid, mode, result, diff):
        state = beliefs[qid]
        p_c = P_CORRECT[mode][diff]
        new_state = {}
        total = 0
        for (a, d), p in state.items():
            if result == a:
                likelihood = p_c
            elif result == d:
                likelihood = (1 - p_c) * P_DISTRACTOR_IF_WRONG
            else:
                likelihood = (1 - p_c) * (1 - P_DISTRACTOR_IF_WRONG) / 8.0
            new_val = p * likelihood
            new_state[(a, d)] = new_val
            total += new_val
        if total > 1e-12:
            for k in new_state: state[k] = new_state[k] / total

    def update_verify(qid, ans, result):
        state = beliefs[qid]
        new_state = {}
        total = 0
        for (a, d), p in state.items():
            if result: # Oracle said True
                likelihood = P_VERIFY_CORRECT if a == ans else P_VERIFY_WRONG
            else: # Oracle said False
                likelihood = (1 - P_VERIFY_CORRECT) if a == ans else (1 - P_VERIFY_WRONG)
            new_val = p * likelihood
            new_state[(a, d)] = new_val
            total += new_val
        if total > 1e-12:
            for k in new_state: state[k] = new_state[k] / total

    def get_best_answer(qid):
        ans_probs = [0.0] * 10
        for (a, d), p in beliefs[qid].items():
            ans_probs[a] += p
        best_a = 0
        max_p = -1.0
        for a in range(10):
            if ans_probs[a] > max_p:
                max_p = ans_probs[a]
                best_a = a
        return best_a, max_p

    # Initial Pass: Ensure every question has at least one observation
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        try:
            if oracle.remaining() < 1: break
            # Initial probe: Fast for easy/medium, Careful for hard
            mode = "fast" if diff < 3 else "careful"
            cost = 1 if mode == "fast" else 3
            if oracle.remaining() >= cost:
                res = oracle.ask(qid, mode)
                update_ask(qid, mode, res, diff)
        except:
            break

    # Dynamic Refinement Pass: Prioritize questions with low confidence
    while oracle.remaining() >= 1:
        # Find the question with the lowest confidence
        worst_qid = None
        worst_diff = None
        min_conf = 1.1
        
        for q in questions:
            _, conf = get_best_answer(q["id"])
            if conf < min_conf:
                min_conf = conf
                worst_qid = q["id"]
                worst_diff = q["difficulty"]
        
        if min_conf > 0.98: # Sufficiently confident across all questions
            break
            
        try:
            rem = oracle.remaining()
            best_a, conf = get_best_answer(worst_qid)
            
            # Decision logic for next action
            if rem >= 3 and conf < 0.4:
                # Very low confidence: get a high-quality signal
                res = oracle.ask(worst_qid, "careful")
                update_ask(worst_qid, "careful", res, worst_diff)
            elif rem >= 1 and conf < 0.8:
                # Moderate confidence: verify the current best guess
                v = oracle.verify(worst_qid, best_a)
                update_verify(worst_qid, best_a, v)
            elif rem >= 1:
                # High confidence but still the "worst": quick check
                v = oracle.verify(worst_qid, best_a)
                update_verify(worst_qid, best_a, v)
            else:
                break
        except:
            break

    # Final results
    results = {}
    for q in questions:
        ans, _ = get_best_answer(q["id"])
        results[q["id"]] = ans
        
    return results
