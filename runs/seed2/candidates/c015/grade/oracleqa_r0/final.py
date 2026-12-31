import math

def answer_all(questions, oracle):
    # Constants based on oracle description
    # P(correct | mode, difficulty)
    P_ASK = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # P(verify=True | correct) = 0.85, P(verify=True | wrong) = 0.3
    P_V_CORRECT = 0.85
    P_V_WRONG = 0.3
    P_DISTRACTOR_IF_WRONG = 0.6
    
    # State for each question: 
    # probs[c][d] is the probability that c is the correct answer and d is the distractor.
    # Since c != d, we have 10 * 9 = 90 possible pairs.
    states = {}
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        # Initial prior: uniform over all c, d where c != d
        p = {}
        for c in range(10):
            for d in range(10):
                if c == d: continue
                p[(c, d)] = 1.0 / 90.0
        states[qid] = {"probs": p, "diff": diff, "id": qid}

    def update_ask(state, mode, result):
        new_probs = {}
        total = 0
        p_correct_val = P_ASK[mode][state["diff"]]
        for (c, d), prob in state["probs"].items():
            # Likelihood L(result | c, d)
            if result == c:
                likelihood = p_correct_val
            elif result == d:
                # Wrong, and it is the distractor (0.6) or random (0.4 * 1/9)
                likelihood = (1 - p_correct_val) * (P_DISTRACTOR_IF_WRONG + (1 - P_DISTRACTOR_IF_WRONG) / 9.0)
            else:
                # Wrong, not the distractor, must be the 0.4 random chance
                likelihood = (1 - p_correct_val) * ((1 - P_DISTRACTOR_IF_WRONG) / 9.0)
            
            new_val = prob * likelihood
            new_probs[(c, d)] = new_val
            total += new_val
        
        if total > 0:
            for k in new_probs: new_probs[k] /= total
            state["probs"] = new_probs

    def update_verify(state, answer, result):
        new_probs = {}
        total = 0
        for (c, d), prob in state["probs"].items():
            # Likelihood L(result | c, d)
            is_correct = (answer == c)
            if result: # Oracle said True
                likelihood = P_V_CORRECT if is_correct else P_V_WRONG
            else: # Oracle said False
                likelihood = (1 - P_V_CORRECT) if is_correct else (1 - P_V_WRONG)
            
            new_val = prob * likelihood
            new_probs[(c, d)] = new_val
            total += new_val
        
        if total > 0:
            for k in new_probs: new_probs[k] /= total
            state["probs"] = new_probs

    def get_best_info(state):
        # Marginalize to find P(c)
        c_probs = [0.0] * 10
        for (c, d), p in state["probs"].items():
            c_probs[c] += p
        best_c = 0
        max_p = -1.0
        for c in range(10):
            if c_probs[c] > max_p:
                max_p = c_probs[c]
                best_c = c
        return best_c, max_p

    # 1. Initial Pass: Ask every question once in fast mode
    for q in questions:
        qid = q["id"]
        try:
            if oracle.remaining() >= 1:
                res = oracle.ask(qid, "fast")
                update_ask(states[qid], "fast", res)
        except:
            break

    # 2. Refinement Pass: Spend remaining budget greedily
    # We prioritize questions with lower difficulty and lower current confidence
    while True:
        try:
            rem = oracle.remaining()
            if rem < 1:
                break
            
            best_q = None
            best_gain = -1
            best_action = None
            
            for qid in states:
                state = states[qid]
                c, p = get_best_info(state)
                if p > 0.98: continue # Already confident enough
                
                # Heuristic: gain is (1-p) / difficulty
                gain = (1.0 - p) / state["diff"]
                if gain > best_gain:
                    best_gain = gain
                    best_q = qid
            
            if best_q is None:
                break
            
            # Choose action based on budget
            if rem >= 3 and states[best_q]["diff"] >= 2:
                res = oracle.ask(best_q, "careful")
                update_ask(states[best_q], "careful", res)
            elif rem >= 1:
                # If we have a very likely candidate, verify it
                c, p = get_best_info(states[best_q])
                if p > 0.5:
                    res = oracle.verify(best_q, c)
                    update_verify(states[best_q], c, res)
                else:
                    res = oracle.ask(best_q, "fast")
                    update_ask(states[best_q], "fast", res)
            else:
                break
        except:
            break

    # Final answers
    results = {}
    for q in questions:
        qid = q["id"]
        c, p = get_best_info(states[qid])
        results[qid] = c
    return results
