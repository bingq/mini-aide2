import math

def answer_all(questions, oracle):
    # Constants from the oracle specification
    P_ASK_CORR = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_T_C = 0.85
    P_V_T_W = 0.3
    
    # State for each question
    q_states = {}
    for q in questions:
        q_states[q["id"]] = {
            "probs": [0.1] * 10,
            "diff": q["difficulty"],
            "id": q["id"],
            "spent": 0,
            "history": [] # list of (ans, mode)
        }

    def get_entropy(probs):
        return -sum(p * math.log2(p) for p in probs if p > 1e-9)

    def update_ask(probs, ans, mode, diff):
        p_c = P_ASK_CORR[mode][diff]
        # A wrong answer is the distractor with 0.6 prob, else random (0.4/9)
        # Since we don't know the distractor, we approximate:
        # P(ans | wrong) is higher if we've seen this 'ans' before.
        # For simplicity in the Bayesian update, we use a weighted average for P(ans|wrong)
        p_w = (1.0 - p_c) / 9.0
        
        new_probs = []
        for i in range(10):
            likelihood = p_c if i == ans else p_w
            new_probs.append(probs[i] * likelihood)
        
        s = sum(new_probs)
        return [p / s for p in new_probs] if s > 0 else probs

    def update_verify(probs, best_a, res):
        new_probs = []
        for i in range(10):
            if i == best_a:
                likelihood = P_V_T_C if res else (1 - P_V_T_C)
            else:
                likelihood = P_V_T_W if res else (1 - P_V_T_W)
            new_probs.append(probs[i] * likelihood)
        s = sum(new_probs)
        return [p / s for p in new_probs] if s > 0 else probs

    # Process questions iteratively while budget allows
    # We use a priority queue approach (simple list sort) to pick the most uncertain question
    active_qids = [q["id"] for q in questions]
    
    while active_qids and oracle.remaining() > 0:
        # Sort by entropy (highest uncertainty first)
        active_qids.sort(key=lambda qid: get_entropy(q_states[qid]["probs"]), reverse=True)
        
        qid = active_qids[0]
        state = q_states[qid]
        probs = state["probs"]
        best_p = max(probs)
        best_a = probs.index(best_p)
        
        # If very confident or spent too much on one question, move on
        if best_p > 0.96 or state["spent"] >= 12:
            active_qids.pop(0)
            continue

        try:
            # Strategy:
            # 1. If confidence is low, ask.
            # 2. If confidence is medium, verify.
            # 3. Use careful for high difficulty if budget permits.
            
            if best_p < 0.5:
                mode = "careful" if (state["diff"] >= 2 and oracle.remaining() > 10) else "fast"
                ans = oracle.ask(qid, mode)
                state["spent"] += (3 if mode == "careful" else 1)
                state["probs"] = update_ask(probs, ans, mode, state["diff"])
                state["history"].append(ans)
            else:
                res = oracle.verify(qid, best_a)
                state["spent"] += 1
                state["probs"] = update_verify(probs, best_a, res)
                
        except Exception: # BudgetError
            break

    # Final results
    results = {}
    for q in questions:
        probs = q_states[q["id"]]["probs"]
        results[q["id"]] = probs.index(max(probs))
    return results
