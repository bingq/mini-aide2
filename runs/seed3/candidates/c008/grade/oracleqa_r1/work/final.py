import math

def answer_all(questions, oracle):
    # Oracle performance constants
    P_ASK = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_CORRECT = 0.85
    P_V_WRONG = 0.3
    P_DISTRACTOR_IF_WRONG = 0.6

    # Initialize state: Joint distribution over (correct_answer, distractor)
    # Total 90 pairs. Initial probability 1/90 for each.
    state = {}
    for q in questions:
        qid = q["id"]
        pairs = []
        for c in range(10):
            for d in range(10):
                if c == d: continue
                pairs.append({"c": c, "d": d, "p": 1.0 / 90.0})
        state[qid] = {
            "pairs": pairs,
            "difficulty": q["difficulty"],
            "id": qid
        }

    def get_marginal_probs(q_state):
        probs = [0.0] * 10
        for pair in q_state["pairs"]:
            probs[pair["c"]] += pair["p"]
        return probs

    def get_entropy(probs):
        return -sum(p * math.log(p + 1e-12) for p in probs if p > 0)

    def update_ask(pairs, answer, mode, diff):
        p_corr = P_ASK[mode][diff]
        p_err = 1.0 - p_corr
        new_pairs = [dict(p) for p in pairs]
        for pair in new_pairs:
            c, d = pair["c"], pair["d"]
            if answer == c:
                likelihood = p_corr
            elif answer == d:
                likelihood = p_err * (P_DISTRACTOR_IF_WRONG + (1 - P_DISTRACTOR_IF_WRONG) * (1.0 / 9.0))
            else:
                likelihood = p_err * ((1 - P_DISTRACTOR_IF_WRONG) * (1.0 / 9.0))
            pair["p"] *= likelihood
        total = sum(p["p"] for p in new_pairs)
        if total > 0:
            for p in new_pairs: p["p"] /= total
        return new_pairs

    def update_verify(pairs, answer, result):
        new_pairs = [dict(p) for p in pairs]
        for pair in new_pairs:
            c = pair["c"]
            if c == answer:
                likelihood = P_V_CORRECT if result else (1.0 - P_V_CORRECT)
            else:
                likelihood = P_V_WRONG if result else (1.0 - P_V_WRONG)
            pair["p"] *= likelihood
        total = sum(p["p"] for p in new_pairs)
        if total > 0:
            for p in new_pairs: p["p"] /= total
        return new_pairs

    # Initial round: Establish baseline for all questions
    for qid in state:
        if oracle.remaining() < 1: break
        q_state = state[qid]
        mode = "careful" if q_state["difficulty"] == 3 and oracle.remaining() >= 30 else "fast"
        try:
            ans = oracle.ask(qid, mode)
            state[qid]["pairs"] = update_ask(q_state["pairs"], ans, mode, q_state["difficulty"])
        except: break

    # Iterative refinement using EIG per cost
    while oracle.remaining() >= 1:
        best_action = None
        max_eig_per_cost = -1.0
        
        for qid in state:
            q_state = state[qid]
            probs = get_marginal_probs(q_state)
            current_entropy = get_entropy(probs)
            if max(probs) > 0.998: continue
            
            # Evaluate Verify
            best_ans = probs.index(max(probs))
            p_v_true = probs[best_ans] * P_V_CORRECT + (1 - probs[best_ans]) * P_V_WRONG
            
            s_true = update_verify(q_state["pairs"], best_ans, True)
            s_false = update_verify(q_state["pairs"], best_ans, False)
            e_true = get_entropy(get_marginal_probs({"pairs": s_true}))
            e_false = get_entropy(get_marginal_probs({"pairs": s_false}))
            
            eig_v = current_entropy - (p_v_true * e_true + (1 - p_v_true) * e_false)
            if eig_v / 1.0 > max_eig_per_cost:
                max_eig_per_cost = eig_v / 1.0
                best_action = ("verify", qid, best_ans)

            # Evaluate Fast Ask
            if oracle.remaining() >= 1:
                expected_e_ask = 0
                diff = q_state["difficulty"]
                for ans_val in range(10):
                    # Probability of observing ans_val
                    p_ans = 0
                    for pair in q_state["pairs"]:
                        c, d = pair["c"], pair["d"]
                        if ans_val == c: lik = P_ASK["fast"][diff]
                        elif ans_val == d: lik = (1-P_ASK["fast"][diff]) * (P_DISTRACTOR_IF_WRONG + (1-P_DISTRACTOR_IF_WRONG)/9.0)
                        else: lik = (1-P_ASK["fast"][diff]) * ((1-P_DISTRACTOR_IF_WRONG)/9.0)
                        p_ans += pair["p"] * lik
                    
                    if p_ans > 1e-6:
                        s_next = update_ask(q_state["pairs"], ans_val, "fast", diff)
                        expected_e_ask += p_ans * get_entropy(get_marginal_probs({"pairs": s_next}))
                
                eig_a = current_entropy - expected_e_ask
                if eig_a / 1.0 > max_eig_per_cost:
                    max_eig_per_cost = eig_a / 1.0
                    best_action = ("ask", qid, "fast")

        if not best_action or max_eig_per_cost <= 0: break
        
        try:
            type, qid, val = best_action
            if type == "verify":
                res = oracle.verify(qid, val)
                state[qid]["pairs"] = update_verify(state[qid]["pairs"], val, res)
            else:
                ans = oracle.ask(qid, val)
                state[qid]["pairs"] = update_ask(state[qid]["pairs"], ans, val, state[qid]["difficulty"])
        except: break

    results = {qid: get_marginal_probs(state[qid]).index(max(get_marginal_probs(state[qid]))) for qid in state}
    return results
