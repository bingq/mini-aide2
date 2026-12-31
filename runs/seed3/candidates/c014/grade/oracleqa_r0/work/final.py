import math

def answer_all(questions, oracle):
    """
    An improved Bayesian agent using a joint (Correct, Distractor) model and
    Expected Information Gain (EIG) per unit cost to optimize action selection.
    Includes 'careful' ask in the EIG evaluation.
    """
    n_questions = len(questions)
    ASK_P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    V_TRUE_CORRECT = 0.85
    V_TRUE_WRONG = 0.3
    P_FIXED_DISTRACTOR = 0.6
    
    states = [(c, d) for c in range(10) for d in range(10) if c != d]
    
    beliefs = []
    for q in questions:
        beliefs.append({
            "id": q["id"],
            "diff": q["difficulty"],
            "probs": {state: 1.0 / 90.0 for state in states},
        })

    def get_marginal(b_probs):
        marginal = [0.0] * 10
        for (c, d), p in b_probs.items():
            marginal[c] += p
        return marginal

    def get_entropy(marginal):
        return -sum(p * math.log(p + 1e-18) for p in marginal if p > 0)

    def update_ask(probs, diff, res, mode):
        p_c = ASK_P_CORRECT[mode][diff]
        new_probs = {}
        total = 0
        for (c, d) in states:
            if res == c:
                likelihood = p_c
            elif res == d:
                likelihood = (1.0 - p_c) * P_FIXED_DISTRACTOR
            else:
                # 8 other possible wrong answers (excluding c and d)
                likelihood = (1.0 - p_c) * (1.0 - P_FIXED_DISTRACTOR) / 8.0
            val = probs[(c, d)] * likelihood
            new_probs[(c, d)] = val
            total += val
        if total == 0: return probs
        return {s: v / total for s, v in new_probs.items()}

    def update_verify(probs, res_bool, candidate):
        new_probs = {}
        total = 0
        for (c, d) in states:
            if c == candidate:
                likelihood = V_TRUE_CORRECT if res_bool else (1.0 - V_TRUE_CORRECT)
            else:
                likelihood = V_TRUE_WRONG if res_bool else (1.0 - V_TRUE_WRONG)
            val = probs[(c, d)] * likelihood
            new_probs[(c, d)] = val
            total += val
        if total == 0: return probs
        return {s: v / total for s, v in new_probs.items()}

    # Pass 1: Initial baseline - use fast for all to maximize refinement budget
    for b in beliefs:
        try:
            if oracle.remaining() >= 1:
                res = oracle.ask(b["id"], "fast")
                b["probs"] = update_ask(b["probs"], b["diff"], res, "fast")
        except: break

    # Pass 2: EIG-based refinement
    while oracle.remaining() > 0:
        best_action = None
        max_eig_per_cost = -1
        
        # Evaluate a subset of questions to stay within time limits
        candidates = sorted(beliefs, key=lambda x: max(get_marginal(x["probs"])))[:20]
        
        for b in candidates:
            m = get_marginal(b["probs"])
            current_ent = get_entropy(m)
            best_c = m.index(max(m))
            
            # 1. Evaluate Verify (Cost 1)
            p_true = m[best_c] * V_TRUE_CORRECT + (1 - m[best_c]) * V_TRUE_WRONG
            ent_if_true = get_entropy(get_marginal(update_verify(b["probs"], True, best_c)))
            ent_if_false = get_entropy(get_marginal(update_verify(b["probs"], False, best_c)))
            eig_v = current_ent - (p_true * ent_if_true + (1 - p_true) * ent_if_false)
            if eig_v / 1.0 > max_eig_per_cost:
                max_eig_per_cost = eig_v / 1.0
                best_action = ("verify", b, best_c)

            # 2. Evaluate Asks (Fast: Cost 1, Careful: Cost 3)
            for mode in ["fast", "careful"]:
                cost = 1 if mode == "fast" else 3
                if oracle.remaining() >= cost:
                    eig_a = 0
                    p_c_ask = ASK_P_CORRECT[mode][b["diff"]]
                    for res in range(10):
                        p_res = 0
                        for (c, d) in states:
                            if res == c:
                                lik = p_c_ask
                            elif res == d:
                                lik = (1.0 - p_c_ask) * P_FIXED_DISTRACTOR
                            else:
                                lik = (1.0 - p_c_ask) * (1.0 - P_FIXED_DISTRACTOR) / 8.0
                            p_res += b["probs"][(c, d)] * lik
                        
                        if p_res > 1e-7:
                            ent_res = get_entropy(get_marginal(update_ask(b["probs"], b["diff"], res, mode)))
                            eig_a += p_res * (current_ent - ent_res)
                    
                    if eig_a / cost > max_eig_per_cost:
                        max_eig_per_cost = eig_a / cost
                        best_action = ("ask", b, mode)

        if not best_action or max_eig_per_cost < 0.005: break
        
        try:
            act_type, b, val = best_action
            if act_type == "verify":
                b["probs"] = update_verify(b["probs"], oracle.verify(b["id"], val), val)
            else:
                b["probs"] = update_ask(b["probs"], b["diff"], oracle.ask(b["id"], val), val)
        except: break

    results = {}
    for b in beliefs:
        m = get_marginal(b["probs"])
        results[b["id"]] = m.index(max(m))
    return results
