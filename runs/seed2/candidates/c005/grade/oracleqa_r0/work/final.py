import math

def answer_all(questions, oracle):
    """
    An advanced Bayesian agent that uses Expected Entropy Reduction (EER) 
    per unit cost to dynamically allocate the budget across questions.
    """
    # Oracle probabilities
    acc_map = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_T_C = 0.85
    P_V_T_W = 0.30

    # State: (correct_answer, distractor_answer) where c != d.
    states = [(c, d) for c in range(10) for d in range(10) if c != d]
    
    # Initialize priors: P(C=c, D=d) = 1/90
    probs = {q["id"]: [1.0 / 90.0] * 90 for q in questions}
    q_map = {q["id"]: q for q in questions}

    def get_marginal(qid):
        marginal = [0.0] * 10
        for i, (c, d) in enumerate(states):
            marginal[c] += probs[qid][i]
        return marginal

    def get_entropy(marginal):
        ent = 0.0
        for p in marginal:
            if p > 1e-9:
                ent -= p * math.log2(p)
        return ent

    def get_posterior_ask(qid, mode, result):
        diff = q_map[qid]["difficulty"]
        p_corr = acc_map[mode][diff]
        p_wrong = 1.0 - p_corr
        
        current_p = probs[qid]
        new_p = [0.0] * 90
        total = 0.0
        for i, (c, d) in enumerate(states):
            if result == c:
                likelihood = p_corr
            elif result == d:
                likelihood = p_wrong * 0.6
            else:
                likelihood = p_wrong * 0.4 / 8.0
            val = current_p[i] * likelihood
            new_p[i] = val
            total += val
        
        if total > 0:
            return [v / total for v in new_p]
        return current_p

    def get_posterior_verify(qid, answer, result):
        current_p = probs[qid]
        new_p = [0.0] * 90
        total = 0.0
        for i, (c, d) in enumerate(states):
            if c == answer:
                likelihood = P_V_T_C if result else (1.0 - P_V_T_C)
            else:
                likelihood = P_V_T_W if result else (1.0 - P_V_T_W)
            val = current_p[i] * likelihood
            new_p[i] = val
            total += val
            
        if total > 0:
            return [v / total for v in new_p]
        return current_p

    # Pre-calculate initial fast asks to establish a baseline
    for q in questions:
        if oracle.remaining() >= 1:
            try:
                res = oracle.ask(q["id"], "fast")
                probs[q["id"]] = get_posterior_ask(q["id"], "fast", res)
            except: break

    # Dynamic Allocation Loop
    while oracle.remaining() >= 1:
        best_action = None
        max_eer_per_cost = -1.0
        
        current_budget = oracle.remaining()

        for q in questions:
            qid = q["id"]
            diff = q["difficulty"]
            marginal = get_marginal(qid)
            current_ent = get_entropy(marginal)
            if current_ent < 0.05: continue # Already very confident

            # Evaluate "fast" ask (cost 1)
            if current_budget >= 1:
                eer = 0.0
                p_corr = acc_map["fast"][diff]
                p_wrong = 1.0 - p_corr
                for res in range(10):
                    # P(result) = sum_{c,d} P(result|c,d) * P(c,d)
                    p_res = 0.0
                    for i, (c, d) in enumerate(states):
                        if res == c: lik = p_corr
                        elif res == d: lik = p_wrong * 0.6
                        else: lik = p_wrong * 0.4 / 8.0
                        p_res += lik * probs[qid][i]
                    
                    if p_res > 1e-6:
                        post_p = get_posterior_ask(qid, "fast", res)
                        post_m = [0.0] * 10
                        for i, (c, d) in enumerate(states): post_m[c] += post_p[i]
                        eer += p_res * (current_ent - get_entropy(post_m))
                
                if eer / 1.0 > max_eer_per_cost:
                    max_eer_per_cost = eer / 1.0
                    best_action = (qid, "fast")

            # Evaluate "careful" ask (cost 3)
            if current_budget >= 3:
                eer = 0.0
                p_corr = acc_map["careful"][diff]
                p_wrong = 1.0 - p_corr
                for res in range(10):
                    p_res = 0.0
                    for i, (c, d) in enumerate(states):
                        if res == c: lik = p_corr
                        elif res == d: lik = p_wrong * 0.6
                        else: lik = p_wrong * 0.4 / 8.0
                        p_res += lik * probs[qid][i]
                    if p_res > 1e-6:
                        post_p = get_posterior_ask(qid, "careful", res)
                        post_m = [0.0] * 10
                        for i, (c, d) in enumerate(states): post_m[c] += post_p[i]
                        eer += p_res * (current_ent - get_entropy(post_m))
                
                if eer / 3.0 > max_eer_per_cost:
                    max_eer_per_cost = eer / 3.0
                    best_action = (qid, "careful")

            # Evaluate "verify" (cost 1)
            if current_budget >= 1:
                best_ans = marginal.index(max(marginal))
                # P(True) = P(V|C)*P(C=best) + P(V|W)*P(C!=best)
                p_c_best = marginal[best_ans]
                p_true = p_c_best * P_V_T_C + (1.0 - p_c_best) * P_V_T_W
                
                eer = 0.0
                # Outcome: True
                if p_true > 1e-6:
                    post_p = get_posterior_verify(qid, best_ans, True)
                    post_m = [0.0] * 10
                    for i, (c, d) in enumerate(states): post_m[c] += post_p[i]
                    eer += p_true * (current_ent - get_entropy(post_m))
                # Outcome: False
                if (1.0 - p_true) > 1e-6:
                    post_p = get_posterior_verify(qid, best_ans, False)
                    post_m = [0.0] * 10
                    for i, (c, d) in enumerate(states): post_m[c] += post_p[i]
                    eer += (1.0 - p_true) * (current_ent - get_entropy(post_m))
                
                if eer / 1.0 > max_eer_per_cost:
                    max_eer_per_cost = eer / 1.0
                    best_action = (qid, "verify", best_ans)

        if not best_action or max_eer_per_cost < 0.001:
            break
            
        try:
            if best_action[1] == "verify":
                res = oracle.verify(best_action[0], best_action[2])
                probs[best_action[0]] = get_posterior_verify(best_action[0], best_action[2], res)
            else:
                res = oracle.ask(best_action[0], best_action[1])
                probs[best_action[0]] = get_posterior_ask(best_action[0], best_action[1], res)
        except: break

    final_answers = {}
    for q in questions:
        m = get_marginal(q["id"])
        final_answers[q["id"]] = m.index(max(m))
    return final_answers
