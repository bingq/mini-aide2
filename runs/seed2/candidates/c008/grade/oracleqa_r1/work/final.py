import math

def answer_all(questions, oracle):
    # P(correct | mode, difficulty)
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # P(verify=True | answer_is_correct)
    P_V_T_CORRECT = 0.85
    P_V_T_WRONG = 0.30
    
    # Joint distribution: P(C=i, D=j) for i, j in 0..9, i != j
    # Precompute states for speed
    states = [(i, j) for i in range(10) for j in range(10) if i != j]
    num_states = len(states)
    
    probs = {q["id"]: [1.0 / num_states] * num_states for q in questions}
    q_map = {q["id"]: q for q in questions}
    q_ids = [q["id"] for q in questions]

    def get_marginal_c(p_joint):
        marginal = [0.0] * 10
        for idx, (c, d) in enumerate(states):
            marginal[c] += p_joint[idx]
        return marginal

    def get_updated_probs_ask(qid, current_p, obs_ans, mode):
        diff = q_map[qid]["difficulty"]
        p_c = P_CORRECT[mode][diff]
        p_w = 1.0 - p_c
        new_p = [0.0] * num_states
        for idx, (c, d) in enumerate(states):
            if obs_ans == c:
                likelihood = p_c
            elif obs_ans == d:
                likelihood = p_w * 0.6
            else:
                likelihood = p_w * 0.4 / 8.0
            new_p[idx] = current_p[idx] * likelihood
        s = sum(new_p)
        if s > 0:
            return [p / s for p in new_p]
        return current_p

    def get_updated_probs_verify(current_p, obs_ans, result):
        p_v_c = P_V_T_CORRECT if result else (1.0 - P_V_T_CORRECT)
        p_v_w = P_V_T_WRONG if result else (1.0 - P_V_T_WRONG)
        new_p = [0.0] * num_states
        for idx, (c, d) in enumerate(states):
            likelihood = p_v_c if c == obs_ans else p_v_w
            new_p[idx] = current_p[idx] * likelihood
        s = sum(new_p)
        if s > 0:
            return [p / s for p in new_p]
        return current_p

    # Initial pass: Get one fast data point for every question to establish baseline
    for qid in q_ids:
        if oracle.remaining() < 1: break
        try:
            ans = oracle.ask(qid, "fast")
            probs[qid] = get_updated_probs_ask(qid, probs[qid], ans, "fast")
        except: break

    # Refinement pass: Expected Gain allocation
    while oracle.remaining() >= 1:
        best_q_action = None
        max_expected_gain_per_cost = -1.0
        
        rem = oracle.remaining()
        
        for qid in q_ids:
            current_p_joint = probs[qid]
            m = get_marginal_c(current_p_joint)
            current_max_p = max(m)
            
            # If we are already very confident, skip to save budget for harder questions
            if current_max_p > 0.99: continue
            
            best_ans = m.index(current_max_p)
            diff = q_map[qid]["difficulty"]
            
            # Evaluate "verify"
            if rem >= 1:
                p_v_true = current_max_p * P_V_T_CORRECT + (1.0 - current_max_p) * P_V_T_WRONG
                p_v_false = 1.0 - p_v_true
                
                p_if_true = max(get_marginal_c(get_updated_probs_verify(current_p_joint, best_ans, True)))
                p_if_false = max(get_marginal_c(get_updated_probs_verify(current_p_joint, best_ans, False)))
                
                gain = (p_v_true * p_if_true + p_v_false * p_if_false) - current_max_p
                # Heuristic: slightly favor lower confidence questions to distribute budget
                score = gain / 1.0
                if score > max_expected_gain_per_cost:
                    max_expected_gain_per_cost = score
                    best_q_action = (qid, "verify", best_ans)

            # Evaluate "fast"
            if rem >= 1:
                expected_p = 0.0
                p_c = P_CORRECT["fast"][diff]
                p_w = 1.0 - p_c
                for obs in range(10):
                    p_obs = 0.0
                    for idx, (c, d) in enumerate(states):
                        if obs == c: lik = p_c
                        elif obs == d: lik = p_w * 0.6
                        else: lik = p_w * 0.05
                        p_obs += current_p_joint[idx] * lik
                    
                    if p_obs > 1e-7:
                        p_if_obs = max(get_marginal_c(get_updated_probs_ask(qid, current_p_joint, obs, "fast")))
                        expected_p += p_obs * p_if_obs
                
                gain = expected_p - current_max_p
                score = gain / 1.0
                if score > max_expected_gain_per_cost:
                    max_expected_gain_per_cost = score
                    best_q_action = (qid, "fast", None)

            # Evaluate "careful"
            if rem >= 3:
                expected_p = 0.0
                p_c = P_CORRECT["careful"][diff]
                p_w = 1.0 - p_c
                for obs in range(10):
                    p_obs = 0.0
                    for idx, (c, d) in enumerate(states):
                        if obs == c: lik = p_c
                        elif obs == d: lik = p_w * 0.6
                        else: lik = p_w * 0.05
                        p_obs += current_p_joint[idx] * lik
                    if p_obs > 1e-7:
                        p_if_obs = max(get_marginal_c(get_updated_probs_ask(qid, current_p_joint, obs, "careful")))
                        expected_p += p_obs * p_if_obs
                
                gain = expected_p - current_max_p
                score = gain / 3.0
                if score > max_expected_gain_per_cost:
                    max_expected_gain_per_cost = score
                    best_q_action = (qid, "careful", None)

        if not best_q_action or max_expected_gain_per_cost <= 0.0001:
            break
            
        qid, act, val = best_q_action
        try:
            if act == "verify":
                res = oracle.verify(qid, val)
                probs[qid] = get_updated_probs_verify(probs[qid], val, res)
            else:
                ans = oracle.ask(qid, act)
                probs[qid] = get_updated_probs_ask(qid, probs[qid], ans, act)
        except: break

    results = {}
    for qid in q_ids:
        m = get_marginal_c(probs[qid])
        results[qid] = m.index(max(m))
    return results
