import numpy as np

def answer_all(questions, oracle):
    num_questions = len(questions)
    
    # Constants from problem description
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    V_TRUE_C = 0.85
    V_TRUE_W = 0.30

    # State: probs[q_idx] is a 10x10 matrix where [c, d] is P(Correct=c, Distractor=d)
    # c != d, so 90 valid states per question.
    probs = []
    for q in questions:
        p = np.ones((10, 10))
        np.fill_diagonal(p, 0)
        p /= p.sum()
        probs.append(p)

    def get_marginal_c(p):
        return np.sum(p, axis=1)

    def get_max_conf(p):
        return np.max(np.sum(p, axis=1))

    def get_ask_likelihood(diff, mode, obs):
        pc = P_CORRECT[mode][diff]
        pw = 1.0 - pc
        # P(obs | c, d)
        # If obs == c: pc
        # If obs == d: pw * (0.6 + 0.4/9)
        # Else: pw * (0.4/9)
        lik = np.full((10, 10), pw * (0.4 / 9.0))
        for c in range(10):
            for d in range(10):
                if c == d:
                    lik[c, d] = 0
                elif obs == c:
                    lik[c, d] = pc
                elif obs == d:
                    lik[c, d] = pw * (0.6 + 0.4 / 9.0)
        return lik

    def update_ask(p, diff, mode, obs):
        lik = get_ask_likelihood(diff, mode, obs)
        new_p = p * lik
        s = new_p.sum()
        return new_p / s if s > 0 else p

    def get_verify_likelihood(candidate, obs_bool):
        # P(V=obs_bool | c, d)
        lik = np.zeros((10, 10))
        p_v_if_c = V_TRUE_C if obs_bool else (1.0 - V_TRUE_C)
        p_v_if_w = V_TRUE_W if obs_bool else (1.0 - V_TRUE_W)
        for c in range(10):
            for d in range(10):
                if c == d: continue
                lik[c, d] = p_v_if_c if c == candidate else p_v_if_w
        return lik

    def update_verify(p, candidate, obs_bool):
        lik = get_verify_likelihood(candidate, obs_bool)
        new_p = p * lik
        s = new_p.sum()
        return new_p / s if s > 0 else p

    def calculate_eag(p, diff, action):
        current_max = get_max_conf(p)
        eag = 0
        if action in ["fast", "careful"]:
            pc = P_CORRECT[action][diff]
            pw = 1.0 - pc
            # Marginal probability of observing 'obs'
            # P(obs) = sum_{c,d} P(obs|c,d) * P(c,d)
            for obs in range(10):
                lik = get_ask_likelihood(diff, action, obs)
                p_obs = np.sum(p * lik)
                if p_obs > 1e-8:
                    new_p = (p * lik) / p_obs
                    eag += p_obs * (get_max_conf(new_p) - current_max)
        elif action == "verify":
            candidate = int(np.argmax(get_marginal_c(p)))
            p_marginal = get_marginal_c(p)
            p_c_is_cand = p_marginal[candidate]
            p_true = p_c_is_cand * V_TRUE_C + (1.0 - p_c_is_cand) * V_TRUE_W
            
            # Case True
            if p_true > 1e-8:
                lik_t = get_verify_likelihood(candidate, True)
                eag += p_true * (get_max_conf((p * lik_t) / p_true) - current_max)
            # Case False
            if (1.0 - p_true) > 1e-8:
                lik_f = get_verify_likelihood(candidate, False)
                eag += (1.0 - p_true) * (get_max_conf((p * lik_f) / (1.0 - p_true)) - current_max)
        return eag

    # Main loop: Greedy allocation based on Efficiency (EAG / Cost)
    while True:
        rem = oracle.remaining()
        if rem <= 0:
            break
            
        best_action = None
        best_q_idx = -1
        max_efficiency = -1e-9
        
        for i, q in enumerate(questions):
            p = probs[i]
            diff = q["difficulty"]
            conf = get_max_conf(p)
            if conf > 0.9995: continue
            
            # Evaluate possible actions
            for act_name, cost in [("fast", 1), ("verify", 1), ("careful", 3)]:
                if rem < cost: continue
                
                eag = calculate_eag(p, diff, act_name)
                # Heuristic: slightly favor questions we are already working on 
                # or those with lower current confidence to spread budget.
                efficiency = eag / cost
                if efficiency > max_efficiency:
                    max_efficiency = efficiency
                    best_action = act_name
                    best_q_idx = i
        
        if best_q_idx == -1 or max_efficiency <= 1e-7:
            break
            
        try:
            q_id = questions[best_q_idx]["id"]
            if best_action == "verify":
                candidate = int(np.argmax(get_marginal_c(probs[best_q_idx])))
                res = oracle.verify(q_id, candidate)
                probs[best_q_idx] = update_verify(probs[best_q_idx], candidate, res)
            else:
                res = oracle.ask(q_id, best_action)
                probs[best_q_idx] = update_ask(probs[best_q_idx], questions[best_q_idx]["difficulty"], best_action, res)
        except Exception:
            break

    results = {}
    for i, q in enumerate(questions):
        results[q["id"]] = int(np.argmax(get_marginal_c(probs[i])))
    return results
