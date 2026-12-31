import collections

def answer_all(questions, oracle):
    # Oracle parameters
    P_ASK = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_CORR = 0.85
    P_V_WRONG = 0.3

    # State: joint distribution of (Correct Answer, Distractor)
    # 10 choices for C, 9 choices for D (D != C) = 90 states
    states = {}
    for q in questions:
        qid = q["id"]
        dist = {}
        for c in range(10):
            for d in range(10):
                if c != d:
                    dist[(c, d)] = 1.0 / 90.0
        states[qid] = {"dist": dist, "difficulty": q["difficulty"]}

    def get_marginal_c(dist):
        marginal = [0.0] * 10
        for (c, d), p in dist.items():
            marginal[c] += p
        return marginal

    def get_updated_dist_ask(dist, difficulty, mode, obs):
        p_corr = P_ASK[mode][difficulty]
        new_dist = {}
        for (c, d), p in dist.items():
            if obs == c:
                likelihood = p_corr
            elif obs == d:
                likelihood = (1 - p_corr) * 0.6
            else:
                likelihood = (1 - p_corr) * 0.4 / 8.0
            new_dist[(c, d)] = p * likelihood
        total = sum(new_dist.values())
        if total > 0:
            for k in new_dist: new_dist[k] /= total
        return new_dist

    def get_updated_dist_verify(dist, ans, obs_bool):
        new_dist = {}
        for (c, d), p in dist.items():
            if ans == c:
                likelihood = P_V_CORR if obs_bool else (1 - P_V_CORR)
            else:
                likelihood = P_V_WRONG if obs_bool else (1 - P_V_WRONG)
            new_dist[(c, d)] = p * likelihood
        total = sum(new_dist.values())
        if total > 0:
            for k in new_dist: new_dist[k] /= total
        return new_dist

    # Initial pass: Fast query for everyone to get a baseline
    for q in questions:
        if oracle.remaining() >= 1:
            try:
                ans = oracle.ask(q["id"], "fast")
                states[q["id"]]["dist"] = get_updated_dist_ask(states[q["id"]]["dist"], q["difficulty"], "fast", ans)
            except: break

    # Refinement pass: Expected Improvement per Cost
    while oracle.remaining() > 0:
        best_action = None # (qid, type, arg, expected_gain_per_cost)
        max_egpc = -1.0
        
        for qid, s in states.items():
            m = get_marginal_c(s["dist"])
            current_conf = max(m)
            if current_conf > 0.999: continue
            
            best_ans = m.index(current_conf)
            
            # Evaluate Verify
            if oracle.remaining() >= 1:
                p_true = current_conf * P_V_CORR + (1 - current_conf) * P_V_WRONG
                d_true = get_updated_dist_verify(s["dist"], best_ans, True)
                d_false = get_updated_dist_verify(s["dist"], best_ans, False)
                conf_true = max(get_marginal_c(d_true))
                conf_false = max(get_marginal_c(d_false))
                expected_gain = (p_true * conf_true + (1 - p_true) * conf_false) - current_conf
                if expected_gain / 1.0 > max_egpc:
                    max_egpc = expected_gain / 1.0
                    best_action = (qid, "verify", best_ans)

            # Evaluate Ask Fast/Careful
            for mode, cost in [("fast", 1), ("careful", 3)]:
                if oracle.remaining() >= cost:
                    expected_conf = 0.0
                    p_corr = P_ASK[mode][s["difficulty"]]
                    for obs in range(10):
                        # Probability of observing 'obs'
                        p_obs = 0.0
                        for (c, d), p in s["dist"].items():
                            if obs == c: p_obs += p * p_corr
                            elif obs == d: p_obs += p * (1 - p_corr) * 0.6
                            else: p_obs += p * (1 - p_corr) * 0.4 / 8.0
                        
                        if p_obs > 1e-6:
                            d_new = get_updated_dist_ask(s["dist"], s["difficulty"], mode, obs)
                            expected_conf += p_obs * max(get_marginal_c(d_new))
                    
                    expected_gain = expected_conf - current_conf
                    if expected_gain / cost > max_egpc:
                        max_egpc = expected_gain / cost
                        best_action = (qid, "ask", mode)

        if not best_action or max_egpc <= 0: break
        
        qid, atype, aarg = best_action
        try:
            if atype == "verify":
                res = oracle.verify(qid, aarg)
                states[qid]["dist"] = get_updated_dist_verify(states[qid]["dist"], aarg, res)
            else:
                res = oracle.ask(qid, aarg)
                states[qid]["dist"] = get_updated_dist_ask(states[qid]["dist"], states[qid]["difficulty"], aarg, res)
        except: break

    results = {}
    for qid in states:
        m = get_marginal_c(states[qid]["dist"])
        results[qid] = m.index(max(m))
    return results
