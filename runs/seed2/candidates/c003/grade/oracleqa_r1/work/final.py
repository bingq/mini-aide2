import numpy as np

def answer_all(questions, oracle):
    # Probabilities: P(correct | mode, difficulty)
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    # Initialize state for each question
    # We track P(Correct=c, Distractor=d) where c != d. Total 90 states.
    states = {}
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        # Uniform prior over 90 possible (c, d) pairs
        dist = np.ones((10, 10)) / 90.0
        np.fill_diagonal(dist, 0)
        states[qid] = {
            "dist": dist,
            "diff": diff,
            "id": qid
        }

    def get_best(dist):
        p_c = dist.sum(axis=1)
        best_ans = np.argmax(p_c)
        return int(best_ans), p_c[best_ans]

    def update_ask(dist, diff, mode, obs_a):
        p = P_CORRECT[mode][diff]
        new_dist = dist.copy()
        for c in range(10):
            for d in range(10):
                if c == d: continue
                if obs_a == c:
                    likelihood = p
                elif obs_a == d:
                    likelihood = (1 - p) * 0.6
                else:
                    likelihood = (1 - p) * 0.05 # (1-p) * 0.4 / 8
                new_dist[c, d] *= likelihood
        s = new_dist.sum()
        return new_dist / s if s > 0 else dist

    def update_verify(dist, ans, obs_v):
        p_true_if_c = 0.85
        p_true_if_not_c = 0.3
        new_dist = dist.copy()
        for c in range(10):
            is_correct = (c == ans)
            likelihood = p_true_if_c if is_correct else p_true_if_not_c
            if not obs_v:
                likelihood = 1.0 - likelihood
            new_dist[c, :] *= likelihood
        s = new_dist.sum()
        return new_dist / s if s > 0 else dist

    def calculate_eag(state, action_type, mode_or_ans=None):
        dist = state["dist"]
        diff = state["diff"]
        _, current_conf = get_best(dist)
        expected_conf = 0
        
        if action_type == "ask":
            mode = mode_or_ans
            p_c = dist.sum(axis=1)
            p_correct = P_CORRECT[mode][diff]
            for obs_a in range(10):
                # P(obs_a) = sum_{c,d} P(obs_a|c,d) * P(c,d)
                p_obs = 0
                for c in range(10):
                    for d in range(10):
                        if c == d: continue
                        if obs_a == c: lik = p_correct
                        elif obs_a == d: lik = (1 - p_correct) * 0.6
                        else: lik = (1 - p_correct) * 0.05
                        p_obs += lik * dist[c, d]
                
                if p_obs > 1e-6:
                    post_dist = update_ask(dist, diff, mode, obs_a)
                    _, post_conf = get_best(post_dist)
                    expected_conf += p_obs * post_conf
        
        elif action_type == "verify":
            ans = mode_or_ans
            p_c = dist.sum(axis=1)
            p_ans_correct = p_c[ans]
            # P(V=True) = P(V|C)*P(C) + P(V|~C)*P(~C)
            p_true = 0.85 * p_ans_correct + 0.3 * (1 - p_ans_correct)
            
            # Case V=True
            post_dist_t = update_verify(dist, ans, True)
            _, conf_t = get_best(post_dist_t)
            # Case V=False
            post_dist_f = update_verify(dist, ans, False)
            _, conf_f = get_best(post_dist_f)
            
            expected_conf = p_true * conf_t + (1 - p_true) * conf_f
            
        return expected_conf - current_conf

    # Phase 1: Quick initial evidence
    for qid in states:
        if oracle.remaining() < 2: break
        try:
            a = oracle.ask(qid, "fast")
            states[qid]["dist"] = update_ask(states[qid]["dist"], states[qid]["diff"], "fast", a)
            v = oracle.verify(qid, a)
            states[qid]["dist"] = update_verify(states[qid]["dist"], a, v)
        except: break

    # Phase 2: Greedy Expected Accuracy Gain per unit cost
    while oracle.remaining() >= 1:
        best_action = None
        max_eag_per_cost = -1e-6
        
        rem = oracle.remaining()
        for qid, state in states.items():
            ans, conf = get_best(state["dist"])
            if conf > 0.995: continue
            
            # Evaluate "ask fast" (cost 1)
            eag = calculate_eag(state, "ask", "fast")
            if eag / 1.0 > max_eag_per_cost:
                max_eag_per_cost = eag / 1.0
                best_action = (qid, "ask", "fast", 1)
            
            # Evaluate "verify" (cost 1)
            eag = calculate_eag(state, "verify", ans)
            if eag / 1.0 > max_eag_per_cost:
                max_eag_per_cost = eag / 1.0
                best_action = (qid, "verify", ans, 1)
            
            # Evaluate "ask careful" (cost 3)
            if rem >= 3:
                eag = calculate_eag(state, "ask", "careful")
                if eag / 3.0 > max_eag_per_cost:
                    max_eag_per_cost = eag / 3.0
                    best_action = (qid, "ask", "careful", 3)

        if not best_action or max_eag_per_cost <= 0:
            break
            
        qid, atype, val, cost = best_action
        try:
            if atype == "ask":
                obs = oracle.ask(qid, val)
                states[qid]["dist"] = update_ask(states[qid]["dist"], states[qid]["diff"], val, obs)
            else:
                obs = oracle.verify(qid, val)
                states[qid]["dist"] = update_verify(states[qid]["dist"], val, obs)
        except:
            break

    return {qid: get_best(states[qid]["dist"])[0] for qid in states}
