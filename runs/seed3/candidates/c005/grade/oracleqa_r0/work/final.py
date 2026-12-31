import collections

def answer_all(questions, oracle):
    """
    A decision-theoretic agent that selects actions based on the expected 
    increase in confidence per unit cost, with dynamic budget allocation.
    """
    # Oracle parameters
    ASK_ACC = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    V_T_GIVEN_C = 0.85
    V_T_GIVEN_W = 0.30
    
    # Dynamic limits based on difficulty
    # We allow spending more on harder questions if needed.
    MAX_SPEND = {1: 4, 2: 6, 3: 8}
    CONF_TARGET = {1: 0.99, 2: 0.97, 3: 0.95}
    
    results = {}
    num_questions = len(questions)
    
    # Pre-calculate state pairs for speed
    STATE_PAIRS = []
    for c in range(10):
        for d in range(10):
            if c != d:
                STATE_PAIRS.append((c, d))

    for idx, q in enumerate(questions):
        qid = q["id"]
        diff = q["difficulty"]
        
        # Prior: Uniform 1/90 over (C, D) pairs
        probs = [1.0 / 90.0] * 90

        def get_marginals(p_dist):
            m = [0.0] * 10
            for i, (c, d) in enumerate(STATE_PAIRS):
                m[c] += p_dist[i]
            return m

        def update_ask(p_dist, obs_ans, mode):
            p_corr = ASK_ACC[mode][diff]
            p_wrong = 1.0 - p_corr
            new_p = [0.0] * 90
            total = 0.0
            # Likelihood: if wrong, 0.6 distractor, 0.4 random (1/9)
            l_distractor = p_wrong * (0.6 + 0.4 / 9.0)
            l_other = p_wrong * (0.4 / 9.0)
            
            for i, (c, d) in enumerate(STATE_PAIRS):
                if obs_ans == c:
                    likelihood = p_corr
                elif obs_ans == d:
                    likelihood = l_distractor
                else:
                    likelihood = l_other
                val = p_dist[i] * likelihood
                new_p[i] = val
                total += val
            
            if total > 0:
                for i in range(90): new_p[i] /= total
            return new_p

        def update_verify(p_dist, ans, result):
            new_p = [0.0] * 90
            total = 0.0
            l_true_c = V_T_GIVEN_C
            l_true_w = V_T_GIVEN_W
            l_false_c = 1.0 - V_T_GIVEN_C
            l_false_w = 1.0 - V_T_GIVEN_W
            
            for i, (c, d) in enumerate(STATE_PAIRS):
                if ans == c:
                    likelihood = l_true_c if result else l_false_c
                else:
                    likelihood = l_true_w if result else l_false_w
                val = p_dist[i] * likelihood
                new_p[i] = val
                total += val
            
            if total > 0:
                for i in range(90): new_p[i] /= total
            return new_p

        def get_expected_max_prob(p_dist, action, param=None):
            expected_max = 0.0
            if action == "ask":
                mode = param
                p_corr = ASK_ACC[mode][diff]
                p_wrong = 1.0 - p_corr
                l_distractor = p_wrong * (0.6 + 0.4 / 9.0)
                l_other = p_wrong * (0.4 / 9.0)
                
                for obs in range(10):
                    p_obs = 0.0
                    for i, (c, d) in enumerate(STATE_PAIRS):
                        if obs == c: p_obs += p_dist[i] * p_corr
                        elif obs == d: p_obs += p_dist[i] * l_distractor
                        else: p_obs += p_dist[i] * l_other
                    
                    if p_obs > 1e-7:
                        next_p = update_ask(p_dist, obs, mode)
                        expected_max += p_obs * max(get_marginals(next_p))
            elif action == "verify":
                ans = param
                p_true = 0.0
                for i, (c, d) in enumerate(STATE_PAIRS):
                    p_true += p_dist[i] * (V_T_GIVEN_C if c == ans else V_T_GIVEN_W)
                
                if p_true > 1e-7:
                    next_p_t = update_verify(p_dist, ans, True)
                    expected_max += p_true * max(get_marginals(next_p_t))
                if p_true < 0.9999999:
                    next_p_f = update_verify(p_dist, ans, False)
                    expected_max += (1.0 - p_true) * max(get_marginals(next_p_f))
            return expected_max

        spent = 0
        q_limit = MAX_SPEND[diff]
        
        try:
            while spent < q_limit:
                rem_total = oracle.remaining()
                if rem_total <= 0: break
                
                # Safety: don't overspend if we are behind schedule
                questions_left = num_questions - idx
                if rem_total < questions_left * 1.5 and spent >= 3: break

                marginals = get_marginals(probs)
                best_c = marginals.index(max(marginals))
                current_conf = marginals[best_c]
                
                if current_conf >= CONF_TARGET[diff]: break
                
                actions = []
                # Fast Ask (cost 1)
                if spent + 1 <= q_limit and rem_total >= 1:
                    gain = get_expected_max_prob(probs, "ask", "fast") - current_conf
                    actions.append(("fast", gain / 1.0))
                # Careful Ask (cost 3)
                if spent + 3 <= q_limit and rem_total >= 3:
                    gain = get_expected_max_prob(probs, "ask", "careful") - current_conf
                    actions.append(("careful", gain / 3.0))
                # Verify (cost 1)
                if spent + 1 <= q_limit and rem_total >= 1:
                    gain = get_expected_max_prob(probs, "verify", best_c) - current_conf
                    actions.append(("verify", gain / 1.0))
                
                if not actions: break
                best_action = max(actions, key=lambda x: x[1])
                if best_action[1] <= 0.001 and current_conf > 0.5: break
                
                act_type = best_action[0]
                if act_type == "fast":
                    probs = update_ask(probs, oracle.ask(qid, "fast"), "fast")
                    spent += 1
                elif act_type == "careful":
                    probs = update_ask(probs, oracle.ask(qid, "careful"), "careful")
                    spent += 3
                elif act_type == "verify":
                    probs = update_verify(probs, best_c, oracle.verify(qid, best_c))
                    spent += 1
            
            final_m = get_marginals(probs)
            results[qid] = final_m.index(max(final_m))
        except Exception:
            final_m = get_marginals(probs)
            results[qid] = final_m.index(max(final_m))
            if oracle.remaining() <= 0: break

    # Fallback for any missed questions
    for q in questions:
        if q["id"] not in results:
            results[q["id"]] = 0
    return results
