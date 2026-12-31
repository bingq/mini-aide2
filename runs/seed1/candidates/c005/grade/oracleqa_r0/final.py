import numpy as np

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    num_questions = len(questions)
    budget = oracle.remaining()
    
    # Probabilities for ask(mode)
    # p_corr[difficulty][mode]
    p_corr = {
        1: {"fast": 0.75, "careful": 0.9},
        2: {"fast": 0.50, "careful": 0.7},
        3: {"fast": 0.30, "careful": 0.5}
    }
    
    # Probabilities for verify
    p_v_true_given_corr = 0.85
    p_v_true_given_wrong = 0.30
    
    # Initialize joint distributions P(A=a, D=d) for each question
    # 10 choices for A, 10 for D, but A != D.
    probs = []
    for q in questions:
        p = np.zeros((10, 10))
        for a in range(10):
            for d in range(10):
                if a != d:
                    p[a, d] = 1.0 / 90.0
        probs.append(p)
    
    def get_marginal_A(p):
        return np.sum(p, axis=1)

    def get_best_info(p):
        marg = get_marginal_A(p)
        best_a = np.argmax(marg)
        return best_a, marg[best_a]

    def update_ask(p, diff, mode, obs):
        pc = p_corr[diff][mode]
        new_p = np.zeros((10, 10))
        for a in range(10):
            for d in range(10):
                if a == d: continue
                # Likelihood L(obs | A=a, D=d)
                if obs == a:
                    lik = pc + (1 - pc) * (0.4 / 9.0)
                elif obs == d:
                    lik = (1 - pc) * (0.6 + 0.4 / 9.0)
                else:
                    lik = (1 - pc) * (0.4 / 9.0)
                new_p[a, d] = p[a, d] * lik
        s = np.sum(new_p)
        return new_p / s if s > 0 else p

    def update_verify(p, guess, obs_true):
        new_p = np.zeros((10, 10))
        for a in range(10):
            for d in range(10):
                if a == d: continue
                if a == guess:
                    lik = p_v_true_given_corr if obs_true else (1 - p_v_true_given_corr)
                else:
                    lik = p_v_true_given_wrong if obs_true else (1 - p_v_true_given_wrong)
                new_p[a, d] = p[a, d] * lik
        s = np.sum(new_p)
        return new_p / s if s > 0 else p

    while True:
        best_action = None
        max_gain_per_cost = -1.0
        
        rem = oracle.remaining()
        if rem <= 0:
            break
            
        for i, q in enumerate(questions):
            p = probs[i]
            diff = q['difficulty']
            best_a, current_conf = get_best_info(p)
            
            if current_conf > 0.999:
                continue

            # Evaluate "fast"
            if rem >= 1:
                expected_conf = 0
                pc = p_corr[diff]["fast"]
                for obs in range(10):
                    # Probability of observing 'obs'
                    p_obs = 0
                    for a in range(10):
                        for d in range(10):
                            if a == d: continue
                            if obs == a: lik = pc + (1 - pc) * (0.4 / 9.0)
                            elif obs == d: lik = (1 - pc) * (0.6 + 0.4 / 9.0)
                            else: lik = (1 - pc) * (0.4 / 9.0)
                            p_obs += p[a, d] * lik
                    if p_obs > 1e-9:
                        p_next = update_ask(p, diff, "fast", obs)
                        _, conf_next = get_best_info(p_next)
                        expected_conf += p_obs * conf_next
                gain = (expected_conf - current_conf) / 1.0
                if gain > max_gain_per_cost:
                    max_gain_per_cost = gain
                    best_action = ("ask", i, "fast")

            # Evaluate "careful"
            if rem >= 3:
                expected_conf = 0
                pc = p_corr[diff]["careful"]
                for obs in range(10):
                    p_obs = 0
                    for a in range(10):
                        for d in range(10):
                            if a == d: continue
                            if obs == a: lik = pc + (1 - pc) * (0.4 / 9.0)
                            elif obs == d: lik = (1 - pc) * (0.6 + 0.4 / 9.0)
                            else: lik = (1 - pc) * (0.4 / 9.0)
                            p_obs += p[a, d] * lik
                    if p_obs > 1e-9:
                        p_next = update_ask(p, diff, "careful", obs)
                        _, conf_next = get_best_info(p_next)
                        expected_conf += p_obs * conf_next
                gain = (expected_conf - current_conf) / 3.0
                if gain > max_gain_per_cost:
                    max_gain_per_cost = gain
                    best_action = ("ask", i, "careful")

            # Evaluate "verify"
            if rem >= 1:
                expected_conf = 0
                # Probability of verify returning True
                p_true = current_conf * p_v_true_given_corr + (1 - current_conf) * p_v_true_given_wrong
                # Case True
                p_next_t = update_verify(p, best_a, True)
                _, conf_t = get_best_info(p_next_t)
                # Case False
                p_next_f = update_verify(p, best_a, False)
                _, conf_f = get_best_info(p_next_f)
                
                expected_conf = p_true * conf_t + (1 - p_true) * conf_f
                gain = (expected_conf - current_conf) / 1.0
                if gain > max_gain_per_cost:
                    max_gain_per_cost = gain
                    best_action = ("verify", i, best_a)

        if best_action is None or max_gain_per_cost <= 0:
            break
        
        # Execute best action
        act_type, idx, val = best_action
        try:
            if act_type == "ask":
                res = oracle.ask(questions[idx]['id'], val)
                probs[idx] = update_ask(probs[idx], questions[idx]['difficulty'], val, res)
            else:
                res = oracle.verify(questions[idx]['id'], val)
                probs[idx] = update_verify(probs[idx], val, res)
        except Exception: # BudgetError
            break

    results = {}
    for i, q in enumerate(questions):
        best_a, _ = get_best_info(probs[i])
        results[q['id']] = int(best_a)
    return results
