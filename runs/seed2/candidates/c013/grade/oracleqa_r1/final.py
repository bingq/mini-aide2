import numpy as np

def answer_all(questions, oracle):
    num_questions = len(questions)
    total_budget = num_questions * 5
    
    # Joint probability matrix: P(Correct=s, Distractor=d)
    # s is the true answer (0-9), d is the fixed distractor (0-9), s != d
    probs = {}
    for q in questions:
        p = np.ones((10, 10))
        np.fill_diagonal(p, 0)
        p /= p.sum()
        probs[q["id"]] = p

    # Oracle probabilities
    p_ask_cfg = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    def get_ask_likelihood(mode, obs, diff):
        p_corr = p_ask_cfg[mode][diff]
        p_wrong = 1.0 - p_corr
        # If obs is distractor: 0.6 (fixed) + 0.4 * (1/9) (random)
        p_dist = p_wrong * 0.6 + p_wrong * 0.4 / 9.0
        # If obs is neither correct nor fixed distractor: 0.4 * (1/9)
        p_rand = p_wrong * 0.4 / 9.0
        
        likelihood = np.full((10, 10), p_rand)
        # Row s is the true answer, Column d is the distractor
        for s in range(10):
            for d in range(10):
                if s == d:
                    likelihood[s, d] = 0
                elif obs == s:
                    likelihood[s, d] = p_corr
                elif obs == d:
                    likelihood[s, d] = p_dist
        return likelihood

    def get_verify_likelihood(answer, result):
        # P(True | correct) = 0.85, P(True | wrong) = 0.3
        if result: # Oracle said True
            p_hit = 0.85
            p_miss = 0.3
        else: # Oracle said False
            p_hit = 0.15
            p_miss = 0.7
            
        likelihood = np.full((10, 10), p_miss)
        likelihood[answer, :] = p_hit
        np.fill_diagonal(likelihood, 0)
        return likelihood

    def update_prob(qid, likelihood):
        new_p = probs[qid] * likelihood
        denom = new_p.sum()
        if denom > 0:
            probs[qid] = new_p / denom

    # Initial pass: Get one observation for every question to establish a baseline
    # Use 'careful' for high difficulty if budget allows, otherwise 'fast'
    for q in questions:
        if oracle.remaining() < 1: break
        mode = "careful" if q["difficulty"] == 3 and oracle.remaining() > num_questions * 2.5 else "fast"
        try:
            res = oracle.ask(q["id"], mode)
            update_prob(q["id"], get_ask_likelihood(mode, res, q["difficulty"]))
        except: break

    # Refinement pass: Use Expected Improvement (EI) per unit cost
    while oracle.remaining() >= 1:
        best_action = None
        max_eg_per_cost = -1.0
        
        # Iterate through questions to find the best next move
        for q in questions:
            qid = q["id"]
            diff = q["difficulty"]
            curr_p = probs[qid]
            marginal_s = curr_p.sum(axis=1)
            current_max_p = np.max(marginal_s)
            
            if current_max_p > 0.995: continue

            # 1. Evaluate "verify" on the current best guess
            best_guess = int(np.argmax(marginal_s))
            p_correct = marginal_s[best_guess]
            p_obs_true = (p_correct * 0.85) + ((1 - p_correct) * 0.3)
            
            def calc_expected_max(lik_true, lik_false, p_true):
                p_if_true = curr_p * lik_true
                sum_true = p_if_true.sum()
                gain_true = np.max(p_if_true.sum(axis=1)) / sum_true if sum_true > 0 else current_max_p
                
                p_if_false = curr_p * lik_false
                sum_false = p_if_false.sum()
                gain_false = np.max(p_if_false.sum(axis=1)) / sum_false if sum_false > 0 else current_max_p
                
                return p_true * gain_true + (1 - p_true) * gain_false

            v_gain = calc_expected_max(get_verify_likelihood(best_guess, True), 
                                       get_verify_likelihood(best_guess, False), 
                                       p_obs_true) - current_max_p
            
            if v_gain / 1.0 > max_eg_per_cost:
                max_eg_per_cost = v_gain / 1.0
                best_action = (qid, "verify", best_guess, 1)

            # 2. Evaluate "fast ask"
            if oracle.remaining() >= 1:
                f_gain = 0
                for obs in range(10):
                    lik = get_ask_likelihood("fast", obs, diff)
                    p_obs = (curr_p * lik).sum()
                    if p_obs > 1e-7:
                        p_after = curr_p * lik
                        f_gain += p_obs * (np.max(p_after.sum(axis=1)) / p_obs)
                f_gain -= current_max_p
                if f_gain / 1.0 > max_eg_per_cost:
                    max_eg_per_cost = f_gain / 1.0
                    best_action = (qid, "ask", "fast", 1)

            # 3. Evaluate "careful ask"
            if oracle.remaining() >= 3:
                c_gain = 0
                for obs in range(10):
                    lik = get_ask_likelihood("careful", obs, diff)
                    p_obs = (curr_p * lik).sum()
                    if p_obs > 1e-7:
                        p_after = curr_p * lik
                        c_gain += p_obs * (np.max(p_after.sum(axis=1)) / p_obs)
                c_gain -= current_max_p
                if c_gain / 3.0 > max_eg_per_cost:
                    max_eg_per_cost = c_gain / 3.0
                    best_action = (qid, "ask", "careful", 3)

        if not best_action or max_eg_per_cost <= 0:
            break
            
        try:
            qid, atype, arg, cost = best_action
            if atype == "verify":
                res = oracle.verify(qid, arg)
                update_prob(qid, get_verify_likelihood(arg, res))
            else:
                res = oracle.ask(qid, arg)
                q_diff = next(q["difficulty"] for q in questions if q["id"] == qid)
                update_prob(qid, get_ask_likelihood(arg, res, q_diff))
        except:
            break

    results = {}
    for q in questions:
        marginal_s = probs[q["id"]].sum(axis=1)
        results[q["id"]] = int(np.argmax(marginal_s))
    return results
