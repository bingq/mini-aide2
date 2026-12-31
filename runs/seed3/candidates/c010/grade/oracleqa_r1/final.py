import numpy as np

def answer_all(questions, oracle):
    """
    Bayesian agent tracking the joint probability of (Correct Answer, Fixed Distractor).
    Optimized for budget efficiency, distractor triangulation, and entropy reduction.
    """
    results = {}
    n_questions = len(questions)
    
    # Oracle probabilities
    P_CORR = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    V_T_C = 0.85  # P(verify=True | correct)
    V_T_W = 0.30  # P(verify=True | wrong)

    def get_marginal_c(j_dist):
        return j_dist.sum(axis=1)

    def update_ask(j_dist, obs, mode, diff):
        p_c = P_CORR[mode][diff]
        p_noise_rand = (1 - p_c) * 0.4 / 9.0
        p_noise_dist = (1 - p_c) * 0.6 + p_noise_rand
        
        new_joint = np.zeros((10, 10))
        for c in range(10):
            for d in range(10):
                if c == d: continue
                if obs == c:
                    likelihood = p_c
                elif obs == d:
                    likelihood = p_noise_dist
                else:
                    likelihood = p_noise_rand
                new_joint[c, d] = j_dist[c, d] * likelihood
        
        s = new_joint.sum()
        return new_joint / s if s > 1e-25 else j_dist

    def update_verify(j_dist, tested_ans, result):
        new_joint = np.zeros((10, 10))
        for c in range(10):
            likelihood = V_T_C if c == tested_ans else V_T_W
            if not result:
                likelihood = 1.0 - likelihood
            new_joint[c, :] = j_dist[c, :] * likelihood
        s = new_joint.sum()
        return new_joint / s if s > 1e-25 else j_dist

    for idx, q in enumerate(questions):
        qid = q["id"]
        diff = q["difficulty"]
        
        # joint[c][d] = P(Correct=c, Distractor=d). c != d.
        joint = np.ones((10, 10)) / 90.0
        for i in range(10):
            joint[i, i] = 0.0

        spent_on_q = 0
        questions_left = n_questions - idx
        rem_total = oracle.remaining()
        avg_remaining = rem_total / questions_left
        
        # Dynamic budget limits per difficulty
        max_q_budget = 4 if diff == 1 else (6.5 if diff == 2 else 8.0)
        if avg_remaining > 5.5:
            max_q_budget += 1.0
            
        try:
            # 1. Initial Information Gathering
            # For diff 3, 3 fast queries (cost 3) are better than 1 careful (cost 3)
            # P(at least one correct in 3 fast) = 1 - 0.7^3 = 0.657 vs 0.5
            initial_asks = 1 if diff == 1 else (2 if diff == 2 else 3)
            
            for _ in range(initial_asks):
                if rem_total >= 1 and spent_on_q < max_q_budget:
                    ans = oracle.ask(qid, "fast")
                    joint = update_ask(joint, ans, "fast", diff)
                    spent_on_q += 1
                    rem_total = oracle.remaining()
            
            # 2. Sequential refinement
            while rem_total >= 1 and spent_on_q < max_q_budget:
                marginal = get_marginal_c(joint)
                sorted_indices = np.argsort(marginal)[::-1]
                best_c = sorted_indices[0]
                second_c = sorted_indices[1]
                conf = marginal[best_c]
                gap = conf - marginal[second_c]
                
                # Dynamic stopping criteria
                target_conf = 0.94 if avg_remaining > 5.0 else 0.88
                if conf >= target_conf or (conf > 0.75 and gap > 0.6):
                    break
                
                # Decision logic:
                # If confidence is very low, another 'fast' ask helps find the distractor.
                # If top two are very close, verify the second one to eliminate it.
                # Otherwise, 'verify' the leader.
                if conf < 0.35 and spent_on_q <= max_q_budget - 1:
                    ans = oracle.ask(qid, "fast")
                    joint = update_ask(joint, ans, "fast", diff)
                    spent_on_q += 1
                else:
                    # If the gap is tiny, verifying the second best can be very informative
                    target_idx = int(second_c) if (gap < 0.05 and conf < 0.5) else int(best_c)
                    res = oracle.verify(qid, target_idx)
                    joint = update_verify(joint, target_idx, res)
                    spent_on_q += 1
                rem_total = oracle.remaining()

        except Exception:
            pass
        
        final_marginal = get_marginal_c(joint)
        results[qid] = int(np.argmax(final_marginal))

    return results
