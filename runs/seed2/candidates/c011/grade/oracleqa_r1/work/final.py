import numpy as np

def answer_all(questions, oracle):
    """
    Implements a Bayesian inference engine tracking the joint distribution P(A, D)
    and uses an Expected Information Gain (EIG) heuristic based on entropy reduction.
    """
    n_questions = len(questions)
    # Joint distribution P(A, D) where A is correct answer, D is distractor.
    # Initial prior: 1/90 for all valid (A, D) pairs where A != D.
    posteriors = []
    for q in questions:
        p = np.zeros((10, 10))
        for a in range(10):
            for d in range(10):
                if a != d:
                    p[a, d] = 1.0 / 90.0
        posteriors.append(p)

    acc_map = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    def get_ask_likelihood(diff, mode, obs, a, d):
        p_acc = acc_map[mode][diff]
        if obs == a:
            return p_acc
        elif obs == d:
            return (1 - p_acc) * 0.6
        else:
            # 8 other wrong answers (excluding the fixed distractor d)
            return (1 - p_acc) * 0.4 / 8.0

    def update_ask(p, diff, mode, obs):
        new_p = np.zeros((10, 10))
        for a in range(10):
            for d in range(10):
                if a == d: continue
                new_p[a, d] = p[a, d] * get_ask_likelihood(diff, mode, obs, a, d)
        s = new_p.sum()
        return new_p / s if s > 1e-18 else p

    def get_verify_likelihood(obs_ans, result, a):
        is_correct = (obs_ans == a)
        if result: # Oracle says True
            return 0.85 if is_correct else 0.3
        else: # Oracle says False
            return 0.15 if is_correct else 0.7

    def update_verify(p, obs_ans, result):
        new_p = np.zeros((10, 10))
        for a in range(10):
            for d in range(10):
                if a == d: continue
                new_p[a, d] = p[a, d] * get_verify_likelihood(obs_ans, result, a)
        s = new_p.sum()
        return new_p / s if s > 1e-18 else p

    def calculate_entropy(p):
        # Marginalize to get P(A)
        p_a = p.sum(axis=1)
        p_a = p_a[p_a > 1e-15]
        return -np.sum(p_a * np.log2(p_a))

    def get_expected_entropy_reduction(p, diff, action, target_ans=None):
        current_entropy = calculate_entropy(p)
        expected_entropy = 0.0
        
        if action in ["fast", "careful"]:
            for obs in range(10):
                prob_obs = 0.0
                for a in range(10):
                    for d in range(10):
                        if a == d: continue
                        prob_obs += p[a, d] * get_ask_likelihood(diff, action, obs, a, d)
                
                if prob_obs > 1e-15:
                    temp_p = np.zeros((10, 10))
                    for a in range(10):
                        for d in range(10):
                            if a == d: continue
                            temp_p[a, d] = (p[a, d] * get_ask_likelihood(diff, action, obs, a, d)) / prob_obs
                    expected_entropy += prob_obs * calculate_entropy(temp_p)
        
        elif action == "verify":
            for res in [True, False]:
                prob_res = 0.0
                for a in range(10):
                    for d in range(10):
                        if a == d: continue
                        prob_res += p[a, d] * get_verify_likelihood(target_ans, res, a)
                
                if prob_res > 1e-15:
                    temp_p = np.zeros((10, 10))
                    for a in range(10):
                        for d in range(10):
                            if a == d: continue
                            temp_p[a, d] = (p[a, d] * get_verify_likelihood(target_ans, res, a)) / prob_res
                    expected_entropy += prob_res * calculate_entropy(temp_p)
                    
        return current_entropy - expected_entropy

    try:
        # Initial pass: Fast ask for everyone to get a baseline distribution
        for i, q in enumerate(questions):
            if oracle.remaining() >= 1:
                ans = oracle.ask(q["id"], "fast")
                posteriors[i] = update_ask(posteriors[i], q["difficulty"], "fast", ans)

        # Refinement loop: Use EIG per cost to allocate remaining budget
        while oracle.remaining() >= 1:
            best_eig_per_cost = -1.0
            best_action = None
            best_q_idx = -1
            
            rem = oracle.remaining()
            # Dynamic threshold: be more picky if budget is low, but use it all.
            conf_threshold = 0.995 if rem > n_questions else 0.98
            
            for i, q in enumerate(questions):
                p = posteriors[i]
                p_a = p.sum(axis=1)
                if np.max(p_a) > conf_threshold: continue
                
                # Evaluate "fast" (cost 1)
                eig_fast = get_expected_entropy_reduction(p, q["difficulty"], "fast")
                if eig_fast > best_eig_per_cost:
                    best_eig_per_cost, best_action, best_q_idx = eig_fast, ("fast", None), i
                
                # Evaluate "verify" (cost 1) for top 2 candidates
                top_indices = np.argsort(p_a)[-2:]
                for cand_ans in top_indices:
                    eig_verify = get_expected_entropy_reduction(p, q["difficulty"], "verify", int(cand_ans))
                    if eig_verify > best_eig_per_cost:
                        best_eig_per_cost, best_action, best_q_idx = eig_verify, ("verify", int(cand_ans)), i
                
                # Evaluate "careful" (cost 3)
                if rem >= 3:
                    eig_careful = get_expected_entropy_reduction(p, q["difficulty"], "careful") / 3.0
                    if eig_careful > best_eig_per_cost:
                        best_eig_per_cost, best_action, best_q_idx = eig_careful, ("careful", None), i
            
            if best_q_idx == -1 or best_eig_per_cost <= 1e-8:
                # If no question is below threshold, but we have budget, target the least confident
                if rem >= 1:
                    confidences = [np.max(p.sum(axis=1)) for p in posteriors]
                    best_q_idx = int(np.argmin(confidences))
                    if confidences[best_q_idx] > 0.9999: break # Truly done
                    # Just do a fast ask or verify on the top candidate
                    p_a = posteriors[best_q_idx].sum(axis=1)
                    best_action = ("verify", int(np.argmax(p_a)))
                else:
                    break
                
            q = questions[best_q_idx]
            act_type, act_arg = best_action
            if act_type == "verify":
                res = oracle.verify(q["id"], act_arg)
                posteriors[best_q_idx] = update_verify(posteriors[best_q_idx], act_arg, res)
            else:
                ans = oracle.ask(q["id"], act_type)
                posteriors[best_q_idx] = update_ask(posteriors[best_q_idx], q["difficulty"], act_type, ans)

    except Exception:
        pass

    results = {q["id"]: int(np.argmax(posteriors[i].sum(axis=1))) for i, q in enumerate(questions)}
    return results
