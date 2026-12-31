import numpy as np

def answer_all(questions, oracle):
    num_questions = len(questions)
    budget = oracle.remaining()
    
    # Probabilities from problem description
    # P(correct) for ask
    P_CORR = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # P(True | answer) for verify
    P_V_CORR = 0.85
    P_V_WRONG = 0.3
    
    # Initialize joint distribution P(C=c, D=d) for each question
    # C is correct answer, D is distractor. C != D.
    # 10 choices (0-9), so 10*9 = 90 possible (c, d) pairs.
    states = [(c, d) for c in range(10) for d in range(10) if c != d]
    probs = {q["id"]: np.full(len(states), 1.0 / len(states)) for q in questions}
    
    def get_marginal_c(p):
        m = np.zeros(10)
        for i, (c, d) in enumerate(states):
            m[c] += p[i]
        return m

    def update_ask(p, q_diff, mode, answer):
        p_corr = P_CORR[mode][q_diff]
        new_p = np.zeros_like(p)
        for i, (c, d) in enumerate(states):
            if answer == c:
                likelihood = p_corr
            elif answer == d:
                likelihood = (1 - p_corr) * (0.6 + 0.4 / 9.0)
            else:
                likelihood = (1 - p_corr) * (0.4 / 9.0)
            new_p[i] = p[i] * likelihood
        
        s = np.sum(new_p)
        return new_p / s if s > 0 else p

    def update_verify(p, answer, result):
        new_p = np.zeros_like(p)
        for i, (c, d) in enumerate(states):
            if answer == c:
                likelihood = P_V_CORR if result else (1 - P_V_CORR)
            else:
                likelihood = P_V_WRONG if result else (1 - P_V_WRONG)
            new_p[i] = p[i] * likelihood
        
        s = np.sum(new_p)
        return new_p / s if s > 0 else p

    def get_expected_gain(p, q_diff, action):
        current_max = np.max(get_marginal_c(p))
        gain = 0
        if action == "fast" or action == "careful":
            p_corr = P_CORR[action][q_diff]
            cost = 1 if action == "fast" else 3
            for ans in range(10):
                # Probability of seeing this answer
                p_ans = 0
                for i, (c, d) in enumerate(states):
                    if ans == c:
                        lik = p_corr
                    elif ans == d:
                        lik = (1 - p_corr) * (0.6 + 0.4 / 9.0)
                    else:
                        lik = (1 - p_corr) * (0.4 / 9.0)
                    p_ans += p[i] * lik
                
                if p_ans > 1e-6:
                    updated_p = update_ask(p, q_diff, action, ans)
                    gain += p_ans * (np.max(get_marginal_c(updated_p)) - current_max)
            return gain / cost
        else: # verify
            best_c = np.argmax(get_marginal_c(p))
            # Probability of True
            p_true = 0
            for i, (c, d) in enumerate(states):
                p_true += p[i] * (P_V_CORR if best_c == c else P_V_WRONG)
            
            # Outcome True
            up_true = update_verify(p, best_c, True)
            gain += p_true * (np.max(get_marginal_c(up_true)) - current_max)
            # Outcome False
            up_false = update_verify(p, best_c, False)
            gain += (1 - p_true) * (np.max(get_marginal_c(up_false)) - current_max)
            return gain / 1.0

    # Phase 1: Initial information (2 fast asks per question)
    for q in questions:
        for _ in range(2):
            if oracle.remaining() >= 1:
                ans = oracle.ask(q["id"], "fast")
                probs[q["id"]] = update_ask(probs[q["id"]], q["difficulty"], "fast", ans)

    # Phase 2: Greedy refinement based on VOI
    while oracle.remaining() >= 1:
        best_q = None
        best_action = None
        max_voi = -1
        
        # Sample a subset of questions to check if many questions exist to save time
        check_qs = questions
        
        for q in check_qs:
            rem = oracle.remaining()
            possible_actions = []
            if rem >= 1: possible_actions.append("fast")
            if rem >= 3: possible_actions.append("careful")
            if rem >= 1: possible_actions.append("verify")
            
            for act in possible_actions:
                voi = get_expected_gain(probs[q["id"]], q["difficulty"], act)
                if voi > max_voi:
                    max_voi = voi
                    best_q = q
                    best_action = act
        
        if max_voi <= 0 or best_q is None:
            break
            
        try:
            if best_action in ["fast", "careful"]:
                ans = oracle.ask(best_q["id"], best_action)
                probs[best_q["id"]] = update_ask(probs[best_q["id"]], best_q["difficulty"], best_action, ans)
            else:
                best_c = int(np.argmax(get_marginal_c(probs[best_q["id"]])))
                res = oracle.verify(best_q["id"], best_c)
                probs[best_q["id"]] = update_verify(probs[best_q["id"]], best_c, res)
        except Exception:
            break

    # Final answers
    results = {}
    for q in questions:
        results[q["id"]] = int(np.argmax(get_marginal_c(probs[q["id"]])))
    return results
