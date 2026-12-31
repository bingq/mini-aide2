import math

def answer_all(questions, oracle):
    """
    An advanced Bayesian agent using Value-of-Information (VOI) to maximize
    expected information gain per unit cost across a global budget.
    """
    # Oracle parameters
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    V_TRUE_CORRECT = 0.85
    V_TRUE_WRONG = 0.3
    P_DISTRACTOR_IF_WRONG = 0.6
    
    # Initialize state for each question: (correct_answer, distractor)
    # There are 10 * 9 = 90 possible states per question.
    q_states = {}
    for q in questions:
        qid = q["id"]
        states = []
        for c in range(10):
            for d in range(10):
                if c != d:
                    states.append({'c': c, 'd': d, 'p': 1.0 / 90.0})
        q_states[qid] = {'states': states, 'diff': q['difficulty']}

    def get_marginal_entropy(states):
        c_probs = [0.0] * 10
        for s in states:
            c_probs[s['c']] += s['p']
        ent = 0.0
        for p in c_probs:
            if p > 1e-12:
                ent -= p * math.log2(p)
        return ent

    def get_expected_entropy_after_ask(states, diff, mode):
        p_c = P_CORRECT[mode][diff]
        p_w = 1.0 - p_c
        expected_ent = 0.0
        
        # Probability of observing each answer 0-9
        for obs_ans in range(10):
            p_obs = 0.0
            new_states = []
            for s in states:
                if obs_ans == s['c']:
                    lik = p_c
                elif obs_ans == s['d']:
                    lik = p_w * (P_DISTRACTOR_IF_WRONG + (1 - P_DISTRACTOR_IF_WRONG) / 9.0)
                else:
                    lik = p_w * ((1 - P_DISTRACTOR_IF_WRONG) / 9.0)
                
                p_obs += s['p'] * lik
                new_states.append({'c': s['c'], 'd': s['d'], 'p': s['p'] * lik})
            
            if p_obs > 1e-12:
                for s in new_states: s['p'] /= p_obs
                expected_ent += p_obs * get_marginal_entropy(new_states)
            else:
                expected_ent += p_obs * 0 # Should not happen
        return expected_ent

    def get_expected_entropy_after_verify(states, target_ans):
        expected_ent = 0.0
        for result in [True, False]:
            p_obs = 0.0
            new_states = []
            for s in states:
                if s['c'] == target_ans:
                    lik = V_TRUE_CORRECT if result else (1.0 - V_TRUE_CORRECT)
                else:
                    lik = V_TRUE_WRONG if result else (1.0 - V_TRUE_WRONG)
                p_obs += s['p'] * lik
                new_states.append({'c': s['c'], 'd': s['d'], 'p': s['p'] * lik})
            
            if p_obs > 1e-12:
                for s in new_states: s['p'] /= p_obs
                expected_ent += p_obs * get_marginal_entropy(new_states)
        return expected_ent

    def update_ask(qid, obs_ans, mode):
        data = q_states[qid]
        p_c = P_CORRECT[mode][data['diff']]
        p_w = 1.0 - p_c
        total = 0
        for s in data['states']:
            if obs_ans == s['c']:
                lik = p_c
            elif obs_ans == s['d']:
                lik = p_w * (P_DISTRACTOR_IF_WRONG + (1 - P_DISTRACTOR_IF_WRONG) / 9.0)
            else:
                lik = p_w * ((1 - P_DISTRACTOR_IF_WRONG) / 9.0)
            s['p'] *= lik
            total += s['p']
        for s in data['states']: s['p'] /= (total + 1e-18)

    def update_verify(qid, target_ans, result):
        data = q_states[qid]
        total = 0
        for s in data['states']:
            if s['c'] == target_ans:
                lik = V_TRUE_CORRECT if result else (1.0 - V_TRUE_CORRECT)
            else:
                lik = V_TRUE_WRONG if result else (1.0 - V_TRUE_WRONG)
            s['p'] *= lik
            total += s['p']
        for s in data['states']: s['p'] /= (total + 1e-18)

    # Main Loop
    while True:
        rem = oracle.remaining()
        if rem <= 0:
            break
            
        best_action = None # (qid, type, detail, score)
        max_gain_per_cost = -1.0
        
        for qid, data in q_states.items():
            current_ent = get_marginal_entropy(data['states'])
            if current_ent < 0.01: continue
            
            # Option 1: Fast Ask (Cost 1)
            if rem >= 1:
                gain = current_ent - get_expected_entropy_after_ask(data['states'], data['diff'], "fast")
                if gain / 1.0 > max_gain_per_cost:
                    max_gain_per_cost = gain / 1.0
                    best_action = (qid, "ask", "fast", 1)
            
            # Option 2: Careful Ask (Cost 3)
            if rem >= 3:
                gain = current_ent - get_expected_entropy_after_ask(data['states'], data['diff'], "careful")
                if gain / 3.0 > max_gain_per_cost:
                    max_gain_per_cost = gain / 3.0
                    best_action = (qid, "ask", "careful", 3)
            
            # Option 3: Verify (Cost 1)
            if rem >= 1:
                c_probs = [0.0] * 10
                for s in data['states']: c_probs[s['c']] += s['p']
                best_c = c_probs.index(max(c_probs))
                gain = current_ent - get_expected_entropy_after_verify(data['states'], best_c)
                if gain / 1.0 > max_gain_per_cost:
                    max_gain_per_cost = gain / 1.0
                    best_action = (qid, "verify", best_c, 1)
        
        if not best_action or max_gain_per_cost <= 0:
            break
            
        qid, act_type, detail, cost = best_action
        try:
            if act_type == "ask":
                ans = oracle.ask(qid, detail)
                update_ask(qid, ans, detail)
            else:
                res = oracle.verify(qid, detail)
                update_verify(qid, detail, res)
        except:
            break

    # Final results
    results = {}
    for qid, data in q_states.items():
        c_probs = [0.0] * 10
        for s in data['states']:
            c_probs[s['c']] += s['p']
        results[qid] = c_probs.index(max(c_probs))
        
    return results
