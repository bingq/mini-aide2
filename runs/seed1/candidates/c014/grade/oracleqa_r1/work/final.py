import numpy as np

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    num_questions = len(questions)
    total_budget = num_questions * 5
    
    # Probabilities from oracle description
    # P(correct) for (difficulty, mode)
    p_correct = {
        1: {"fast": 0.75, "careful": 0.9},
        2: {"fast": 0.5, "careful": 0.7},
        3: {"fast": 0.3, "careful": 0.5}
    }
    # P(verify=True | correct) and P(verify=True | wrong)
    p_v_true_given_c = 0.85
    p_v_true_given_w = 0.3
    
    # Initialize joint distribution P(C=c, D=d) for each question
    # C is correct answer, D is distractor. C != D.
    # 10 choices for C, 10 for D, but C != D, so 90 pairs.
    states = []
    for c in range(10):
        for d in range(10):
            if c != d:
                states.append((c, d))
    
    probs = {q['id']: np.ones(len(states)) / len(states) for q in questions}
    q_map = {q['id']: q for q in questions}
    results = {q['id']: 0 for q in questions}

    def get_p_ask(mode, diff, ans, c, d):
        pc = p_correct[diff][mode]
        pw = 1 - pc
        # If wrong, distractor with 0.6, else random 1/10
        # P(ans|C,D) = P(ans|correct)*P(correct) + P(ans|wrong)*P(wrong)
        # However, the oracle says "A wrong answer is...", implying P(ans|wrong)
        p_ans_given_correct = 1.0 if ans == c else 0.0
        p_ans_given_wrong = (0.6 if ans == d else 0.0) + (0.4 * 0.1)
        
        # If the oracle is "correct", it returns c.
        # If it is "wrong", it returns based on p_ans_given_wrong.
        return pc * p_ans_given_correct + pw * p_ans_given_wrong

    def get_p_verify(val, ans, c):
        if val: # Oracle returned True
            return p_v_true_given_c if ans == c else p_v_true_given_w
        else: # Oracle returned False
            return (1 - p_v_true_given_c) if ans == c else (1 - p_v_true_given_w)

    while oracle.remaining() >= 1:
        best_q_id = None
        best_action = None
        max_expected_gain = -1
        
        # Limit search to questions with max prob < 0.98 to save time/budget
        active_q_ids = [q['id'] for q in questions]
        
        for q_id in active_q_ids:
            q = q_map[q_id]
            p = probs[q_id]
            
            # Current max prob of an answer
            p_c = np.zeros(10)
            for i, (c, d) in enumerate(states):
                p_c[c] += p[i]
            current_max_p = np.max(p_c)
            if current_max_p > 0.99: continue

            # Evaluate actions: fast (1), careful (3), verify (1)
            actions = [("fast", 1), ("careful", 3), ("verify", 1)]
            for action_type, cost in actions:
                if oracle.remaining() < cost: continue
                
                expected_gain = 0
                if action_type in ["fast", "careful"]:
                    # Outcomes are 0-9
                    for ans in range(10):
                        # P(outcome = ans)
                        p_ans = sum(p[i] * get_p_ask(action_type, q['difficulty'], ans, c, d) 
                                    for i, (c, d) in enumerate(states))
                        if p_ans < 1e-6: continue
                        
                        # Posterior max prob
                        new_p = np.array([p[i] * get_p_ask(action_type, q['difficulty'], ans, c, d) 
                                         for i, (c, d) in enumerate(states)])
                        new_p /= (np.sum(new_p) + 1e-12)
                        new_p_c = np.zeros(10)
                        for i, (c, d) in enumerate(states):
                            new_p_c[c] += new_p[i]
                        expected_gain += p_ans * (np.max(new_p_c) - current_max_p)
                
                elif action_type == "verify":
                    ans = np.argmax(p_c)
                    for val in [True, False]:
                        p_val = sum(p[i] * get_p_verify(val, ans, c) 
                                    for i, (c, d) in enumerate(states))
                        if p_val < 1e-6: continue
                        
                        new_p = np.array([p[i] * get_p_verify(val, ans, c) 
                                         for i, (c, d) in enumerate(states)])
                        new_p /= (np.sum(new_p) + 1e-12)
                        new_p_c = np.zeros(10)
                        for i, (c, d) in enumerate(states):
                            new_p_c[c] += new_p[i]
                        expected_gain += p_val * (np.max(new_p_c) - current_max_p)
                
                gain_per_cost = expected_gain / cost
                if gain_per_cost > max_expected_gain:
                    max_expected_gain = gain_per_cost
                    best_q_id = q_id
                    best_action = (action_type, cost)

        if not best_q_id or max_expected_gain <= 0:
            break
            
        # Execute best action
        q = q_map[best_q_id]
        if best_action[0] in ["fast", "careful"]:
            ans = oracle.ask(best_q_id, best_action[0])
            new_p = np.array([probs[best_q_id][i] * get_p_ask(best_action[0], q['difficulty'], ans, c, d) 
                             for i, (c, d) in enumerate(states)])
        else:
            ans_to_verify = np.argmax([sum(probs[best_q_id][i] for i, (c, d) in enumerate(states) if c == j) for j in range(10)])
            val = oracle.verify(best_q_id, ans_to_verify)
            new_p = np.array([probs[best_q_id][i] * get_p_verify(val, ans_to_verify, c) 
                             for i, (c, d) in enumerate(states)])
        
        probs[best_q_id] = new_p / (np.sum(new_p) + 1e-12)

    # Final answers
    for q_id in probs:
        p_c = np.zeros(10)
        for i, (c, d) in enumerate(states):
            p_c[c] += probs[q_id][i]
        results[q_id] = int(np.argmax(p_c))
        
    return results
