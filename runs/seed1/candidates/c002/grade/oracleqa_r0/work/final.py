import numpy as np

def answer_all(questions, oracle):
    results = {}
    num_q = len(questions)
    
    # Probabilities for ask(mode)
    # P(correct) by difficulty
    ask_probs = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    # P(verify=True | correct) = 0.85, P(verify=True | wrong) = 0.3
    
    for idx, q in enumerate(questions):
        qid = q["id"]
        diff = q["difficulty"]
        
        # State: (correct_answer, distractor) where c != d
        # 10 choices for c, 9 choices for d = 90 states
        states = []
        for c in range(10):
            for d in range(10):
                if c != d:
                    states.append((c, d))
        
        probs = np.ones(len(states)) / len(states)
        
        # Dynamic budget: allow harder questions to take more, but save for the rest
        remaining_q = num_q - idx
        current_budget_limit = oracle.remaining() - (remaining_q - 1)
        
        # Heuristic limit per question based on difficulty
        max_spent = 10 if diff == 3 else (7 if diff == 2 else 4)
        spent = 0
        
        while spent < max_spent and spent < current_budget_limit:
            # Calculate marginals
            marginals = np.zeros(10)
            for i, (c, d) in enumerate(states):
                marginals[c] += probs[i]
            
            best_idx = np.argmax(marginals)
            conf = marginals[best_idx]
            
            # Termination threshold
            if conf > 0.94:
                break
                
            try:
                # Decision: Verify is efficient when we have a likely candidate
                # Otherwise, Ask provides more information about the distractor
                if conf > 0.45:
                    # Verify
                    obs = oracle.verify(qid, int(best_idx))
                    spent += 1
                    p_true_if_correct = 0.85
                    p_true_if_wrong = 0.30
                    for i, (c, d) in enumerate(states):
                        p_obs = p_true_if_correct if c == best_idx else p_true_if_wrong
                        probs[i] *= p_obs if obs else (1 - p_obs)
                else:
                    # Ask
                    # For difficulty 3, careful might be better, but fast is usually more info/cost
                    mode = "fast"
                    cost = 1
                    obs = oracle.ask(qid, mode)
                    spent += cost
                    p_c = ask_probs[mode][diff]
                    
                    for i, (c, d) in enumerate(states):
                        if obs == c:
                            p_obs = p_c
                        elif obs == d:
                            # 0.6 chance it's the distractor + 0.4/9 chance it's random
                            p_obs = (1 - p_c) * (0.6 + 0.4 / 9.0)
                        else:
                            # 0.4/9 chance it's random
                            p_obs = (1 - p_c) * (0.4 / 9.0)
                        probs[i] *= p_obs
                
                prob_sum = np.sum(probs)
                if prob_sum > 0:
                    probs /= prob_sum
                else:
                    probs = np.ones(len(states)) / len(states)
            except Exception: # BudgetError
                break
        
        # Final marginals
        final_marginals = np.zeros(10)
        for i, (c, d) in enumerate(states):
            final_marginals[c] += probs[i]
        results[qid] = int(np.argmax(final_marginals))
        
    return results
