import numpy as np

def answer_all(questions, oracle):
    results = {}
    n_q = len(questions)
    
    # Oracle performance constants
    P_ASK_CORR = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_CORR = 0.85
    P_V_WRONG = 0.3
    
    # Precompute (answer, distractor) pairs
    pairs = []
    for a in range(10):
        for d in range(10):
            if a != d:
                pairs.append((a, d))
    pairs = np.array(pairs) # Shape (90, 2)

    # Process questions
    for idx, q in enumerate(questions):
        qid = q["id"]
        diff = q["difficulty"]
        
        # Initial uniform prior over 90 pairs
        probs = np.ones(90) / 90.0
        spent = 0
        
        # Dynamic budget: allocate more to harder questions
        # Average budget is 5. Target: Diff 1: 3, Diff 2: 5, Diff 3: 8
        # Adjust based on remaining global budget
        rem_q = n_q - idx
        avg_rem = oracle.remaining() / rem_q if rem_q > 0 else 0
        
        if diff == 1:
            max_spend = min(avg_rem, 3)
        elif diff == 2:
            max_spend = min(avg_rem * 1.1, 6)
        else:
            max_spend = min(avg_rem * 1.4, 9)

        while spent < max_spend and oracle.remaining() > 0:
            # Calculate marginals for answers
            marginal_a = np.zeros(10)
            for i in range(90):
                marginal_a[pairs[i, 0]] += probs[i]
            
            best_a = np.argmax(marginal_a)
            conf = marginal_a[best_a]
            
            # High confidence threshold
            if conf > 0.97:
                break
            
            try:
                # Strategy: Verify if we have a plausible candidate, else Ask
                # Verify is cost 1, Ask is 1 or 3.
                if conf > 0.45 and spent <= max_spend - 1:
                    res = oracle.verify(qid, int(best_a))
                    spent += 1
                    # Bayesian Update for Verify
                    for i in range(90):
                        a, d = pairs[i]
                        likelihood = P_V_CORR if a == best_a else P_V_WRONG
                        if not res: likelihood = 1.0 - likelihood
                        probs[i] *= likelihood
                else:
                    # Choose mode: Careful for hard questions if budget allows
                    mode = "careful" if (diff >= 2 and spent <= max_spend - 3 and oracle.remaining() >= 3) else "fast"
                    cost = 3 if mode == "careful" else 1
                    if oracle.remaining() < cost:
                        break
                    
                    val = oracle.ask(qid, mode)
                    spent += cost
                    
                    p_c = P_ASK_CORR[mode][diff]
                    # Error model: 0.6 fixed distractor, 0.4 random (uniform over 9)
                    p_dist = (1 - p_c) * (0.6 + 0.4 / 9.0)
                    p_rand = (1 - p_c) * (0.4 / 9.0)
                    
                    # Bayesian Update for Ask
                    for i in range(90):
                        a, d = pairs[i]
                        if val == a:
                            probs[i] *= p_c
                        elif val == d:
                            probs[i] *= p_dist
                        else:
                            probs[i] *= p_rand
                
                # Normalize distribution
                sum_p = np.sum(probs)
                if sum_p > 0:
                    probs /= sum_p
                else:
                    probs = np.ones(90) / 90.0
                    
            except Exception:
                break
        
        # Select answer with highest marginal probability
        final_marginal = np.zeros(10)
        for i in range(90):
            final_marginal[pairs[i, 0]] += probs[i]
        results[qid] = int(np.argmax(final_marginal))
        
    return results
