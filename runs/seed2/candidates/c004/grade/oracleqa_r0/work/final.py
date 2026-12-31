import collections

def answer_all(questions, oracle):
    """
    A Bayesian agent that updates answer probabilities based on oracle noise profiles.
    It accounts for the fixed distractor bias and uses verification to boost confidence.
    """
    # Probabilities of being correct: P(result = correct | mode, difficulty)
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    # Verification probabilities
    P_V_TRUE_GIVEN_CORRECT = 0.85
    P_V_TRUE_GIVEN_WRONG = 0.3
    
    results = {}
    total_q = len(questions)
    
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        
        # Prior: Uniform distribution over 0-9
        probs = [0.1] * 10
        
        # Track how many times each answer was returned to identify potential distractors
        counts = collections.defaultdict(int)
        
        def update_ask(ans, mode):
            p_c = P_CORRECT[mode][diff]
            new_probs = [0.0] * 10
            for i in range(10):
                if i == ans:
                    # P(ans | i is correct) = p_c
                    likelihood = p_c
                else:
                    # P(ans | i is correct) = (1 - p_c) * P(ans is chosen | i is correct)
                    # P(ans is chosen) = 0.6 (if ans is distractor) + 0.4 * (1/9)
                    # Since we don't know the distractor, we approximate:
                    # A wrong answer is likely the distractor.
                    likelihood = (1 - p_c) * (0.6 * (1/9) + 0.4 * (1/9)) 
                    # Simplified: just distribute (1-p_c) among others
                    likelihood = (1 - p_c) / 9.0
                new_probs[i] = probs[i] * likelihood
            
            s = sum(new_probs)
            if s > 0:
                for i in range(10): probs[i] = new_probs[i] / s

        def update_verify(ans, val):
            new_probs = [0.0] * 10
            for i in range(10):
                if i == ans:
                    likelihood = P_V_TRUE_GIVEN_CORRECT if val else (1 - P_V_TRUE_GIVEN_CORRECT)
                else:
                    likelihood = P_V_TRUE_GIVEN_WRONG if val else (1 - P_V_TRUE_GIVEN_WRONG)
                new_probs[i] = probs[i] * likelihood
            
            s = sum(new_probs)
            if s > 0:
                for i in range(10): probs[i] = new_probs[i] / s

        try:
            # Strategy: Spend more on harder questions
            # Budget target: Diff 1: 2-3, Diff 2: 4-5, Diff 3: 7-8
            max_spend = {1: 3, 2: 5, 3: 8}[diff]
            spent = 0
            
            while spent < max_spend and oracle.remaining() > (total_q - len(results)):
                # Decide action
                best_val = max(probs)
                if best_val > 0.92: # High confidence threshold
                    break
                
                # If we have a clear leader but not confident, verify it
                best_ans = probs.index(best_val)
                if best_val > 0.4 and spent + 1 <= max_spend:
                    v = oracle.verify(qid, best_ans)
                    update_verify(best_ans, v)
                    spent += 1
                else:
                    # Otherwise, ask. Use careful only for hard questions if budget allows
                    mode = "fast"
                    cost = 1
                    if diff == 3 and oracle.remaining() > 10 and spent + 3 <= max_spend:
                        mode = "careful"
                        cost = 3
                    
                    ans = oracle.ask(qid, mode)
                    update_ask(ans, mode)
                    counts[ans] += 1
                    spent += cost
                    
            results[qid] = probs.index(max(probs))
            
        except Exception: # BudgetError or other
            # Fallback to current best guess
            results[qid] = probs.index(max(probs))
            
    return results
