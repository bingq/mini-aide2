import collections

def answer_all(questions, oracle):
    """
    Bayesian agent that maintains a probability distribution over answers (0-9)
    for each question and uses the budget to maximize total expected accuracy.
    """
    # Constants based on Oracle API
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # P(verify=True | correct) = 0.85, P(verify=True | wrong) = 0.3
    P_V_C, P_V_W = 0.85, 0.3
    
    results = {}
    n_questions = len(questions)
    total_budget = n_questions * 5
    
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        
        # Prior: Uniform distribution over 10 possible answers
        probs = [0.1] * 10
        
        def update_probs_ask(obs_ans, mode):
            p_c = P_CORRECT[mode][diff]
            # If wrong, 0.6 chance it's a fixed distractor, 0.4 chance it's random
            # Simplified update: assume wrong answers are distributed among others
            p_w_each = (1 - p_c) / 9
            new_probs = []
            for i in range(10):
                likelihood = p_c if i == obs_ans else p_w_each
                new_probs.append(probs[i] * likelihood)
            s = sum(new_probs)
            return [p / s for p in new_probs]

        def update_probs_verify(ans, result):
            new_probs = []
            for i in range(10):
                if i == ans:
                    likelihood = P_V_C if result else (1 - P_V_C)
                else:
                    likelihood = P_V_W if result else (1 - P_V_W)
                new_probs.append(probs[i] * likelihood)
            s = sum(new_probs)
            return [p / s for p in new_probs]

        try:
            # Step 1: Initial query
            # Use 'careful' for hard questions, 'fast' for easy ones
            mode = "careful" if diff >= 2 else "fast"
            ans = oracle.ask(qid, mode)
            probs = update_probs_ask(ans, mode)
            
            # Step 2: Refine while budget allows (target ~5 units per question)
            # We stop if confidence is high (>0.85) or we've spent 5-6 units
            spent = 3 if mode == "careful" else 1
            while max(probs) < 0.85 and oracle.remaining() > (n_questions * 0.5):
                best_ans = probs.index(max(probs))
                
                # If confidence is very low, ask again; if medium, verify
                if max(probs) < 0.4 and oracle.remaining() >= (spent + 3):
                    mode = "careful" if diff == 3 else "fast"
                    ans = oracle.ask(qid, mode)
                    probs = update_probs_ask(ans, mode)
                    spent += (3 if mode == "careful" else 1)
                elif oracle.remaining() >= 1:
                    v = oracle.verify(qid, best_ans)
                    probs = update_probs_verify(best_ans, v)
                    spent += 1
                else:
                    break
                
                if spent >= 6: # Local budget cap to ensure coverage
                    break
                    
            results[qid] = probs.index(max(probs))
            
        except Exception: # Handle BudgetError or unexpected issues
            if qid not in results:
                results[qid] = probs.index(max(probs))
            continue

    # Fill in any missing questions if budget ran out early
    for q in questions:
        if q["id"] not in results:
            results[q["id"]] = 0
            
    return results
