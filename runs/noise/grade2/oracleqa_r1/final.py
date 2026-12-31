import collections

def answer_all(questions, oracle):
    results = {}
    
    # Probabilities based on difficulty
    # P(correct | mode, diff)
    P_ASK = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # P(verify=True | correct) = 0.85, P(verify=True | wrong) = 0.3
    P_V_GIVEN_C = 0.85
    P_V_GIVEN_W = 0.3

    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        
        # Prior distribution: 10 possible answers (0-9)
        probs = [0.1] * 10
        
        budget_spent = 0
        
        try:
            # Strategy: 1 careful ask (3) + 2 verify (2) = 5 units
            # Or 1 careful (3) + 1 fast (1) + 1 verify (1) = 5 units
            
            # Step 1: Initial Ask
            if oracle.remaining() >= 3:
                ans = oracle.ask(qid, "careful")
                budget_spent += 3
                p_c = P_ASK["careful"][diff]
                # Update Bayesian: P(A=i | obs)
                new_probs = []
                for i in range(10):
                    if i == ans:
                        # P(obs | correct) * P(correct)
                        likelihood = p_c + (1 - p_c) * (0.6 * 0.1 + 0.4 * 0.1) # Simplified distractor
                    else:
                        # P(obs | wrong) * P(wrong)
                        likelihood = (1 - p_c) * (0.4 * 0.1) 
                    new_probs.append(probs[i] * likelihood)
                s = sum(new_probs)
                probs = [p / s for p in new_probs]

            # Step 2: Refine with remaining 2 units
            for _ in range(2):
                if oracle.remaining() < 1:
                    break
                
                best_guess = probs.index(max(probs))
                
                # If confidence is already very high, verify it. 
                # Otherwise, if we have budget, we could ask fast, but verify is usually better for confirming.
                if probs[best_guess] > 0.4:
                    v = oracle.verify(qid, best_guess)
                    budget_spent += 1
                    new_probs = []
                    for i in range(10):
                        if i == best_guess:
                            likelihood = P_V_GIVEN_C if v else (1 - P_V_GIVEN_C)
                        else:
                            likelihood = P_V_GIVEN_W if v else (1 - P_V_GIVEN_W)
                        new_probs.append(probs[i] * likelihood)
                    s = sum(new_probs)
                    probs = [p / s for p in new_probs]
                else:
                    ans = oracle.ask(qid, "fast")
                    budget_spent += 1
                    p_c = P_ASK["fast"][diff]
                    new_probs = []
                    for i in range(10):
                        if i == ans:
                            likelihood = p_c + (1 - p_c) * 0.1
                        else:
                            likelihood = (1 - p_c) * 0.04
                        new_probs.append(probs[i] * likelihood)
                    s = sum(new_probs)
                    probs = [p / s for p in new_probs]

            results[qid] = probs.index(max(probs))

        except Exception: # Handle BudgetError or unexpected issues
            if qid not in results:
                results[qid] = probs.index(max(probs))
            continue

    return results
