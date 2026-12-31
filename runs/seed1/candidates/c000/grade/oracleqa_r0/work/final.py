import math

def answer_all(questions, oracle):
    """
    An agent that uses Bayesian inference to maintain a probability distribution 
    over answers, optimizing the budget by dynamically choosing between 
    'ask' and 'verify' based on current confidence.
    """
    results = {}
    
    # Probabilities for the oracle's behavior
    # P(result | correct)
    P_ASK = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # P(True | answer_is_correct) = 0.85, P(True | answer_is_wrong) = 0.3
    P_VERIFY_CORRECT = 0.85
    P_VERIFY_WRONG = 0.3

    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        probs = [0.1] * 10
        
        budget_spent = 0
        max_budget = 5
        
        try:
            while budget_spent < max_budget:
                # Find the most likely answer
                best_ans = probs.index(max(probs))
                confidence = probs[best_ans]
                
                # If we are very confident, stop early to save total budget
                if confidence > 0.96:
                    break
                
                # Decision: If confidence is low, ask. If moderate, verify.
                # Cost of ask("fast") is 1, verify is 1.
                if confidence < 0.4 and budget_spent <= max_budget - 1:
                    # Perform an 'ask'
                    mode = "fast"
                    ans = oracle.ask(qid, mode)
                    budget_spent += 1
                    
                    p_corr = P_ASK[mode][diff]
                    p_wrong = (1 - p_corr) / 9.0
                    
                    new_probs = []
                    for i in range(10):
                        likelihood = p_corr if i == ans else p_wrong
                        new_probs.append(probs[i] * likelihood)
                    
                    total = sum(new_probs)
                    probs = [p / total for p in new_probs]
                    
                elif budget_spent <= max_budget - 1:
                    # Perform a 'verify' on the current best candidate
                    ver = oracle.verify(qid, best_ans)
                    budget_spent += 1
                    
                    new_probs = []
                    for i in range(10):
                        if i == best_ans:
                            likelihood = P_VERIFY_CORRECT if ver else (1 - P_VERIFY_CORRECT)
                        else:
                            likelihood = P_VERIFY_WRONG if ver else (1 - P_VERIFY_WRONG)
                        new_probs.append(probs[i] * likelihood)
                    
                    total = sum(new_probs)
                    probs = [p / total for p in new_probs]
                else:
                    break

            results[qid] = probs.index(max(probs))
            
        except oracle.BudgetError:
            # If we hit the global budget limit, fill remaining with a guess or stop
            if qid not in results:
                results[qid] = probs.index(max(probs))
            break

    # Ensure all questions have an answer (even if budget ran out)
    for q in questions:
        if q["id"] not in results:
            results[q["id"]] = 0
            
    return results
