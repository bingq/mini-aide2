import collections

def answer_all(questions, oracle):
    results = {}
    
    # Probabilities for ask(mode)
    # P(result=X | answer=X) = p + (1-p)*0.04 (approximate random noise)
    # P(result=X | answer!=X) = (1-p)/9 (approximate)
    ask_probs = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    # Probabilities for verify(ans)
    # P(True | correct) = 0.85, P(True | wrong) = 0.3
    # P(False | correct) = 0.15, P(False | wrong) = 0.7
    
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        probs = [0.1] * 10
        
        q_budget = 5
        while q_budget > 0:
            try:
                max_p = max(probs)
                best_ans = probs.index(max_p)
                
                # Decision: Verify if we have a strong candidate, else Ask
                if max_p > 0.7 and q_budget >= 1:
                    res = oracle.verify(qid, best_ans)
                    q_budget -= 1
                    if res: # P(T|C)=0.85, P(T|W)=0.3
                        for i in range(10):
                            probs[i] *= (0.85 if i == best_ans else 0.3)
                    else: # P(F|C)=0.15, P(F|W)=0.7
                        for i in range(10):
                            probs[i] *= (0.15 if i == best_ans else 0.7)
                else:
                    mode = "careful" if (diff > 1 and q_budget >= 3) else "fast"
                    cost = 3 if mode == "careful" else 1
                    if q_budget < cost:
                        break
                    
                    res_ans = oracle.ask(qid, mode)
                    q_budget -= cost
                    p_corr = ask_probs[mode][diff]
                    p_wrong = (1 - p_corr)
                    
                    for i in range(10):
                        if i == res_ans:
                            # Simplified: ignore distractor specificity for robustness
                            probs[i] *= (p_corr + p_wrong * 0.1)
                        else:
                            probs[i] *= (p_wrong * 0.1)
                
                # Normalize
                s = sum(probs)
                probs = [p / s for p in probs]
                
            except Exception: # Handle BudgetError or unexpected issues
                break
        
        results[qid] = probs.index(max(probs))
        
    return results
