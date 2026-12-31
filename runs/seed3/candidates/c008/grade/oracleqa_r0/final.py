import math

def answer_all(questions, oracle):
    # Probabilities for ask(mode, difficulty)
    # P(result = correct | difficulty, mode)
    p_ask = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    # Probabilities for verify(answer)
    # P(True | answer is correct) = 0.85
    # P(True | answer is wrong) = 0.30
    P_V_T_CORRECT = 0.85
    P_V_T_WRONG = 0.30
    
    results = {}
    
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        
        # Prior: uniform distribution over 0-9
        probs = [0.1] * 10
        
        def update_ask(ans, mode):
            p_corr = p_ask[mode][diff]
            # Simplified: if wrong, assume uniform distribution over other 9
            p_wrong = (1 - p_corr) / 9.0
            
            new_probs = []
            for i in range(10):
                likelihood = p_corr if i == ans else p_wrong
                new_probs.append(probs[i] * likelihood)
            
            total = sum(new_probs)
            for i in range(10):
                probs[i] = new_probs[i] / total

        def update_verify(ans, val):
            new_probs = []
            for i in range(10):
                if i == ans:
                    likelihood = P_V_T_CORRECT if val else (1 - P_V_T_CORRECT)
                else:
                    likelihood = P_V_T_WRONG if val else (1 - P_V_T_WRONG)
                new_probs.append(probs[i] * likelihood)
            
            total = sum(new_probs)
            for i in range(10):
                probs[i] = new_probs[i] / total

        try:
            # Strategy: Spend 5 units per question
            # 1. Initial Ask (Cost 1)
            if oracle.remaining() >= 1:
                ans = oracle.ask(qid, "fast")
                update_ask(ans, "fast")
            
            # 2. Iterative refinement (Cost 4 remaining)
            for _ in range(4):
                if oracle.remaining() < 1:
                    break
                
                best_ans = probs.index(max(probs))
                conf = max(probs)
                
                # If we are very confident, we might still verify to be sure,
                # or if we are not confident, we ask again.
                if conf < 0.8:
                    # If confidence is low, alternate between asking and verifying
                    if _ % 2 == 0:
                        ans = oracle.ask(qid, "fast")
                        update_ask(ans, "fast")
                    else:
                        val = oracle.verify(qid, best_ans)
                        update_verify(best_ans, val)
                else:
                    # If confidence is high, just verify the best answer
                    val = oracle.verify(qid, best_ans)
                    update_verify(best_ans, val)
                    
        except Exception: # Handle BudgetError or unexpected issues
            pass
            
        results[qid] = probs.index(max(probs))
        
    return results
