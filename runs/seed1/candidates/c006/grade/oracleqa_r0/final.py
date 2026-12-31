import numpy as np

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    results = {}
    
    # Probabilities for ask(mode)
    # P(correct | mode, diff)
    p_correct_map = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    # Probabilities for verify(answer)
    # P(True | answer is correct) = 0.85
    # P(True | answer is wrong) = 0.30
    
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        
        # Joint distribution P(C=c, D=d) where c is correct, d is distractor
        # There are 10*9 = 90 valid pairs
        probs = np.zeros((10, 10))
        for c in range(10):
            for d in range(10):
                if c != d:
                    probs[c, d] = 1.0 / 90.0
        
        budget_per_q = 5
        used_on_q = 0
        
        while used_on_q < budget_per_q:
            # Strategy: 
            # If difficulty is 1, use fast + verify
            # If difficulty is 2 or 3, use careful + verify or multiple fasts
            if diff == 1:
                mode = "fast"
                cost = 1
            else:
                if budget_per_q - used_on_q >= 3:
                    mode = "careful"
                    cost = 3
                else:
                    mode = "fast"
                    cost = 1
            
            if oracle.remaining() < cost:
                break
                
            ans = oracle.ask(qid, mode)
            used_on_q += cost
            
            # Update joint distribution based on ask result
            p_c = p_correct_map[mode][diff]
            new_probs = np.zeros((10, 10))
            for c in range(10):
                for d in range(10):
                    if c == d: continue
                    
                    if ans == c:
                        likelihood = p_c
                    elif ans == d:
                        likelihood = (1 - p_c) * 0.6
                    else:
                        # 8 other wrong answers
                        likelihood = (1 - p_c) * 0.4 / 8.0
                    
                    new_probs[c, d] = probs[c, d] * likelihood
            
            if new_probs.sum() > 0:
                probs = new_probs / new_probs.sum()
            
            # Use remaining budget for verification if we have a strong candidate
            if used_on_q < budget_per_q and oracle.remaining() >= 1:
                best_c = np.argmax(probs.sum(axis=1))
                v_res = oracle.verify(qid, int(best_c))
                used_on_q += 1
                
                new_probs = np.zeros((10, 10))
                for c in range(10):
                    if v_res: # P(True | C)
                        likelihood = 0.85 if c == best_c else 0.30
                    else: # P(False | C)
                        likelihood = 0.15 if c == best_c else 0.70
                    
                    new_probs[c, :] += probs[c, :] * likelihood
                
                if new_probs.sum() > 0:
                    probs = new_probs / new_probs.sum()

        # Marginalize to find the most likely correct answer
        marginal_c = probs.sum(axis=1)
        results[qid] = int(np.argmax(marginal_c))
        
    return results
