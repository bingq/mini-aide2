import numpy as np

def answer_all(questions, oracle):
    """
    Agent using a joint Bayesian model for (Correct Answer, Distractor) 
    to account for the oracle's specific noise profile.
    """
    # Oracle probabilities
    P_ASK = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_VERIFY_T_GIVEN_C = 0.85
    P_VERIFY_T_GIVEN_W = 0.30

    results = {}
    total_q = len(questions)
    
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        
        # Joint distribution: P(Correct=c, Distractor=d)
        # There are 10 choices for c, and 9 choices for d (d != c). Total 90 states.
        # Initializing uniform prior over 90 valid states.
        joint_probs = np.zeros((10, 10))
        for c in range(10):
            for d in range(10):
                if c != d:
                    joint_probs[c, d] = 1.0 / 90.0
        
        spent = 0
        # Heuristic: allocate ~5 units per question, but allow flexibility
        max_spent = 5 if oracle.remaining() > 10 else (oracle.remaining() // (total_q - len(results)))
        
        while spent < max_spent:
            # Marginal probability of each answer being correct
            marginal_c = np.sum(joint_probs, axis=1)
            best_guess = np.argmax(marginal_c)
            confidence = marginal_c[best_guess]
            
            if confidence > 0.96:
                break
            
            try:
                # Strategy: Ask if confidence is low, Verify if we have a lead
                if confidence < 0.5 or spent < 2:
                    mode = "careful" if (diff >= 2 and spent == 0 and oracle.remaining() > 10) else "fast"
                    val = oracle.ask(qid, mode)
                    cost = 3 if mode == "careful" else 1
                    spent += cost
                    
                    p_c = P_ASK[mode][diff]
                    # Update joint distribution
                    new_probs = np.zeros((10, 10))
                    for c in range(10):
                        for d in range(10):
                            if c == d: continue
                            if val == c:
                                likelihood = p_c
                            elif val == d:
                                likelihood = (1 - p_c) * 0.6
                            else:
                                likelihood = (1 - p_c) * 0.4 / 8.0
                            new_probs[c, d] = joint_probs[c, d] * likelihood
                    joint_probs = new_probs
                else:
                    # Verify the current best candidate
                    res = oracle.verify(qid, int(best_guess))
                    spent += 1
                    
                    new_probs = np.zeros((10, 10))
                    for c in range(10):
                        for d in range(10):
                            if c == d: continue
                            if c == best_guess:
                                likelihood = P_VERIFY_T_GIVEN_C if res else (1 - P_VERIFY_T_GIVEN_C)
                            else:
                                likelihood = P_VERIFY_T_GIVEN_W if res else (1 - P_VERIFY_T_GIVEN_W)
                            new_probs[c, d] = joint_probs[c, d] * likelihood
                    joint_probs = new_probs
                
                # Normalize
                sum_p = np.sum(joint_probs)
                if sum_p > 0:
                    joint_probs /= sum_p
                else:
                    # Fallback if probabilities collapse
                    joint_probs = np.zeros((10, 10))
                    for c in range(10):
                        for d in range(10):
                            if c != d: joint_probs[c, d] = 1.0 / 90.0
                            
            except Exception:
                break
        
        # Final decision based on marginals
        marginal_c = np.sum(joint_probs, axis=1)
        results[qid] = int(np.argmax(marginal_c))
        
    return results
