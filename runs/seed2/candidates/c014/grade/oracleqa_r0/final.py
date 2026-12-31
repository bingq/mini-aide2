import math

def answer_all(questions, oracle):
    """
    An agent that uses Bayesian inference to maintain a probability distribution over 
    possible answers for each question. It accounts for the 'fixed distractor' 
    mechanism by marginalizing over all possible distractor identities.
    """
    
    # Probabilities for ask(mode)
    # P(correct)
    P_ASK = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    # P(verify=True | correct) and P(verify=True | wrong)
    P_V_CORRECT = 0.85
    P_V_WRONG = 0.3

    def get_posterior(observations, diff):
        """
        observations: list of ("ask", mode, result) or ("verify", answer, result)
        Returns a list of 10 probabilities.
        """
        # Prior: P(C=i, D=j) = 1/10 * 1/9 if i != j else 0
        joint_probs = [[0.0] * 10 for _ in range(10)]
        for i in range(10):
            for j in range(10):
                if i != j:
                    joint_probs[i][j] = 1.0 / 90.0
        
        for obs in observations:
            type = obs[0]
            if type == "ask":
                mode, result = obs[1], obs[2]
                p = P_ASK[mode][diff]
                for i in range(10):
                    for j in range(10):
                        if i == j: continue
                        # Likelihood P(result | C=i, D=j)
                        if result == i:
                            likelihood = p
                        elif result == j:
                            likelihood = (1 - p) * 0.6
                        else:
                            likelihood = (1 - p) * 0.4 / 8
                        joint_probs[i][j] *= likelihood
            else: # verify
                ans, result = obs[1], obs[2]
                for i in range(10):
                    # P(verify_result | C=i)
                    if i == ans:
                        likelihood = P_V_CORRECT if result else (1 - P_V_CORRECT)
                    else:
                        likelihood = P_V_WRONG if result else (1 - P_V_WRONG)
                    for j in range(10):
                        joint_probs[i][j] *= likelihood
            
            # Normalize to prevent underflow
            total = sum(sum(row) for row in joint_probs)
            if total > 0:
                for i in range(10):
                    for j in range(10):
                        joint_probs[i][j] /= total
            else:
                # Reset to uniform if something goes wrong
                for i in range(10):
                    for j in range(10):
                        joint_probs[i][j] = 1.0/90.0 if i != j else 0.0

        # Marginalize over D to get P(C=i)
        c_probs = [sum(joint_probs[i]) for i in range(10)]
        return c_probs

    results = {}
    
    # We have a total budget of 5 * len(questions). 
    # Strategy: 
    # 1. Ask once (fast).
    # 2. If confidence is low, ask again or verify.
    # 3. Repeat until budget per question (approx 5) is used.
    
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        obs = []
        
        try:
            # Step 1: Initial fast ask
            if oracle.remaining() >= 1:
                res = oracle.ask(qid, "fast")
                obs.append(("ask", "fast", res))
            
            # Step 2: Iterative improvement
            # We aim for ~5 units per question.
            while oracle.remaining() >= 1:
                probs = get_posterior(obs, diff)
                max_p = max(probs)
                best_a = probs.index(max_p)
                
                # Heuristic: if we are very confident, stop or verify.
                # If we have lots of budget, be more thorough.
                # If diff is high, we need more evidence.
                
                spent = sum(1 if o[0]=="ask" and o[1]=="fast" else 3 if o[0]=="ask" and o[1]=="careful" else 1 for o in obs)
                
                if spent >= 5 or max_p > 0.95:
                    break
                
                # Decide next move
                if max_p > 0.7:
                    # Verify the best candidate
                    res = oracle.verify(qid, best_a)
                    obs.append(("verify", best_a, res))
                else:
                    # Not confident, ask again
                    # Use careful if difficulty is high and we have budget
                    if diff >= 2 and oracle.remaining() >= 3 and spent <= 1:
                        res = oracle.ask(qid, "careful")
                        obs.append(("ask", "careful", res))
                    else:
                        res = oracle.ask(qid, "fast")
                        obs.append(("ask", "fast", res))
            
            # Final decision
            final_probs = get_posterior(obs, diff)
            results[qid] = final_probs.index(max(final_probs))
            
        except Exception: # Handle BudgetError or unexpected issues
            # Fallback to current best or 0
            if obs:
                final_probs = get_posterior(obs, diff)
                results[qid] = final_probs.index(max(final_probs))
            else:
                results[qid] = 0
                
    return results
