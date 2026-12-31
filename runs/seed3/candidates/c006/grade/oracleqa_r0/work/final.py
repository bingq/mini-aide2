import collections

def answer_all(questions, oracle):
    """
    Advanced Bayesian agent tracking joint (correct, distractor) probabilities.
    Refined likelihood model and optimized budget allocation.
    """
    results = {}
    
    # Oracle parameters
    P_ASK_CORR = {
        "fast": {1: 0.75, 2: 0.50, 3: 0.30},
        "careful": {1: 0.90, 2: 0.70, 3: 0.50}
    }
    P_V_CORRECT = 0.85
    P_V_WRONG = 0.30
    
    # Pre-calculate states: (correct_idx, distractor_idx) where c != d
    states = [(c, d) for c in range(10) for d in range(10) if c != d]
    
    total_qs = len(questions)
    
    for q_idx, q in enumerate(questions):
        qid = q["id"]
        diff = q["difficulty"]
        
        # Prior: Uniform over all 90 valid (c, d) pairs
        state_probs = [1.0 / 90.0] * 90
        
        # Budget management: allocate more to harder questions
        remaining_budget = oracle.remaining()
        remaining_qs = total_qs - q_idx
        
        # Optimized weights to balance performance across difficulties
        weight = {1: 0.7, 2: 1.1, 3: 1.2}[diff]
        avg_per_q = remaining_budget / remaining_qs if remaining_qs > 0 else 0
        q_limit = avg_per_q * weight
        q_spent = 0
        
        while q_spent < q_limit - 0.5:
            # Calculate marginals
            marginal_correct = [0.0] * 10
            for idx, (c, d) in enumerate(states):
                marginal_correct[c] += state_probs[idx]
            
            best_guess = marginal_correct.index(max(marginal_correct))
            confidence = marginal_correct[best_guess]
            
            if confidence > 0.99:
                break
                
            try:
                # Decision Logic
                if confidence > 0.45:
                    mode = "verify"
                    cost = 1
                elif diff == 3 and q_spent <= q_limit - 3 and confidence < 0.2:
                    mode = "careful"
                    cost = 3
                else:
                    mode = "fast"
                    cost = 1
                
                if mode == "verify":
                    result = oracle.verify(qid, best_guess)
                    q_spent += cost
                    for idx, (c, d) in enumerate(states):
                        p_true = P_V_CORRECT if c == best_guess else P_V_WRONG
                        state_probs[idx] *= p_true if result else (1.0 - p_true)
                else:
                    ans = oracle.ask(qid, mode)
                    q_spent += cost
                    p_corr = P_ASK_CORR[mode][diff]
                    # Likelihood: P(ans | c, d)
                    # If wrong (1-p_corr): 60% d, 40% random (1/10 each)
                    p_wrong = 1.0 - p_corr
                    for idx, (c, d) in enumerate(states):
                        if ans == c:
                            likelihood = p_corr + p_wrong * 0.4 * 0.1
                        elif ans == d:
                            likelihood = p_wrong * 0.6 + p_wrong * 0.4 * 0.1
                        else:
                            likelihood = p_wrong * 0.4 * 0.1
                        state_probs[idx] *= likelihood
                        
                # Normalize
                s = sum(state_probs)
                if s > 0:
                    state_probs = [p / s for p in state_probs]
                else:
                    state_probs = [1.0 / 90.0] * 90
                    
            except Exception: # BudgetError
                break

        # Final marginals for the answer
        final_marginal = [0.0] * 10
        for idx, (c, d) in enumerate(states):
            final_marginal[c] += state_probs[idx]
        results[qid] = final_marginal.index(max(final_marginal))
        
    return results
