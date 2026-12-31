import collections

def answer_all(questions, oracle):
    """
    Bayesian agent that models the joint probability of the correct answer 
    and the fixed distractor to better interpret noisy oracle responses.
    """
    results = {}
    num_questions = len(questions)
    
    # Oracle probabilities
    # P(correct) for ask(mode)
    p_ask_corr = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # P(True | correct) and P(True | wrong) for verify()
    p_v_c = 0.85
    p_v_w = 0.3

    for i, q in enumerate(questions):
        qid = q["id"]
        diff = q["difficulty"]
        
        # Joint distribution: P(C=c, D=d) where c is correct, d is distractor
        # There are 10*9 = 90 possible (c, d) pairs.
        joint_probs = {}
        for c in range(10):
            for d in range(10):
                if c != d:
                    joint_probs[(c, d)] = 1.0 / 90.0
        
        # Budget allocation: scale based on difficulty and remaining resources
        avg_remaining = oracle.remaining() / (num_questions - i)
        if diff == 1:
            q_limit = min(4, avg_remaining)
        elif diff == 2:
            q_limit = avg_remaining
        else:
            q_limit = max(avg_remaining, min(8, oracle.remaining() - (num_questions - i - 1)))

        spent = 0
        while spent < q_limit:
            # Calculate marginal probability of each answer being correct
            marginals = [0.0] * 10
            for (c, d), p in joint_probs.items():
                marginals[c] += p
            
            best_ans = marginals.index(max(marginals))
            conf = marginals[best_ans]
            
            # Early exit if very confident
            if conf > 0.98:
                break

            try:
                # Decision: Verify if we have a likely candidate, otherwise Ask
                if conf > 0.45 and spent <= q_limit - 1:
                    res = oracle.verify(qid, best_ans)
                    spent += 1
                    # Update joint distribution
                    new_probs = {}
                    for (c, d), p in joint_probs.items():
                        likelihood = p_v_c if c == best_ans else p_v_w
                        if not res: likelihood = 1.0 - likelihood
                        new_probs[(c, d)] = p * likelihood
                    joint_probs = new_probs
                else:
                    mode = "careful" if (diff >= 2 and spent <= q_limit - 3 and conf < 0.6) else "fast"
                    res = oracle.ask(qid, mode)
                    spent += (3 if mode == "careful" else 1)
                    
                    p_c = p_ask_corr[mode][diff]
                    new_probs = {}
                    for (c, d), p in joint_probs.items():
                        # Likelihood P(result | C=c, D=d)
                        if res == c:
                            likelihood = p_c
                        elif res == d:
                            # 60% fixed distractor + 40% random (1/9 chance)
                            likelihood = (1 - p_c) * (0.6 + 0.4 / 9.0)
                        else:
                            # 40% random (1/9 chance)
                            likelihood = (1 - p_c) * (0.4 / 9.0)
                        new_probs[(c, d)] = p * likelihood
                    joint_probs = new_probs

                # Normalize
                total = sum(joint_probs.values())
                for k in joint_probs:
                    joint_probs[k] /= total
                    
            except Exception: # BudgetError
                break

        # Final answer selection
        final_marginals = [0.0] * 10
        for (c, d), p in joint_probs.items():
            final_marginals[c] += p
        results[qid] = final_marginals.index(max(final_marginals))
        
    return results
