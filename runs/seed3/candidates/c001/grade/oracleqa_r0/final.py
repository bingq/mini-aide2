import math

def answer_all(questions, oracle):
    """
    An improved Bayesian agent tracking the joint distribution of (Answer, Distractor).
    """
    n_questions = len(questions)
    
    # Oracle probabilities
    # p_correct for ask(mode)
    p_ask_c = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    p_v_c = 0.85  # P(verify=True | correct)
    p_v_w = 0.30  # P(verify=True | wrong)

    # Precompute possible (A, D) pairs where A != D
    pairs = [(a, d) for a in range(10) for d in range(10) if a != d]
    
    results = {}

    for idx, q in enumerate(questions):
        qid = q["id"]
        diff = q["difficulty"]
        
        # Joint probability distribution P(A=a, D=d)
        # 90 pairs, initially uniform
        probs = [1.0 / 90.0] * 90
        
        # Dynamic budget allocation
        current_budget = oracle.remaining()
        questions_left = n_questions - idx
        # Weighting: Diff 1: 1.0, Diff 2: 1.4, Diff 3: 2.0
        weights = {1: 1.0, 2: 1.4, 3: 2.0}
        remaining_weights = sum(weights[questions[k]["difficulty"]] for k in range(idx, n_questions))
        q_budget = (weights[diff] / remaining_weights) * current_budget
        
        spent = 0
        
        try:
            while spent <= q_budget - 1:
                # Calculate marginal probability of each answer
                marg_a = [0.0] * 10
                for i, (a, d) in enumerate(pairs):
                    marg_a[a] += probs[i]
                
                max_p = max(marg_a)
                best_ans = marg_a.index(max_p)
                
                if max_p > 0.96:
                    break
                
                # Decision Logic
                # Always start with a fast ask to narrow down candidates
                if spent == 0:
                    action, mode = "ask", "fast"
                # If we have a strong candidate, verify it
                elif max_p > 0.4:
                    action, mode = "verify", None
                # Otherwise, ask for more info
                else:
                    # Only use careful if difficulty is high and we have budget
                    if diff == 3 and q_budget - spent >= 3:
                        action, mode = "ask", "careful"
                    else:
                        action, mode = "ask", "fast"

                if action == "ask":
                    obs = oracle.ask(qid, mode)
                    cost = 3 if mode == "careful" else 1
                    spent += cost
                    
                    pc = p_ask_c[mode][diff]
                    pw = 1.0 - pc
                    
                    new_probs = []
                    for i, (a, d) in enumerate(pairs):
                        if obs == a:
                            likelihood = pc
                        elif obs == d:
                            # 60% fixed distractor + 40% random chance (1/9)
                            likelihood = pw * (0.6 + 0.4 / 9.0)
                        else:
                            # 40% random chance (1/9)
                            likelihood = pw * (0.4 / 9.0)
                        new_probs.append(probs[i] * likelihood)
                    probs = new_probs
                    
                elif action == "verify":
                    obs_bool = oracle.verify(qid, best_ans)
                    spent += 1
                    
                    new_probs = []
                    for i, (a, d) in enumerate(pairs):
                        if a == best_ans:
                            likelihood = p_v_c if obs_bool else (1.0 - p_v_c)
                        else:
                            likelihood = p_v_w if obs_bool else (1.0 - p_v_w)
                        new_probs.append(probs[i] * likelihood)
                    probs = new_probs

                # Normalize
                s = sum(probs)
                if s > 0:
                    probs = [p / s for p in probs]
                else:
                    probs = [1.0 / 90.0] * 90

            # Final answer selection
            marg_a = [0.0] * 10
            for i, (a, d) in enumerate(pairs):
                marg_a[a] += probs[i]
            results[qid] = marg_a.index(max(marg_a))
            
        except Exception:
            # Fallback to current best guess on budget error
            marg_a = [0.0] * 10
            for i, (a, d) in enumerate(pairs):
                marg_a[a] += probs[i]
            results[qid] = marg_a.index(max(marg_a))

    # Final safety check
    for q in questions:
        if q["id"] not in results:
            results[q["id"]] = 0
            
    return results
