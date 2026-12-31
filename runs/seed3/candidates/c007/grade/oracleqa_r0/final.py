import math

def answer_all(questions, oracle):
    """
    A Bayesian agent tracking the joint probability of (correct_answer, fixed_distractor).
    It uses a dynamic priority-based refinement strategy to allocate the shared budget.
    """
    # Oracle parameters
    P_ASK = {
        1: {"fast": 0.75, "careful": 0.90},
        2: {"fast": 0.50, "careful": 0.70},
        3: {"fast": 0.30, "careful": 0.50}
    }
    P_V_CORRECT = 0.85
    P_V_WRONG = 0.30
    
    # State space: (correct_answer, fixed_distractor)
    # There are 10 possible correct answers and 9 possible distractors for each.
    states = [(c, d) for c in range(10) for d in range(10) if c != d]
    
    # Initialize beliefs for all questions
    beliefs = []
    for q in questions:
        beliefs.append({
            "id": q["id"],
            "diff": q["difficulty"],
            "probs": [1.0 / 90.0] * 90,
            "cost_spent": 0,
            "finished": False
        })

    def update_ask(b, obs_a, mode):
        p_c = P_ASK[b["diff"]][mode]
        p_w = 1.0 - p_c
        for idx, (c, d) in enumerate(states):
            if obs_a == c:
                likelihood = p_c
            elif obs_a == d:
                # 60% fixed distractor + 40% random (1/9 chance among all wrong)
                likelihood = p_w * (0.6 + 0.4 / 9.0)
            else:
                # 40% random (1/9 chance among all wrong)
                likelihood = p_w * (0.4 / 9.0)
            b["probs"][idx] *= likelihood
        s = sum(b["probs"])
        if s > 1e-18:
            b["probs"] = [p / s for p in b["probs"]]

    def update_verify(b, ans, res):
        for idx, (c, d) in enumerate(states):
            is_correct = (c == ans)
            if res: # Oracle said True
                likelihood = P_V_CORRECT if is_correct else P_V_WRONG
            else: # Oracle said False
                likelihood = (1.0 - P_V_CORRECT) if is_correct else (1.0 - P_V_WRONG)
            b["probs"][idx] *= likelihood
        s = sum(b["probs"])
        if s > 1e-18:
            b["probs"] = [p / s for p in b["probs"]]

    def get_metrics(b):
        marginal = [0.0] * 10
        for idx, (c, d) in enumerate(states):
            marginal[c] += b["probs"][idx]
        best_val = max(marginal)
        return marginal.index(best_val), best_val

    # Step 1: Initial baseline - establish a starting point for all questions
    for b in beliefs:
        rem = oracle.remaining()
        if rem < 1: break
        try:
            # Use careful for D3 initially as it's very noisy; fast for others.
            mode = "careful" if (b["diff"] == 3 and rem >= 3) else "fast"
            ans = oracle.ask(b["id"], mode)
            update_ask(b, ans, mode)
            b["cost_spent"] += (3 if mode == "careful" else 1)
        except: break

    # Step 2: Priority-based refinement
    while oracle.remaining() > 0:
        best_q_to_improve = None
        max_priority = -1.0
        
        for b in beliefs:
            if b["finished"]: continue
            ans, conf = get_metrics(b)
            
            # Difficulty-based thresholds for stopping
            threshold = 0.99 if b["diff"] == 1 else (0.96 if b["diff"] == 2 else 0.92)
            
            # Cap spending to prevent one hard question from eating the whole budget
            if conf < threshold and b["cost_spent"] < 16:
                uncertainty = 1.0 - conf
                # Equal priority across difficulties to capture easy wins first
                priority = uncertainty
                if priority > max_priority:
                    max_priority = priority
                    best_q_to_improve = b
            else:
                b["finished"] = True
        
        if not best_q_to_improve:
            break
            
        b = best_q_to_improve
        ans, conf = get_metrics(b)
        rem = oracle.remaining()
        
        try:
            # Decision logic for next action: prioritize cheap information
            if conf > 0.25 and rem >= 1:
                # Verification is very cost-effective even at lower confidence
                res = oracle.verify(b["id"], ans)
                update_verify(b, ans, res)
                b["cost_spent"] += 1
            elif rem >= 1:
                # Default to fast ask; Bayesian model handles the noise well
                new_ans = oracle.ask(b["id"], "fast")
                update_ask(b, new_ans, "fast")
                b["cost_spent"] += 1
            else:
                break
        except:
            break

    # Final results
    results = {}
    for b in beliefs:
        ans, _ = get_metrics(b)
        results[b["id"]] = ans
    return results
