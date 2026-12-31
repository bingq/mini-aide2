import math

def answer_all(questions, oracle):
    """
    Solves the QA task using Bayesian inference over the joint distribution of 
    the correct answer (C) and the fixed distractor (D).
    """
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_C = 0.85
    P_V_W = 0.3

    # Initialize joint distribution P(C=i, D=j)
    # C is the correct answer, D is the fixed distractor.
    # i != j because the distractor must be a wrong answer.
    states = []
    for i in range(10):
        for j in range(10):
            if i != j:
                states.append((i, j))
    
    q_data = {}
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        # Prior: uniform over 90 states
        dist = {state: 1.0 / 90.0 for state in states}
        q_data[qid] = {"dist": dist, "diff": diff, "id": qid}

    def get_marginal_c(dist):
        marginal = [0.0] * 10
        for (c, d), p in dist.items():
            marginal[c] += p
        return marginal

    def update_ask(dist, ans, mode, diff):
        p_c = P_CORRECT[mode][diff]
        new_dist = {}
        total = 0.0
        for (c, d), p in dist.items():
            if ans == c:
                likelihood = p_c
            elif ans == d:
                # Wrong answer is distractor with 0.6 prob, 
                # otherwise random among the 9 wrong answers.
                likelihood = (1 - p_c) * (0.6 + 0.4 / 9.0)
            else:
                # Wrong answer is random among the 9 wrong answers.
                likelihood = (1 - p_c) * (0.4 / 9.0)
            
            val = p * likelihood
            new_dist[(c, d)] = val
            total += val
        
        if total > 0:
            return {k: v / total for k, v in new_dist.items()}
        return dist

    def update_verify(dist, ans, val):
        new_dist = {}
        total = 0.0
        for (c, d), p in dist.items():
            if ans == c:
                likelihood = P_V_C if val else (1 - P_V_C)
            else:
                likelihood = P_V_W if val else (1 - P_V_W)
            
            prob = p * likelihood
            new_dist[(c, d)] = prob
            total += prob
        
        if total > 0:
            return {k: v / total for k, v in new_dist.items()}
        return dist

    # Phase 1: Initial pass. Use a balanced approach to gather evidence.
    sorted_qids = [q["id"] for q in sorted(questions, key=lambda x: x["difficulty"])]
    
    for qid in sorted_qids:
        if oracle.remaining() < 1:
            break
        
        diff = q_data[qid]["diff"]
        # For difficulty 1, fast is very efficient. For 3, careful is often needed.
        if diff == 1:
            mode = "fast"
        elif diff == 2:
            mode = "fast" if oracle.remaining() < len(questions) * 3 else "careful"
        else:
            mode = "careful" if oracle.remaining() > len(questions) * 2 else "fast"
            
        cost = 3 if mode == "careful" else 1
        if oracle.remaining() >= cost:
            ans = oracle.ask(qid, mode)
            q_data[qid]["dist"] = update_ask(q_data[qid]["dist"], ans, mode, diff)
            
            # Immediate verification helps anchor the answer
            if oracle.remaining() >= 1:
                v = oracle.verify(qid, ans)
                q_data[qid]["dist"] = update_verify(q_data[qid]["dist"], ans, v)

    # Phase 2: Dynamic refinement.
    while oracle.remaining() >= 1:
        best_qid = None
        max_p = 0.0
        target_qid = None
        
        # We want to target questions that are uncertain but solvable.
        # Prioritize by (1 - confidence) * (1 / difficulty)
        best_score = -1.0
        for qid in sorted_qids:
            marginal = get_marginal_c(q_data[qid]["dist"])
            conf = max(marginal)
            if conf < 0.99:
                # Heuristic: prioritize lower confidence and lower difficulty
                score = (1.0 - conf) / q_data[qid]["diff"]
                if score > best_score:
                    best_score = score
                    target_qid = qid
        
        if not target_qid:
            break
            
        diff = q_data[target_qid]["diff"]
        marginal = get_marginal_c(q_data[target_qid]["dist"])
        best_ans = marginal.index(max(marginal))
        conf = max(marginal)
        
        try:
            # Decision: Verify if we have a strong candidate, else Ask.
            if conf > 0.7 or oracle.remaining() < 3:
                v = oracle.verify(target_qid, best_ans)
                q_data[target_qid]["dist"] = update_verify(q_data[target_qid]["dist"], best_ans, v)
            else:
                # Use careful for difficult questions to get high-quality info
                mode = "careful" if diff >= 2 and oracle.remaining() >= 5 else "fast"
                ans = oracle.ask(target_qid, mode)
                q_data[target_qid]["dist"] = update_ask(q_data[target_qid]["dist"], ans, mode, diff)
        except:
            break

    # Final results
    results = {}
    for qid in q_data:
        marginal = get_marginal_c(q_data[qid]["dist"])
        results[qid] = marginal.index(max(marginal))
    
    # Ensure all questions are covered
    for q in questions:
        if q["id"] not in results:
            results[q["id"]] = 0
            
    return results
