import collections

def answer_all(questions, oracle):
    num_questions = len(questions)
    total_budget = num_questions * 5
    
    # Probabilities: P(correct) for (difficulty, mode)
    P_CORRECT = {
        (1, "fast"): 0.75, (1, "careful"): 0.9,
        (2, "fast"): 0.5,  (2, "careful"): 0.7,
        (3, "fast"): 0.3,  (3, "careful"): 0.5
    }
    # P(True | correct) and P(True | wrong) for verify
    P_V_CORRECT = 0.85
    P_V_WRONG = 0.3

    # State for each question: Joint distribution P(Correct=i, Distractor=j)
    # i != j, so 90 possible states.
    state = {}
    for q in questions:
        # Initialize uniform distribution over 90 possible (correct, distractor) pairs
        dist = [[0.0 for _ in range(10)] for _ in range(10)]
        for i in range(10):
            for j in range(10):
                if i != j:
                    dist[i][j] = 1.0 / 90.0
        state[q["id"]] = {
            "dist": dist,
            "difficulty": q["difficulty"],
            "id": q["id"],
            "queries": 0
        }

    def update_ask(q_id, mode, result):
        s = state[q_id]
        diff = s["difficulty"]
        p_c = P_CORRECT[(diff, mode)]
        new_dist = [[0.0 for _ in range(10)] for _ in range(10)]
        
        for i in range(10):
            for j in range(10):
                if i == j: continue
                # P(Observed=result | Correct=i, Distractor=j)
                if i == result:
                    likelihood = p_c
                elif j == result:
                    # Distractor case: 0.6 probability of being the distractor, 
                    # plus 0.4 probability of being a random wrong choice (1/9)
                    likelihood = (1 - p_c) * (0.6 + 0.4 / 9.0)
                else:
                    # Other wrong case: 0.4 probability of being random (1/9)
                    likelihood = (1 - p_c) * (0.4 / 9.0)
                new_dist[i][j] = s["dist"][i][j] * likelihood
        
        total = sum(sum(row) for row in new_dist)
        if total > 0:
            for i in range(10):
                for j in range(10):
                    new_dist[i][j] /= total
            s["dist"] = new_dist
        s["queries"] += 1

    def update_verify(q_id, guess, result):
        s = state[q_id]
        new_dist = [[0.0 for _ in range(10)] for _ in range(10)]
        for i in range(10):
            for j in range(10):
                if i == j: continue
                p_true = P_V_CORRECT if i == guess else P_V_WRONG
                likelihood = p_true if result else (1 - p_true)
                new_dist[i][j] = s["dist"][i][j] * likelihood
        
        total = sum(sum(row) for row in new_dist)
        if total > 0:
            for i in range(10):
                for j in range(10):
                    new_dist[i][j] /= total
            s["dist"] = new_dist
        s["queries"] += 1

    def get_marginal_correct(q_id):
        s = state[q_id]
        probs = [0.0] * 10
        for i in range(10):
            probs[i] = sum(s["dist"][i])
        return probs

    # Phase 1: Initial pass. Use careful for diff 3, fast for 1 and 2.
    for q in questions:
        try:
            if oracle.remaining() >= 3 and q["difficulty"] == 3:
                res = oracle.ask(q["id"], "careful")
                update_ask(q["id"], "careful", res)
            elif oracle.remaining() >= 1:
                res = oracle.ask(q["id"], "fast")
                update_ask(q["id"], "fast", res)
        except: break

    # Phase 2: Targeted refinement
    while oracle.remaining() >= 1:
        candidates = []
        for s in state.values():
            probs = get_marginal_correct(s["id"])
            max_p = max(probs)
            # Priority: lowest confidence first
            candidates.append((max_p, s))
        
        candidates.sort(key=lambda x: x[0])
        conf, target_s = candidates[0]
        q_id = target_s["id"]
        
        # Stop if the best candidate is already very certain
        if conf > 0.98:
            break
            
        probs = get_marginal_correct(q_id)
        best_guess = probs.index(max(probs))

        try:
            # If we have a lead, verify is the most cost-effective way to gain confidence
            if conf > 0.35 and oracle.remaining() >= 1:
                res = oracle.verify(q_id, best_guess)
                update_verify(q_id, best_guess, res)
            elif oracle.remaining() >= 3 and target_s["difficulty"] == 3:
                res = oracle.ask(q_id, "careful")
                update_ask(q_id, "careful", res)
            elif oracle.remaining() >= 1:
                res = oracle.ask(q_id, "fast")
                update_ask(q_id, "fast", res)
            else:
                break
        except: break

    # Final answers
    results = {}
    for q in questions:
        probs = get_marginal_correct(q["id"])
        results[q["id"]] = probs.index(max(probs))
    
    return results
