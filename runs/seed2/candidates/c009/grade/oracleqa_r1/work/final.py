import collections

def answer_all(questions, oracle):
    # Probabilities based on difficulty
    # P(correct | mode, difficulty)
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # P(verify=True | correct) = 0.85, P(verify=True | wrong) = 0.3
    
    # State for each question: joint distribution of (correct_answer, distractor)
    # There are 10 * 9 = 90 possible (c, d) pairs.
    states = {}
    for q in questions:
        qid = q["id"]
        # Initial prior: uniform over all 90 valid (c, d) pairs
        dist = {}
        for c in range(10):
            for d in range(10):
                if c != d:
                    dist[(c, d)] = 1.0 / 90.0
        states[qid] = {"dist": dist, "diff": q["difficulty"], "id": qid}

    def get_prob_correct(dist):
        probs = [0.0] * 10
        for (c, d), p in dist.items():
            probs[c] += p
        return probs

    def update_ask(qid, mode, result):
        state = states[qid]
        p_c = P_CORRECT[mode][state["diff"]]
        new_dist = {}
        total = 0.0
        for (c, d), p in state["dist"].items():
            # Likelihood P(result | c, d)
            # If wrong, 0.6 chance it's d, 0.4 chance it's random among all 9 wrong answers.
            if result == c:
                likelihood = p_c
            elif result == d:
                likelihood = (1 - p_c) * (0.6 + 0.4 / 9.0)
            else:
                likelihood = (1 - p_c) * (0.4 / 9.0)
            
            new_val = p * likelihood
            new_dist[(c, d)] = new_val
            total += new_val
        
        if total > 0:
            for k in new_dist:
                new_dist[k] /= total
            state["dist"] = new_dist

    def update_verify(qid, answer, result):
        state = states[qid]
        new_dist = {}
        total = 0.0
        for (c, d), p in state["dist"].items():
            # Likelihood P(verify_result | c, d)
            if result: # Oracle said True
                likelihood = 0.85 if c == answer else 0.3
            else: # Oracle said False
                likelihood = 0.15 if c == answer else 0.7
            
            new_val = p * likelihood
            new_dist[(c, d)] = new_val
            total += new_val
        
        if total > 0:
            for k in new_dist:
                new_dist[k] /= total
            state["dist"] = new_dist

    # Step 1: Initial pass - get one fast answer for everyone to establish a baseline
    for q in questions:
        if oracle.remaining() >= 1:
            try:
                res = oracle.ask(q["id"], "fast")
                update_ask(q["id"], "fast", res)
            except:
                break

    # Step 2: Iteratively improve questions with the highest potential gain
    while oracle.remaining() >= 1:
        best_qid = None
        best_action = None
        max_gain = -1.0
        
        current_budget = oracle.remaining()
        
        for qid, state in states.items():
            probs = get_prob_correct(state["dist"])
            conf = max(probs)
            if conf > 0.98:
                continue
            
            # Heuristic: Prioritize lower difficulty and lower confidence
            # We use a simple score to pick the next question to improve
            gain = (1.0 - conf) / state["diff"]
            if gain > max_gain:
                max_gain = gain
                best_qid = qid
        
        if not best_qid:
            break
            
        try:
            state = states[best_qid]
            probs = get_prob_correct(state["dist"])
            best_guess = probs.index(max(probs))
            conf = max(probs)
            
            # Decision Logic:
            # 1. If confidence is very low, we need more info (ask).
            # 2. If confidence is medium/high, verify the best guess.
            # 3. Use 'careful' only if budget is high and difficulty is high.
            
            if conf < 0.4:
                if current_budget > 10 and state["diff"] == 3:
                    res = oracle.ask(best_qid, "careful")
                    update_ask(best_qid, "careful", res)
                else:
                    res = oracle.ask(best_qid, "fast")
                    update_ask(best_qid, "fast", res)
            else:
                res = oracle.verify(best_qid, best_guess)
                update_verify(best_qid, best_guess, res)
        except:
            break

    # Final results
    results = {}
    for qid, state in states.items():
        probs = get_prob_correct(state["dist"])
        results[qid] = probs.index(max(probs))
    return results
