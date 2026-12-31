import collections

def answer_all(questions, oracle):
    # Oracle performance constants
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_GIVEN_C = 0.85
    P_V_GIVEN_W = 0.3

    # Initialize state for each question: joint distribution (correct, distractor)
    # 10 choices for correct, 9 for distractor = 90 pairs
    q_states = {}
    for q in questions:
        qid = q["id"]
        dist = {}
        for c in range(10):
            for d in range(10):
                if c != d:
                    dist[(c, d)] = 1.0 / 90.0
        q_states[qid] = {
            "dist": dist,
            "diff": q["difficulty"],
            "spent": 0,
            "id": qid
        }

    def get_marginal(dist):
        m = [0.0] * 10
        for (c, d), p in dist.items():
            m[c] += p
        return m

    def update_ask(dist, ans, mode, diff):
        p_c = P_CORRECT[mode][diff]
        new_dist = {}
        for (c, d), p in dist.items():
            if ans == c:
                likelihood = p_c
            elif ans == d:
                # 60% distractor + 40% random (which includes d again)
                likelihood = (1 - p_c) * (0.6 + 0.4 * (1/9))
            else:
                # 40% random (1/9 chance for each of the 9 wrong answers)
                likelihood = (1 - p_c) * (0.4 * (1/9))
            new_dist[(c, d)] = p * likelihood
        
        s = sum(new_dist.values())
        return {k: v / s for k, v in new_dist.items()} if s > 0 else dist

    def update_verify(dist, ans, v_result):
        new_dist = {}
        for (c, d), p in dist.items():
            is_correct = (c == ans)
            likelihood = P_V_GIVEN_C if is_correct else P_V_GIVEN_W
            new_dist[(c, d)] = p * (likelihood if v_result else (1 - likelihood))
        
        s = sum(new_dist.values())
        return {k: v / s for k, v in new_dist.items()} if s > 0 else dist

    # Main loop: Iteratively improve the least confident questions
    while oracle.remaining() > 0:
        # Sort questions by current confidence (lowest first)
        active_qs = []
        for qid, state in q_states.items():
            m = get_marginal(state["dist"])
            conf = max(m)
            # Stop if confidence is very high or we've spent too much on one question
            if conf < 0.995 and state["spent"] < 12:
                active_qs.append((conf, qid))
        
        if not active_qs:
            break
            
        active_qs.sort()
        
        # Pick the question with the lowest confidence to improve
        conf, qid = active_qs[0]
        state = q_states[qid]
        m = get_marginal(state["dist"])
        best_ans = m.index(max(m))
        
        try:
            # Decision logic: Verify if we have a lead, otherwise Ask
            if conf > 0.45 and oracle.remaining() >= 1:
                v = oracle.verify(qid, best_ans)
                state["dist"] = update_verify(state["dist"], best_ans, v)
                state["spent"] += 1
            else:
                # Choose mode based on difficulty and remaining budget
                mode = "fast"
                if state["diff"] == 3 and oracle.remaining() >= 3:
                    mode = "careful"
                elif state["diff"] == 2 and oracle.remaining() >= 10 and conf < 0.3:
                    mode = "careful"
                
                cost = 3 if mode == "careful" else 1
                if oracle.remaining() < cost:
                    if cost == 3 and oracle.remaining() >= 1:
                        mode = "fast"
                        cost = 1
                    else:
                        break
                
                ans = oracle.ask(qid, mode)
                state["dist"] = update_ask(state["dist"], ans, mode, state["diff"])
                state["spent"] += cost
        except Exception:
            break

    # Final results
    results = {}
    for qid, state in q_states.items():
        m = get_marginal(state["dist"])
        results[qid] = m.index(max(m))
    return results
