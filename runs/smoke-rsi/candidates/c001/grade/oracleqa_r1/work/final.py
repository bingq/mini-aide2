import collections

def answer_all(questions, oracle):
    results = {}
    # P(correct | mode, difficulty)
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_TRUE_GIVEN_CORRECT = 0.85
    P_V_TRUE_GIVEN_WRONG = 0.3

    # Initialize 90-state joint distribution for each question: P(C=i, D=j)
    # C is the correct answer, D is the fixed distractor.
    states = {}
    for q in questions:
        qid = q["id"]
        dist = {}
        for i in range(10):
            for j in range(10):
                if i != j:
                    dist[(i, j)] = 1.0 / 90.0
        states[qid] = dist

    def update_ask(qid, ans, mode, diff):
        p_c = P_CORRECT[mode][diff]
        p_w = 1.0 - p_c
        new_dist = {}
        for (i, j), prob in states[qid].items():
            if i == ans:
                likelihood = p_c
            elif j == ans:
                # Wrong answer is the distractor
                likelihood = p_w * (0.6 + 0.4 / 9.0)
            else:
                # Wrong answer is random (not the distractor, not the correct)
                likelihood = p_w * (0.4 / 9.0)
            new_dist[(i, j)] = prob * likelihood
        
        s = sum(new_dist.values())
        if s > 1e-18:
            for k in new_dist: states[qid][k] = new_dist[k] / s

    def update_verify(qid, ans, result):
        new_dist = {}
        for (i, j), prob in states[qid].items():
            if i == ans:
                likelihood = P_V_TRUE_GIVEN_CORRECT if result else (1.0 - P_V_TRUE_GIVEN_CORRECT)
            else:
                likelihood = P_V_TRUE_GIVEN_WRONG if result else (1.0 - P_V_TRUE_GIVEN_WRONG)
            new_dist[(i, j)] = prob * likelihood
        
        s = sum(new_dist.values())
        if s > 1e-18:
            for k in new_dist: states[qid][k] = new_dist[k] / s

    def get_marginal(qid):
        marginal = [0.0] * 10
        for (i, j), prob in states[qid].items():
            marginal[i] += prob
        return marginal

    # Phase 1: Initial exploration
    for q in questions:
        qid, diff = q["id"], q["difficulty"]
        try:
            if oracle.remaining() < 1: break
            # Initial fast ask for everyone
            a = oracle.ask(qid, "fast")
            update_ask(qid, a, "fast", diff)
            
            # Follow up with verify for easier questions to build early confidence
            if diff < 3 and oracle.remaining() >= 1:
                v = oracle.verify(qid, a)
                update_verify(qid, a, v)
        except Exception: break

    # Phase 2: Strategic budget spending
    while oracle.remaining() >= 1:
        best_q = None
        max_priority = -1.0
        
        for q in questions:
            m = get_marginal(q["id"])
            sorted_m = sorted(m, reverse=True)
            conf = sorted_m[0]
            gap = sorted_m[0] - sorted_m[1]
            
            # Priority: focus on questions with low confidence but high potential
            # Difficulty weight: 1 is easiest to solve, 3 is hardest.
            weight = {1: 1.5, 2: 1.0, 3: 0.5}[q["difficulty"]]
            priority = (1.0 - conf) * weight * (1.0 - gap)
            
            if conf < 0.99 and priority > max_priority:
                max_priority = priority
                best_q = q
        
        if not best_q: break
        
        qid, diff = best_q["id"], best_q["difficulty"]
        m = get_marginal(qid)
        best_ans = m.index(max(m))
        
        try:
            rem = oracle.remaining()
            # If we have a strong candidate, verify it (cost 1)
            if max(m) > 0.4:
                v = oracle.verify(qid, best_ans)
                update_verify(qid, best_ans, v)
            # If we are very uncertain and have budget, use careful ask (cost 3)
            elif rem >= 3 and diff >= 2:
                a = oracle.ask(qid, "careful")
                update_ask(qid, a, "careful", diff)
            # Otherwise, fast ask (cost 1)
            elif rem >= 1:
                a = oracle.ask(qid, "fast")
                update_ask(qid, a, "fast", diff)
            else: break
        except Exception: break

    for q in questions:
        m = get_marginal(q["id"])
        results[q["id"]] = m.index(max(m))
    return results
