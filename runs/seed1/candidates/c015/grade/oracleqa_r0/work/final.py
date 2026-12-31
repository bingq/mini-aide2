import collections

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    # Probabilities based on difficulty
    # P(correct | mode, difficulty)
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # P(verify=True | correct) = 0.85, P(verify=True | wrong) = 0.3
    P_V_GIVEN_C = 0.85
    P_V_GIVEN_W = 0.3

    # Initialize joint probability distribution P(C=c, D=d)
    # There are 10 possible answers for C, and for each C, 9 possible distractors D.
    # Total 90 states.
    states = []
    for c in range(10):
        for d in range(10):
            if c != d:
                states.append((c, d))
    
    q_probs = {}
    for q in questions:
        # Prior: uniform over all 90 valid (c, d) pairs
        dist = {state: 1.0 / 90.0 for state in states}
        q_probs[q["id"]] = dist

    def update_ask(qid, difficulty, mode, answer):
        p_c = P_CORRECT[mode][difficulty]
        dist = q_probs[qid]
        new_dist = {}
        total = 0.0
        for (c, d) in states:
            # Likelihood P(A=answer | C=c, D=d)
            if answer == c:
                likelihood = p_c
            elif answer == d:
                likelihood = (1 - p_c) * 0.6
            else:
                likelihood = (1 - p_c) * 0.4 / 8
            
            val = dist[(c, d)] * likelihood
            new_dist[(c, d)] = val
            total += val
        
        if total > 0:
            q_probs[qid] = {s: v / total for s, v in new_dist.items()}

    def update_verify(qid, answer, result):
        dist = q_probs[qid]
        new_dist = {}
        total = 0.0
        for (c, d) in states:
            # Likelihood P(V=result | C=c, D=d)
            is_correct = (answer == c)
            if result: # verify returned True
                likelihood = P_V_GIVEN_C if is_correct else P_V_GIVEN_W
            else: # verify returned False
                likelihood = (1 - P_V_GIVEN_C) if is_correct else (1 - P_V_GIVEN_W)
            
            val = dist[(c, d)] * likelihood
            new_dist[(c, d)] = val
            total += val
            
        if total > 0:
            q_probs[qid] = {s: v / total for s, v in new_dist.items()}

    def get_marginal_c(qid):
        marginal = collections.defaultdict(float)
        for (c, d), prob in q_probs[qid].items():
            marginal[c] += prob
        return marginal

    def get_best(qid):
        m = get_marginal_c(qid)
        best_c = max(m, key=m.get)
        return best_c, m[best_c]

    # Initial pass: ask "fast" for every question to get a baseline
    for q in questions:
        if oracle.remaining() >= 1:
            ans = oracle.ask(q["id"], "fast")
            update_ask(q["id"], q["difficulty"], "fast", ans)

    # Refinement loop: pick the question we are least confident in
    while oracle.remaining() >= 1:
        # Find question with lowest max marginal probability
        qid_to_refine = None
        min_conf = 1.1
        
        for q in questions:
            _, conf = get_best(q["id"])
            if conf < min_conf:
                min_conf = conf
                qid_to_refine = q
        
        if not qid_to_refine or min_conf > 0.98:
            break
            
        qid = qid_to_refine["id"]
        diff = qid_to_refine["difficulty"]
        best_c, conf = get_best(qid)
        
        # Strategy: If we have a decent candidate, verify it. Otherwise, ask.
        if conf > 0.4 or oracle.remaining() < 3:
            # Verify is cheap (1) and effective if we have a lead
            res = oracle.verify(qid, best_c)
            update_verify(qid, best_c, res)
        else:
            # Ask "fast" (1) to get more candidates
            ans = oracle.ask(qid, "fast")
            update_ask(qid, diff, "fast", ans)

    # Final answers
    results = {}
    for q in questions:
        best_c, _ = get_best(q["id"])
        results[q["id"]] = best_c
    return results
