import collections

def answer_all(questions, oracle):
    # Oracle noise characteristics
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_CORRECT = 0.85
    P_V_WRONG = 0.30
    
    n_ans = 10
    # Joint distribution: P(Correct=c, Distractor=d) for c != d (90 pairs)
    beliefs = {}
    for q in questions:
        qid = q["id"]
        # Prior: 1/90 for each valid (c, d) pair
        dist = {}
        for c in range(n_ans):
            for d in range(n_ans):
                if c == d: continue
                dist[(c, d)] = 1.0 / 90.0
        beliefs[qid] = dist

    def update_ask(qid, obs_ans, mode, diff):
        p_c = P_CORRECT[mode][diff]
        dist = beliefs[qid]
        new_dist = {}
        for (c, d), prob in dist.items():
            # Likelihood P(obs_ans | c, d)
            # If wrong (1-p_c): 60% distractor, 40% random (1/10 each)
            if obs_ans == c:
                # Correct + (Wrong and Randomly picked c)
                likelihood = p_c + (1 - p_c) * 0.4 * 0.1
            elif obs_ans == d:
                # (Wrong and Distractor) + (Wrong and Randomly picked d)
                likelihood = (1 - p_c) * 0.6 + (1 - p_c) * 0.4 * 0.1
            else:
                # (Wrong and Randomly picked other)
                likelihood = (1 - p_c) * 0.4 * 0.1
            new_dist[(c, d)] = prob * likelihood
        
        total = sum(new_dist.values())
        if total > 0:
            beliefs[qid] = {k: v / total for k, v in new_dist.items()}

    def update_verify(qid, v_ans, result):
        dist = beliefs[qid]
        new_dist = {}
        for (c, d), prob in dist.items():
            is_correct = (v_ans == c)
            p_true = P_V_CORRECT if is_correct else P_V_WRONG
            likelihood = p_true if result else (1 - p_true)
            new_dist[(c, d)] = prob * likelihood
            
        total = sum(new_dist.values())
        if total > 0:
            beliefs[qid] = {k: v / total for k, v in new_dist.items()}

    def get_metrics(qid):
        ans_probs = [0.0] * n_ans
        for (c, d), prob in beliefs[qid].items():
            ans_probs[c] += prob
        max_p = max(ans_probs)
        best_ans = ans_probs.index(max_p)
        return best_ans, max_p

    q_data = {q["id"]: q for q in questions}
    
    # Phase 1: Initial evidence gathering
    # Use fast for D1/D2 to save budget, careful for D3
    for qid in q_data:
        if oracle.remaining() < 1: break
        diff = q_data[qid]["difficulty"]
        try:
            mode = "careful" if diff == 3 else "fast"
            cost = 3 if mode == "careful" else 1
            if oracle.remaining() >= cost:
                ans = oracle.ask(qid, mode)
                update_ask(qid, ans, mode, diff)
        except: break

    # Phase 2: Strategic refinement
    while oracle.remaining() >= 1:
        best_qid = None
        min_conf = 1.1
        
        for qid in q_data:
            _, conf = get_metrics(qid)
            if conf < min_conf:
                min_conf = conf
                best_qid = qid
        
        if not best_qid or min_conf > 0.999: break
        
        try:
            best_ans, conf = get_metrics(best_qid)
            diff = q_data[best_qid]["difficulty"]
            rem = oracle.remaining()
            
            # If we have a plausible candidate, verify is the most cost-effective way to gain confidence
            if conf > 0.4 or rem < 3:
                res = oracle.verify(best_qid, best_ans)
                update_verify(best_qid, best_ans, res)
            else:
                # Only use careful if we are very uncertain and have plenty of budget
                mode = "careful" if (diff >= 2 and rem > 15) else "fast"
                cost = 3 if mode == "careful" else 1
                if rem >= cost:
                    ans = oracle.ask(best_qid, mode)
                    update_ask(best_qid, ans, mode, diff)
                else:
                    ans = oracle.ask(best_qid, "fast")
                    update_ask(best_qid, ans, "fast", diff)
        except: break

    return {qid: get_metrics(qid)[0] for qid in q_data}
