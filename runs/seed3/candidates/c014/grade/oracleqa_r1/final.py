import collections

def answer_all(questions, oracle):
    # Oracle constants
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_VERIFY_TRUE_GIVEN_CORR = 0.85
    P_VERIFY_TRUE_GIVEN_WRONG = 0.30
    P_DISTRACTOR_IF_WRONG = 0.6

    # Initialize joint probabilities P(correct=c, distractor=d)
    # c in 0..9, d in 0..9, c != d. Total 90 states.
    joint_probs = {}
    q_map = {}
    for q in questions:
        qid = q["id"]
        q_map[qid] = q
        states = {}
        for c in range(10):
            for d in range(10):
                if c != d:
                    states[(c, d)] = 1.0 / 90.0
        joint_probs[qid] = states

    def update_ask(qid, obs_ans, mode):
        diff = q_map[qid]["difficulty"]
        p_c = P_CORRECT[mode][diff]
        states = joint_probs[qid]
        new_states = {}
        
        for (c, d), prob in states.items():
            # Likelihood P(obs | c, d)
            if obs_ans == c:
                likelihood = p_c
            elif obs_ans == d:
                likelihood = (1 - p_c) * P_DISTRACTOR_IF_WRONG
            else:
                # 8 other choices excluding c and d
                likelihood = (1 - p_c) * (1 - P_DISTRACTOR_IF_WRONG) / 8.0
            new_states[(c, d)] = prob * likelihood
        
        total = sum(new_states.values())
        joint_probs[qid] = {k: v / total for k, v in new_states.items()}

    def update_verify(qid, cand_ans, result):
        states = joint_probs[qid]
        new_states = {}
        for (c, d), prob in states.items():
            if c == cand_ans:
                likelihood = P_VERIFY_TRUE_GIVEN_CORR if result else (1 - P_VERIFY_TRUE_GIVEN_CORR)
            else:
                likelihood = P_VERIFY_TRUE_GIVEN_WRONG if result else (1 - P_VERIFY_TRUE_GIVEN_WRONG)
            new_states[(c, d)] = prob * likelihood
        
        total = sum(new_states.values())
        joint_probs[qid] = {k: v / total for k, v in new_states.items()}

    def get_marginal_p(qid):
        marginal = [0.0] * 10
        for (c, d), prob in joint_probs[qid].items():
            marginal[c] += prob
        return marginal

    # Phase 1: Initial Information Gathering
    for q in questions:
        if oracle.remaining() <= 0: break
        mode = "careful" if q["difficulty"] == 3 and oracle.remaining() >= 3 else "fast"
        try:
            ans = oracle.ask(q["id"], mode)
            update_ask(q["id"], ans, mode)
        except: break

    # Phase 2: Strategic Refinement
    while oracle.remaining() >= 1:
        best_qid = None
        max_priority = -1
        
        for qid in joint_probs:
            marginal = get_marginal_p(qid)
            sorted_m = sorted(marginal, reverse=True)
            conf = sorted_m[0]
            margin = sorted_m[0] - sorted_m[1]
            
            # Prioritize lower difficulty and lower confidence margins
            # Weights from the high-performing Attempt n005
            diff_weight = {1: 2.0, 2: 1.5, 3: 1.0}[q_map[qid]["difficulty"]]
            
            if conf < 0.98:
                priority = (1.0 - margin) * diff_weight
                if priority > max_priority:
                    max_priority = priority
                    best_qid = qid
        
        if not best_qid: break

        try:
            marginal = get_marginal_p(best_qid)
            best_ans = marginal.index(max(marginal))
            
            # If confidence is low, ask again to find the distractor; otherwise verify
            if max(marginal) < 0.35 and oracle.remaining() >= 1:
                ans = oracle.ask(best_qid, "fast")
                update_ask(best_qid, ans, "fast")
            else:
                res = oracle.verify(best_qid, best_ans)
                update_verify(best_qid, best_ans, res)
        except: break

    results = {}
    for qid in joint_probs:
        marginal = get_marginal_p(qid)
        results[qid] = marginal.index(max(marginal))
    return results
