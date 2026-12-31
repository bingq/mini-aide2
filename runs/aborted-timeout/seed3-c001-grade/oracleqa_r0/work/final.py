import collections

def answer_all(questions, oracle):
    num_questions = len(questions)
    
    # Oracle probabilities
    p_fast_correct = {1: 0.75, 2: 0.5, 3: 0.3}
    p_careful_correct = {1: 0.9, 2: 0.7, 3: 0.5}
    p_v_c = 0.85
    p_v_w = 0.3
    p_distractor_if_wrong = 0.6

    # Initialize beliefs: P(Correct=i, Distractor=j) for i != j
    # 90 possible pairs per question.
    beliefs = {}
    for q in questions:
        beliefs[q["id"]] = {}
        for i in range(10):
            for j in range(10):
                if i != j:
                    beliefs[q["id"]][(i, j)] = 1.0 / 90.0

    def get_marginal_correct(qid):
        marginal = [0.0] * 10
        for (i, j), prob in beliefs[qid].items():
            marginal[i] += prob
        return marginal

    def update_belief_ask(qid, obs_ans, difficulty, mode):
        p_c = p_fast_correct[difficulty] if mode == "fast" else p_careful_correct[difficulty]
        new_beliefs = {}
        current = beliefs[qid]
        
        # P(obs_ans | C=i, D=j)
        # If wrong (1-p_c), 60% chance it's D, 40% chance it's random among 9 wrong answers.
        p_wrong = 1.0 - p_c
        p_ans_is_dist = p_wrong * (p_distractor_if_wrong + (1 - p_distractor_if_wrong) / 9.0)
        p_ans_is_other = p_wrong * ((1 - p_distractor_if_wrong) / 9.0)

        for (i, j), prob in current.items():
            if obs_ans == i:
                likelihood = p_c
            elif obs_ans == j:
                likelihood = p_ans_is_dist
            else:
                likelihood = p_ans_is_other
            new_beliefs[(i, j)] = prob * likelihood
        
        total = sum(new_beliefs.values())
        if total > 0:
            for pair in new_beliefs:
                new_beliefs[pair] /= total
            beliefs[qid] = new_beliefs

    def update_belief_verify(qid, verify_ans, result):
        new_beliefs = {}
        current = beliefs[qid]
        for (i, j), prob in current.items():
            if i == verify_ans:
                likelihood = p_v_c if result else (1 - p_v_c)
            else:
                likelihood = p_v_w if result else (1 - p_v_w)
            new_beliefs[(i, j)] = prob * likelihood
            
        total = sum(new_beliefs.values())
        if total > 0:
            for pair in new_beliefs:
                new_beliefs[pair] /= total
            beliefs[qid] = new_beliefs

    # Initial pass: Get one data point for every question
    for q in questions:
        if oracle.remaining() < 1:
            break
        try:
            # Use careful for difficulty 3 initially if budget allows
            mode = "careful" if q["difficulty"] == 3 and oracle.remaining() > num_questions * 2 else "fast"
            ans = oracle.ask(q["id"], mode)
            update_belief_ask(q["id"], ans, q["difficulty"], mode)
        except:
            break

    # Refinement loop
    while oracle.remaining() >= 1:
        best_q = None
        min_conf = 1.1
        
        for q in questions:
            marginal = get_marginal_correct(q["id"])
            conf = max(marginal)
            if conf < min_conf:
                min_conf = conf
                best_q = q
        
        if not best_q or min_conf > 0.98:
            break
            
        qid = best_q["id"]
        marginal = get_marginal_correct(qid)
        best_ans = marginal.index(max(marginal))
        
        try:
            # Strategy: Verify if we have a strong lead, otherwise Ask
            if min_conf > 0.4:
                res = oracle.verify(qid, best_ans)
                update_belief_verify(qid, best_ans, res)
            else:
                # If difficulty is high and we are very uncertain, careful might be worth it
                mode = "careful" if (best_q["difficulty"] == 3 and min_conf < 0.2 and oracle.remaining() > 5) else "fast"
                if mode == "careful" and oracle.remaining() < 3:
                    mode = "fast"
                ans = oracle.ask(qid, mode)
                update_belief_ask(qid, ans, best_q["difficulty"], mode)
        except:
            break

    results = {}
    for q in questions:
        marginal = get_marginal_correct(q["id"])
        results[q["id"]] = marginal.index(max(marginal))
        
    return results
