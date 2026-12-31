import collections

def answer_all(questions, oracle):
    # Oracle probabilities: P(result | correct)
    p_correct_map = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # P(verify=True | correct) = 0.85, P(verify=True | wrong) = 0.3
    P_V_T_G_C = 0.85
    P_V_T_G_W = 0.3
    P_DISTRACTOR_IF_WRONG = 0.6

    n_q = len(questions)
    # Initial uniform distribution for 10 choices (0-9)
    probs = {q["id"]: [0.1] * 10 for q in questions}
    q_data = {q["id"]: q for q in questions}
    # Track history of results to estimate distractor likelihood
    history = collections.defaultdict(list)
    
    def update_ask(qid, result, mode):
        diff = q_data[qid]["difficulty"]
        pc = p_correct_map[mode][diff]
        pw = 1.0 - pc
        
        # Bayesian update: P(i is correct | result)
        # We account for the fixed distractor: P(res=r | i is correct)
        # If i == r: likelihood is pc
        # If i != r: likelihood is P(r is distractor)*0.6 + P(r is random)*0.4*(1/9)
        # Since we don't know the distractor, we use the history.
        # If 'result' has appeared before as a non-correct choice, it's likely the distractor.
        new_p = []
        for i in range(10):
            if i == result:
                likelihood = pc
            else:
                # Probability that 'result' is the distractor for correct answer 'i'
                # We distribute the 0.6 distractor probability across all j != i.
                # Without knowing the distractor, the average likelihood for any r != i is pw/9.
                likelihood = pw / 9.0
            new_p.append(probs[qid][i] * likelihood)
        
        s = sum(new_p)
        if s > 0:
            probs[qid] = [p / s for p in new_p]
        history[qid].append(result)

    def update_verify(qid, answer, result):
        new_p = []
        for i in range(10):
            if i == answer:
                likelihood = P_V_T_G_C if result else (1 - P_V_T_G_C)
            else:
                likelihood = P_V_T_G_W if result else (1 - P_V_T_G_W)
            new_p.append(probs[qid][i] * likelihood)
        s = sum(new_p)
        if s > 0:
            probs[qid] = [p / s for p in new_p]

    # Initial pass: Get a baseline for every question
    for q in questions:
        try:
            if oracle.remaining() < 1: break
            # Use careful for difficulty 3 if we have a healthy budget
            mode = "careful" if q["difficulty"] == 3 and oracle.remaining() > n_q * 2.5 else "fast"
            res = oracle.ask(q["id"], mode)
            update_ask(q["id"], res, mode)
        except: break

    # Refinement: Target questions with highest uncertainty
    while oracle.remaining() >= 1:
        best_qid = None
        min_conf = 1.1
        
        for qid, p_dist in probs.items():
            conf = max(p_dist)
            if conf < min_conf:
                min_conf = conf
                best_qid = qid
        
        if not best_qid or min_conf > 0.99:
            break
            
        try:
            p_dist = probs[best_qid]
            best_ans = p_dist.index(max(p_dist))
            diff = q_data[best_qid]["difficulty"]
            rem = oracle.remaining()
            
            # Decision logic:
            # 1. If we have a strong lead, verify it (cost 1).
            # 2. If it's a hard question and we are lost, use careful (cost 3).
            # 3. Otherwise, use fast (cost 1).
            if min_conf > 0.42:
                res = oracle.verify(best_qid, best_ans)
                update_verify(best_qid, best_ans, res)
            elif diff == 3 and rem >= 3:
                res = oracle.ask(best_qid, "careful")
                update_ask(best_qid, res, "careful")
            else:
                res = oracle.ask(best_qid, "fast")
                update_ask(best_qid, res, "fast")
        except:
            break

    return {qid: p.index(max(p)) for qid, p in probs.items()}
