import math

def answer_all(questions, oracle):
    # Oracle probabilities
    P_ASK_CORR = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_TRUE_GIVEN_CORR = 0.85
    P_V_TRUE_GIVEN_WRONG = 0.3
    P_DISTRACTOR_IF_WRONG = 0.6
    P_RANDOM_IF_WRONG = 0.05  # 0.4 / 8

    # Initialize beliefs: P(Correct=i, Distractor=j)
    # Since Correct != Distractor, there are 10 * 9 = 90 states.
    beliefs = {}
    for q in questions:
        qid = q["id"]
        state = {}
        for i in range(10):
            for j in range(10):
                if i == j: continue
                state[(i, j)] = 1.0 / 90.0
        beliefs[qid] = state

    diff_map = {q["id"]: q["difficulty"] for q in questions}
    spent = {q["id"]: 0.0 for q in questions}
    
    def update_ask(qid, mode, obs):
        p_c = P_ASK_CORR[mode][diff_map[qid]]
        p_w = 1.0 - p_c
        new_state = {}
        total = 0
        for (i, j), prob in beliefs[qid].items():
            if i == obs:
                likelihood = p_c
            elif j == obs:
                likelihood = p_w * P_DISTRACTOR_IF_WRONG
            else:
                likelihood = p_w * P_RANDOM_IF_WRONG
            val = prob * likelihood
            new_state[(i, j)] = val
            total += val
        if total > 0:
            beliefs[qid] = {k: v / total for k, v in new_state.items()}

    def update_verify(qid, ans, result):
        new_state = {}
        total = 0
        for (i, j), prob in beliefs[qid].items():
            if i == ans:
                likelihood = P_V_TRUE_GIVEN_CORR if result else (1 - P_V_TRUE_GIVEN_CORR)
            else:
                likelihood = P_V_TRUE_GIVEN_WRONG if result else (1 - P_V_TRUE_GIVEN_WRONG)
            val = prob * likelihood
            new_state[(i, j)] = val
            total += val
        if total > 0:
            beliefs[qid] = {k: v / total for k, v in new_state.items()}

    def get_marginal(qid):
        m = [0.0] * 10
        for (i, j), prob in beliefs[qid].items():
            m[i] += prob
        return m

    # Initial pass: Prioritize discovery based on difficulty
    for q in questions:
        if oracle.remaining() < 1: break
        try:
            # For difficulty 3, a careful ask is often more efficient than multiple fast ones
            mode = "careful" if (q["difficulty"] == 3 and oracle.remaining() > len(questions) * 1.5) else "fast"
            cost = 3 if mode == "careful" else 1
            if oracle.remaining() >= cost:
                ans = oracle.ask(q["id"], mode)
                spent[q["id"]] += cost
                update_ask(q["id"], mode, ans)
        except: break

    # Adaptive refinement
    while oracle.remaining() >= 1:
        best_qid = None
        best_score = -1.0
        
        for qid in diff_map:
            m = get_marginal(qid)
            sorted_m = sorted(m, reverse=True)
            gap = sorted_m[0] - sorted_m[1]
            conf = sorted_m[0]
            
            # Stop if we are very confident or have spent too much on one question
            if conf > 0.992 or spent[qid] > 14:
                continue
            
            # Score: prioritize low gap and higher difficulty
            # We add a small bonus for questions near the verification threshold (0.5)
            score = (1.0 - gap) * (1.0 + 0.5 * diff_map[qid])
            if conf > 0.4 and conf < 0.7:
                score *= 1.2
                
            if score > best_score:
                best_score = score
                best_qid = qid
        
        if not best_qid:
            break
            
        try:
            m = get_marginal(best_qid)
            leader = m.index(max(m))
            conf = max(m)
            
            # Decision: Verify if we have a clear leader, else Ask
            if conf > 0.5:
                res = oracle.verify(best_qid, leader)
                spent[best_qid] += 1
                update_verify(best_qid, leader, res)
            else:
                mode = "fast"
                if oracle.remaining() >= 1:
                    ans = oracle.ask(best_qid, mode)
                    spent[best_qid] += 1
                    update_ask(best_qid, mode, ans)
                else:
                    break
        except:
            break

    return {qid: get_marginal(qid).index(max(get_marginal(qid))) for qid in diff_map}
