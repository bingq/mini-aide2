import math

def answer_all(questions, oracle):
    # Oracle probabilities
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_T_GIVEN_C = 0.85
    P_V_T_GIVEN_W = 0.3

    # State: (correct_answer, distractor_answer)
    # There are 10 * 9 = 90 possible states per question.
    states = []
    for c in range(10):
        for d in range(10):
            if c != d:
                states.append((c, d))
    
    beliefs = {q["id"]: [1.0 / 90.0] * 90 for q in questions}
    q_meta = {q["id"]: q for q in questions}

    def update_ask(qid, mode, obs_ans):
        diff = q_meta[qid]["difficulty"]
        p_c = P_CORRECT[mode][diff]
        p_w = 1.0 - p_c
        
        new_belief = []
        for idx, (c, d) in enumerate(states):
            # Likelihood P(obs | C=c, D=d)
            if obs_ans == c:
                likelihood = p_c
            elif obs_ans == d:
                likelihood = p_w * 0.6 + p_w * 0.4 * (1.0 / 9.0)
            else:
                likelihood = p_w * 0.4 * (1.0 / 9.0)
            new_belief.append(beliefs[qid][idx] * likelihood)
        
        total = sum(new_belief)
        if total > 0:
            beliefs[qid] = [b / total for b in new_belief]

    def update_verify(qid, ver_ans, result):
        new_belief = []
        for idx, (c, d) in enumerate(states):
            # Likelihood P(result | C=c, D=d)
            if ver_ans == c:
                likelihood = P_V_T_GIVEN_C if result else (1.0 - P_V_T_GIVEN_C)
            else:
                likelihood = P_V_T_GIVEN_W if result else (1.0 - P_V_T_GIVEN_W)
            new_belief.append(beliefs[qid][idx] * likelihood)
            
        total = sum(new_belief)
        if total > 0:
            beliefs[qid] = [b / total for b in new_belief]

    def get_marginal_c(qid):
        marginal = [0.0] * 10
        for idx, (c, d) in enumerate(states):
            marginal[c] += beliefs[qid][idx]
        return marginal

    # Initial pass: High-quality info for hard questions, fast for easy
    for q in questions:
        try:
            cost = 3 if q["difficulty"] >= 2 else 1
            mode = "careful" if q["difficulty"] >= 2 else "fast"
            if oracle.remaining() >= cost:
                ans = oracle.ask(q["id"], mode)
                update_ask(q["id"], mode, ans)
        except Exception:
            break

    # Dynamic refinement
    while oracle.remaining() > 0:
        # Pick question with lowest confidence in its best answer
        best_marginals = {qid: get_marginal_c(qid) for qid in beliefs}
        qid = min(beliefs.keys(), key=lambda k: max(best_marginals[k]))
        
        max_p = max(best_marginals[qid])
        if max_p > 0.98:
            break
            
        try:
            rem = oracle.remaining()
            best_ans = best_marginals[qid].index(max_p)
            
            # If we have a decent guess, verify is efficient (cost 1)
            if max_p > 0.4 and rem >= 1:
                res = oracle.verify(qid, best_ans)
                update_verify(qid, best_ans, res)
            elif rem >= 3 and q_meta[qid]["difficulty"] == 3:
                ans = oracle.ask(qid, "careful")
                update_ask(qid, "careful", ans)
            elif rem >= 1:
                ans = oracle.ask(qid, "fast")
                update_ask(qid, "fast", ans)
            else:
                break
        except Exception:
            break

    final_answers = {}
    for qid in beliefs:
        m = get_marginal_c(qid)
        final_answers[qid] = m.index(max(m))
    return final_answers
