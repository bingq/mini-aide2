import math

def answer_all(questions, oracle):
    # Oracle parameters
    P_C = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_T_GIVEN_C = 0.85
    P_V_T_GIVEN_W = 0.3
    P_DISTRACTOR = 0.6

    # beliefs[qid][i][j] is P(Correct=i AND Distractor=j)
    # i is the true answer (0-9), j is the fixed distractor (0-9), i != j.
    beliefs = {}
    q_map = {q["id"]: q for q in questions}
    for q in questions:
        # 10 possible correct answers, each has 9 possible distractors = 90 states.
        state = [[1.0/90.0 if i != j else 0.0 for j in range(10)] for i in range(10)]
        beliefs[q["id"]] = state

    def normalize(qid):
        total = sum(sum(row) for row in beliefs[qid])
        if total <= 1e-25:
            beliefs[qid] = [[1.0/90.0 if i != j else 0.0 for j in range(10)] for i in range(10)]
        else:
            for i in range(10):
                for j in range(10):
                    beliefs[qid][i][j] /= total

    def update_ask(qid, observed, mode):
        diff = q_map[qid]["difficulty"]
        pc = P_C[mode][diff]
        pw = 1.0 - pc
        
        for i in range(10):
            for j in range(10):
                if i == j: continue
                # Likelihood of observing 'observed' given Correct=i, Distractor=j
                if observed == i:
                    likelihood = pc
                elif observed == j:
                    # Distractor case: P(wrong) * (P(is_distractor) + P(not_distractor) * 1/9)
                    likelihood = pw * (P_DISTRACTOR + (1.0 - P_DISTRACTOR) / 9.0)
                else:
                    # Random wrong case: P(wrong) * P(not_distractor) * 1/9
                    likelihood = pw * ((1.0 - P_DISTRACTOR) / 9.0)
                beliefs[qid][i][j] *= likelihood
        normalize(qid)

    def update_verify(qid, ans_v, result):
        p_t_c, p_t_w = P_V_T_GIVEN_C, P_V_T_GIVEN_W
        for i in range(10):
            likelihood = (p_t_c if result else (1.0 - p_t_c)) if i == ans_v else (p_t_w if result else (1.0 - p_t_w))
            for j in range(10):
                beliefs[qid][i][j] *= likelihood
        normalize(qid)

    def get_probs(qid):
        return [sum(beliefs[qid][i]) for i in range(10)]

    def get_entropy(qid):
        probs = get_probs(qid)
        return -sum(p * math.log2(p + 1e-18) for p in probs if p > 0)

    # Initial Pass: Establish a baseline for all questions
    for q in questions:
        qid = q["id"]
        try:
            rem = oracle.remaining()
            if rem < 1: break
            # Initial strategy: D1 gets fast, D2/D3 get careful.
            mode = "careful" if q["difficulty"] >= 2 else "fast"
            cost = 3 if mode == "careful" else 1
            if rem >= cost:
                res = oracle.ask(qid, mode)
                update_ask(qid, res, mode)
            elif rem >= 1:
                update_ask(qid, oracle.ask(qid, "fast"), "fast")
        except: break

    # Refinement Pass: Target high-entropy questions
    while True:
        try:
            rem = oracle.remaining()
            if rem < 1: break
            
            # Target the question with the highest entropy
            target_qid = max(beliefs.keys(), key=get_entropy)
            probs = get_probs(target_qid)
            sorted_probs = sorted(probs, reverse=True)
            conf = sorted_probs[0]
            gap = conf - sorted_probs[1]
            best_ans = probs.index(conf)
            
            if conf > 0.9999: break 

            # Decision Logic:
            # 1. If there's a clear leader (gap > 0.2), verify is the most efficient confirmation (cost 1).
            # 2. If it's a toss-up, use ask to find the correct answer.
            if gap > 0.2:
                update_verify(target_qid, best_ans, oracle.verify(target_qid, best_ans))
            elif rem >= 3 and q_map[target_qid]["difficulty"] >= 2 and conf < 0.3:
                update_ask(target_qid, oracle.ask(target_qid, "careful"), "careful")
            else:
                update_ask(target_qid, oracle.ask(target_qid, "fast"), "fast")
                
        except: break

    return {qid: get_probs(qid).index(max(get_probs(qid))) for qid in beliefs}
