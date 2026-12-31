import numpy as np
import heapq

def answer_all(questions, oracle):
    # Oracle parameters
    P_ASK = {
        1: {"fast": 0.75, "careful": 0.90},
        2: {"fast": 0.50, "careful": 0.70},
        3: {"fast": 0.30, "careful": 0.50}
    }
    P_V_CORR = 0.85
    P_V_WRONG = 0.30
    
    states = {}
    for q in questions:
        qid = q["id"]
        # Joint probability P(Correct=i, Distractor=j) for i != j
        m = np.ones((10, 10)) / 90.0
        np.fill_diagonal(m, 0)
        states[qid] = {"probs": m, "q": q}

    def update_ask(qid, mode, result):
        probs = states[qid]["probs"]
        diff = states[qid]["q"]["difficulty"]
        p_c = P_ASK[diff][mode]
        p_w = 1 - p_c
        
        likelihood = np.zeros((10, 10))
        for i in range(10):
            for j in range(10):
                if i == j: continue
                # Correct answer: p_c + (p_w * 0.4 * 1/10)
                # Distractor: (p_w * 0.6) + (p_w * 0.4 * 1/10)
                # Others: (p_w * 0.4 * 1/10)
                if i == result:
                    likelihood[i, j] = p_c + (p_w * 0.04)
                elif j == result:
                    likelihood[i, j] = (p_w * 0.6) + (p_w * 0.04)
                else:
                    likelihood[i, j] = p_w * 0.04
        
        new_probs = probs * likelihood
        s = new_probs.sum()
        if s > 0:
            states[qid]["probs"] = new_probs / s

    def update_verify(qid, answer, result):
        probs = states[qid]["probs"]
        likelihood = np.zeros((10, 10))
        for i in range(10):
            for j in range(10):
                if i == j: continue
                if i == answer:
                    likelihood[i, j] = P_V_CORR if result else (1 - P_V_CORR)
                else:
                    likelihood[i, j] = P_V_WRONG if result else (1 - P_V_WRONG)
        
        new_probs = probs * likelihood
        s = new_probs.sum()
        if s > 0:
            states[qid]["probs"] = new_probs / s

    def get_conf(qid):
        return np.sum(states[qid]["probs"], axis=1).max()

    def get_best_ans(qid):
        return np.sum(states[qid]["probs"], axis=1).argmax()

    # Phase 1: Initial observations
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        # Use 'fast' for 1 and 2, 'careful' for 3 to get a strong initial signal
        mode = "fast" if diff <= 2 else "careful"
        cost = 1 if mode == "fast" else 3
        if oracle.remaining() >= cost:
            try:
                res = oracle.ask(qid, mode)
                update_ask(qid, mode, res)
            except: break

    # Phase 2: Priority-based refinement
    pq = []
    for qid in states:
        heapq.heappush(pq, (get_conf(qid), qid))

    while pq and oracle.remaining() > 0:
        conf, qid = heapq.heappop(pq)
        if conf > 0.998: continue
        
        diff = states[qid]["q"]["difficulty"]
        best_ans = get_best_ans(qid)
        rem = oracle.remaining()
        
        try:
            # Logic: verify is cost-efficient (1) if we have a likely candidate.
            # Otherwise, ask for more data.
            if conf > 0.40 and rem >= 1:
                res = oracle.verify(qid, best_ans)
                update_verify(qid, best_ans, res)
            elif diff == 1 and rem >= 1:
                res = oracle.ask(qid, "fast")
                update_ask(qid, "fast", res)
            elif diff == 2 and rem >= 1:
                # For difficulty 2, fast ask is better than careful (2x fast > 1x careful)
                res = oracle.ask(qid, "fast")
                update_ask(qid, "fast", res)
            elif diff == 3:
                if rem >= 3 and conf < 0.35:
                    res = oracle.ask(qid, "careful")
                    update_ask(qid, "careful", res)
                elif rem >= 1:
                    # If budget is tight or we have some confidence, verify or fast ask
                    if conf > 0.25:
                        res = oracle.verify(qid, best_ans)
                        update_verify(qid, best_ans, res)
                    else:
                        res = oracle.ask(qid, "fast")
                        update_ask(qid, "fast", res)
                else: break
            elif rem >= 1:
                res = oracle.verify(qid, best_ans)
                update_verify(qid, best_ans, res)
            else:
                break
        except:
            break
        
        heapq.heappush(pq, (get_conf(qid), qid))

    return {q["id"]: int(get_best_ans(q["id"])) for q in questions}
