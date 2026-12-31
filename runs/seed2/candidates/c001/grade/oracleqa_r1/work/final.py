import numpy as np

def answer_all(questions, oracle):
    # Probabilities from the specification
    P_ASK = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_CORRECT = 0.85
    P_V_WRONG = 0.3
    
    # Precompute likelihoods for ask(mode) given Correct=i, Distractor=j
    def get_ask_likelihood(ans, i, j, p_corr):
        if i == j: return 0.0
        if ans == i: return p_corr
        if ans == j: return (1.0 - p_corr) * (0.6 + 0.4/9.0)
        return (1.0 - p_corr) * (0.4/9.0)

    # Initialize joint probabilities: P(C=i, D=j) where i != j
    joint_probs = {}
    for q in questions:
        p = np.ones((10, 10))
        np.fill_diagonal(p, 0)
        joint_probs[q["id"]] = p / p.sum()

    q_meta = {q["id"]: q for q in questions}

    def update_ask(qid, ans, mode):
        diff = q_meta[qid]["difficulty"]
        p_corr = P_ASK[mode][diff]
        p = joint_probs[qid]
        new_p = np.zeros((10, 10))
        for i in range(10):
            for j in range(10):
                if i == j: continue
                new_p[i, j] = p[i, j] * get_ask_likelihood(ans, i, j, p_corr)
        sum_p = new_p.sum()
        if sum_p > 0:
            joint_probs[qid] = new_p / sum_p

    def update_verify(qid, ans, result):
        p = joint_probs[qid]
        new_p = np.zeros((10, 10))
        for i in range(10):
            # Likelihood depends only on whether i is the verified answer
            likelihood = P_V_CORRECT if result else (1 - P_V_CORRECT)
            unlikelihood = P_V_WRONG if result else (1 - P_V_WRONG)
            new_p[i, :] = p[i, :] * (likelihood if i == ans else unlikelihood)
        sum_p = new_p.sum()
        if sum_p > 0:
            joint_probs[qid] = new_p / sum_p

    def get_marginal(qid):
        return joint_probs[qid].sum(axis=1)

    # Initial pass: Use "fast" for all to maximize information per budget unit
    for q in questions:
        if oracle.remaining() < 1: break
        try:
            ans = oracle.ask(q["id"], "fast")
            update_ask(q["id"], ans, "fast")
        except: break

    # Iterative refinement
    while oracle.remaining() >= 1:
        best_qid = None
        min_conf = 1.1
        
        # Target questions that are uncertain but potentially solvable
        for qid in joint_probs:
            conf = np.max(get_marginal(qid))
            if conf < 0.96 and conf < min_conf:
                min_conf = conf
                best_qid = qid
        
        if not best_qid: break
            
        try:
            marginal = get_marginal(best_qid)
            current_best_ans = int(np.argmax(marginal))
            
            # If we have a lead, verify it (cost 1). Otherwise, ask again (cost 1).
            if min_conf > 0.35:
                res = oracle.verify(best_qid, current_best_ans)
                update_verify(best_qid, current_best_ans, res)
            else:
                ans = oracle.ask(best_qid, "fast")
                update_ask(best_qid, ans, "fast")
        except: break

    return {qid: int(np.argmax(get_marginal(qid))) for qid in joint_probs}
