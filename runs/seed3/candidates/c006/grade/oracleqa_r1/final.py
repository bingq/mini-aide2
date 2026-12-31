import numpy as np

def answer_all(questions, oracle):
    # Oracle parameters
    p_ask = {
        1: {"fast": 0.75, "careful": 0.9},
        2: {"fast": 0.5, "careful": 0.7},
        3: {"fast": 0.3, "careful": 0.5}
    }
    p_v_corr = 0.85
    p_v_wrong = 0.3
    
    # 90 states: (Correct Answer i, Distractor Answer j) where i != j
    states = [(i, j) for i in range(10) for j in range(10) if i != j]
    num_states = len(states)
    
    # Initialize uniform distribution for each question
    q_probs = {q["id"]: np.full(num_states, 1.0 / num_states) for q in questions}
    q_map = {q["id"]: q for q in questions}

    def update_ask(qid, obs_ans, mode):
        diff = q_map[qid]["difficulty"]
        p_c = p_ask[diff][mode]
        p_w = 1.0 - p_c
        
        # Likelihood of observing obs_ans given (i, j)
        # i = correct, j = distractor
        # If obs_ans == i: p_c
        # If obs_ans == j: p_w * (0.6 + 0.4/9)
        # Else: p_w * (0.4/9)
        l_dist = np.zeros(num_states)
        p_distractor = p_w * (0.6 + 0.4 / 9.0)
        p_random = p_w * (0.4 / 9.0)
        
        for idx, (i, j) in enumerate(states):
            if obs_ans == i:
                l_dist[idx] = p_c
            elif obs_ans == j:
                l_dist[idx] = p_distractor
            else:
                l_dist[idx] = p_random
        
        q_probs[qid] *= l_dist
        norm = np.sum(q_probs[qid])
        if norm > 0:
            q_probs[qid] /= norm

    def update_verify(qid, ver_ans, result):
        l_dist = np.zeros(num_states)
        for idx, (i, j) in enumerate(states):
            if i == ver_ans:
                l_dist[idx] = p_v_corr if result else (1.0 - p_v_corr)
            else:
                l_dist[idx] = p_v_wrong if result else (1.0 - p_v_wrong)
        
        q_probs[qid] *= l_dist
        norm = np.sum(q_probs[qid])
        if norm > 0:
            q_probs[qid] /= norm

    def get_metrics(qid):
        marginal = np.zeros(10)
        for idx, (i, j) in enumerate(states):
            marginal[i] += q_probs[qid][idx]
        best_ans = int(np.argmax(marginal))
        return best_ans, marginal[best_ans]

    # Phase 1: Initial pass. Use "fast" for all to get a baseline.
    for q in questions:
        try:
            if oracle.remaining() >= 1:
                ans = oracle.ask(q["id"], "fast")
                update_ask(q["id"], ans, "fast")
        except:
            break

    # Phase 2: Strategic refinement
    while True:
        try:
            rem = oracle.remaining()
            if rem < 1:
                break
            
            # Find question with lowest confidence
            qid_target = None
            min_conf = 1.1
            for q in questions:
                _, conf = get_metrics(q["id"])
                if conf < min_conf:
                    min_conf = conf
                    qid_target = q["id"]
            
            if qid_target is None or min_conf > 0.995:
                break
            
            best_ans, conf = get_metrics(qid_target)
            diff = q_map[qid_target]["difficulty"]
            
            # Decision logic:
            # If confidence is very low, 'ask' is better to narrow down candidates.
            # If we have a likely candidate, 'verify' is more cost-effective.
            if conf < 0.4 and rem >= 1:
                ans = oracle.ask(qid_target, "fast")
                update_ask(qid_target, ans, "fast")
            elif rem >= 1:
                res = oracle.verify(qid_target, best_ans)
                update_verify(qid_target, best_ans, res)
            else:
                break
        except:
            break

    return {q["id"]: get_metrics(q["id"])[0] for q in questions}
