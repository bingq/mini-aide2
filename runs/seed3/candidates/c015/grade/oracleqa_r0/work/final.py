import collections

def answer_all(questions, oracle):
    num_q = len(questions)
    # Joint probabilities for (correct_answer, distractor)
    # 10 * 9 = 90 possible pairs (c, d) where c != d.
    joint_probs = {}
    for q in questions:
        qid = q["id"]
        joint_probs[qid] = {(c, d): 1.0 / 90.0 for c in range(10) for d in range(10) if c != d}

    p_ask = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    p_v_corr = 0.85
    p_v_wrong = 0.3

    def get_marginals(qid):
        marginals = [0.0] * 10
        for (c, d), prob in joint_probs[qid].items():
            marginals[c] += prob
        return marginals

    def get_likelihood_ask(result, c, d, p):
        # Oracle logic: 
        # Success (p): returns c
        # Failure (1-p): 60% d, 40% random (1/10 for each 0-9)
        lik = 0.0
        if result == c:
            lik += p
        fail_prob = (1 - p)
        if result == d:
            lik += fail_prob * 0.6
        lik += fail_prob * 0.4 * 0.1
        return lik

    def update_ask(qid, mode, difficulty, result):
        p = p_ask[mode][difficulty]
        new_joint = {}
        total = 0.0
        for (c, d), prob in joint_probs[qid].items():
            lik = get_likelihood_ask(result, c, d, p)
            val = prob * lik
            new_joint[(c, d)] = val
            total += val
        if total > 0:
            for k in new_joint: joint_probs[qid][k] = new_joint[k] / total

    def update_verify(qid, answer, result_bool):
        new_joint = {}
        total = 0.0
        for (c, d), prob in joint_probs[qid].items():
            lik = (p_v_corr if result_bool else 1 - p_v_corr) if c == answer else (p_v_wrong if result_bool else 1 - p_v_wrong)
            val = prob * lik
            new_joint[(c, d)] = val
            total += val
        if total > 0:
            for k in new_joint: joint_probs[qid][k] = new_joint[k] / total

    def estimate_gain(qid, mode, difficulty):
        current_probs = joint_probs[qid]
        marg = [0.0] * 10
        for (c, d), v in current_probs.items(): marg[c] += v
        current_max = max(marg)
        
        expected_max = 0.0
        if mode == "verify":
            ans = marg.index(current_max)
            p_true = sum(v * (p_v_corr if c == ans else p_v_wrong) for (c, d), v in current_probs.items())
            p_true = max(min(p_true, 0.999), 0.001)
            
            m_if_true = [0.0] * 10
            m_if_false = [0.0] * 10
            for (c, d), v in current_probs.items():
                l_t = p_v_corr if c == ans else p_v_wrong
                m_if_true[c] += v * l_t / p_true
                m_if_false[c] += v * (1 - l_t) / (1 - p_true)
            expected_max = p_true * max(m_if_true) + (1 - p_true) * max(m_if_false)
            return (expected_max - current_max) / 1.0
        else:
            p = p_ask[mode][difficulty]
            cost = 1.0 if mode == "fast" else 3.0
            for res in range(10):
                p_res = sum(v * get_likelihood_ask(res, c, d, p) for (c, d), v in current_probs.items())
                if p_res < 1e-7: continue
                m_after = [0.0] * 10
                for (c, d), v in current_probs.items():
                    lik = get_likelihood_ask(res, c, d, p)
                    m_after[c] += v * lik / p_res
                expected_max += p_res * max(m_after)
            return (expected_max - current_max) / cost

    # Initial pass: Use careful for hard questions, fast for others
    for q in questions:
        mode = "careful" if q["difficulty"] == 3 else "fast"
        cost = 3 if mode == "careful" else 1
        if oracle.remaining() >= cost:
            res = oracle.ask(q["id"], mode)
            update_ask(q["id"], mode, q["difficulty"], res)

    # Greedy VOI loop
    while oracle.remaining() >= 1:
        best_action = None
        max_voi = -1.0
        rem_budget = oracle.remaining()
        
        for q in questions:
            qid, diff = q["id"], q["difficulty"]
            marg = get_marginals(qid)
            c_max = max(marg)
            if c_max > 0.998: continue
            
            # Scale VOI to prioritize high-confidence candidates as budget tightens
            # and give a slight edge to easier questions.
            scale = (1.0 + c_max) * (1.2 if diff == 1 else (1.1 if diff == 2 else 1.0))
            
            v_voi = estimate_gain(qid, "verify", diff) * scale
            if v_voi > max_voi:
                max_voi, best_action = v_voi, (qid, "verify", diff)
            
            f_voi = estimate_gain(qid, "fast", diff) * scale
            if f_voi > max_voi:
                max_voi, best_action = f_voi, (qid, "fast", diff)
                
            if rem_budget >= 3:
                c_voi = estimate_gain(qid, "careful", diff) * scale
                if c_voi > max_voi:
                    max_voi, best_action = c_voi, (qid, "careful", diff)
        
        if not best_action or max_voi <= 0.0001: break
        
        qid, mode, diff = best_action
        try:
            if mode == "verify":
                marg = get_marginals(qid)
                ans = marg.index(max(marg))
                update_verify(qid, ans, oracle.verify(qid, ans))
            else:
                update_ask(qid, mode, diff, oracle.ask(qid, mode))
        except: break

    return {q["id"]: get_marginals(q["id"]).index(max(get_marginals(q["id"]))) for q in questions}
