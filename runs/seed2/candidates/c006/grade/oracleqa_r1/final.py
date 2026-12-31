import numpy as np

def answer_all(questions, oracle):
    """
    Bayesian agent modeling the joint probability of the correct answer (C)
    and the fixed distractor (D), using an information-gain-style priority.
    """
    # P(C=i, D=j) for i, j in 0..9, i != j.
    # There are 10 * 9 = 90 possible (C, D) pairs.
    states = []
    for c in range(10):
        for d in range(10):
            if c != d:
                states.append((c, d))
    
    n_states = len(states)
    # Initialize uniform prior for each question
    probs = {q["id"]: np.full(n_states, 1.0 / n_states) for q in questions}
    # Track units spent per question
    spent = {q["id"]: 0 for q in questions}
    
    # Difficulty mapping for P(correct)
    acc_map = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }

    def get_marginal_c(qid):
        p_joint = probs[qid]
        marginal = np.zeros(10)
        for idx, (c, d) in enumerate(states):
            marginal[c] += p_joint[idx]
        return marginal

    def update_ask(qid, difficulty, mode, obs):
        p_c = acc_map[mode][difficulty]
        p_wrong = 1.0 - p_c
        
        # Likelihood P(obs | C, D)
        # If the oracle is wrong, it returns D with prob 0.6 + 0.4*(1/9)
        # and any other non-C answer with prob 0.4*(1/9).
        # It NEVER returns C if it is wrong.
        likelihood = np.zeros(n_states)
        p_d_given_w = 0.6 + (0.4 / 9.0)
        p_other_given_w = 0.4 / 9.0
        
        for idx, (c, d) in enumerate(states):
            if c == obs:
                likelihood[idx] = p_c
            elif d == obs:
                likelihood[idx] = p_wrong * p_d_given_w
            else:
                likelihood[idx] = p_wrong * p_other_given_w
        
        new_probs = probs[qid] * likelihood
        s = np.sum(new_probs)
        if s > 1e-12:
            probs[qid] = new_probs / s

    def update_verify(qid, ans, result):
        # P(True | correct) = 0.85, P(True | wrong) = 0.3
        p_t_given_c = 0.85
        p_t_given_w = 0.3
        
        likelihood = np.zeros(n_states)
        if result: # Oracle said True
            for idx, (c, d) in enumerate(states):
                likelihood[idx] = p_t_given_c if c == ans else p_t_given_w
        else: # Oracle said False
            for idx, (c, d) in enumerate(states):
                likelihood[idx] = (1.0 - p_t_given_c) if c == ans else (1.0 - p_t_given_w)
        
        new_probs = probs[qid] * likelihood
        s = np.sum(new_probs)
        if s > 1e-12:
            probs[qid] = new_probs / s

    # 1. Initial Pass: Get a baseline for every question using 1 'fast' ask.
    for q in questions:
        if oracle.remaining() < 1:
            break
        try:
            ans = oracle.ask(q["id"], "fast")
            update_ask(q["id"], q["difficulty"], "fast", ans)
            spent[q["id"]] += 1
        except:
            break

    # 2. Dynamic Refinement
    # We use a shared budget (avg 5/q). Max per question is capped to prevent starvation.
    max_per_q = 10
    
    while oracle.remaining() >= 1:
        best_q = None
        max_priority = -1
        
        for q in questions:
            qid = q["id"]
            if spent[qid] >= max_per_q:
                continue
                
            m = get_marginal_c(qid)
            conf = np.max(m)
            
            # Stop if we are very confident
            if conf > 0.99:
                continue
            
            # Priority: Focus on questions where we are uncertain.
            # Weighting by difficulty: Difficulty 3 questions need more units to reach same confidence.
            # We use (1-conf) as a proxy for potential gain.
            priority = (1.0 - conf) * (1 + 0.2 * q["difficulty"])
            
            if priority > max_priority:
                max_priority = priority
                best_q = q
        
        if not best_q:
            break
            
        qid = best_q["id"]
        diff = best_q["difficulty"]
        rem = oracle.remaining()
        m = get_marginal_c(qid)
        best_ans = int(np.argmax(m))
        conf = m[best_ans]
        
        try:
            # Strategy:
            # If confidence is low, 'ask' provides more information about the distractor.
            # If confidence is moderate, 'verify' is a very efficient way to confirm.
            # 'careful' is used only for high-difficulty questions when budget is abundant.
            if conf < 0.35 and rem >= 1:
                ans = oracle.ask(qid, "fast")
                update_ask(qid, diff, "fast", ans)
                spent[qid] += 1
            elif diff == 3 and conf < 0.5 and rem >= 5:
                # For hard questions, a careful ask can be worth the cost if we are stuck.
                ans = oracle.ask(qid, "careful")
                update_ask(qid, diff, "careful", ans)
                spent[qid] += 3
            elif rem >= 1:
                res = oracle.verify(qid, best_ans)
                update_verify(qid, best_ans, res)
                spent[qid] += 1
            else:
                break
        except:
            break

    # Final results based on MAP
    results = {}
    for q in questions:
        m = get_marginal_c(q["id"])
        results[q["id"]] = int(np.argmax(m))
        
    return results
