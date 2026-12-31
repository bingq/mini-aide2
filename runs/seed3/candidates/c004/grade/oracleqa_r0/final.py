import math

def answer_all(questions, oracle):
    """
    An improved agent using Bayesian inference over (correct, distractor) pairs
    and greedy selection based on Expected Information Gain (EIG) per cost,
    including 'ask careful' in the decision space and refined likelihoods.
    """
    n_questions = len(questions)
    # States: (correct_answer, distractor)
    states = [(c, d) for c in range(10) for d in range(10) if c != d]
    probs = {q["id"]: [1.0 / 90.0] * 90 for q in questions}
    q_map = {q["id"]: q for q in questions}
    
    # Oracle performance constants
    stats_ask = {
        1: {"fast": 0.75, "careful": 0.9},
        2: {"fast": 0.5, "careful": 0.7},
        3: {"fast": 0.3, "careful": 0.5}
    }
    p_v_c = 0.85  # P(verify=True | correct)
    p_v_w = 0.30  # P(verify=True | wrong)

    def get_marginal(qid):
        marginal = [0.0] * 10
        q_probs = probs[qid]
        for idx, (c, d) in enumerate(states):
            marginal[c] += q_probs[idx]
        return marginal

    def calculate_entropy(marginal):
        return -sum(p * math.log2(p) for p in marginal if p > 1e-9)

    def get_update_ask(qid, mode, result, current_probs):
        diff = q_map[qid]["difficulty"]
        p_corr = stats_ask[diff][mode]
        p_wrong = 1.0 - p_corr
        new_probs = []
        # Oracle: if wrong, 60% distractor, 40% random.randint(0, 9)
        # P(res|c,d) = p_corr*(res==c) + p_wrong*(0.6*(res==d) + 0.4*0.1)
        for idx, (c, d) in enumerate(states):
            likelihood = 0.0
            if result == c:
                likelihood += p_corr
            if result == d:
                likelihood += p_wrong * 0.6
            likelihood += p_wrong * 0.04 # 0.4 * 0.1
            new_probs.append(current_probs[idx] * likelihood)
        s = sum(new_probs)
        return [p / s for p in new_probs] if s > 0 else current_probs

    def get_update_verify(qid, answer, result, current_probs):
        new_probs = []
        for idx, (c, d) in enumerate(states):
            if c == answer:
                likelihood = p_v_c if result else (1 - p_v_c)
            else:
                likelihood = p_v_w if result else (1 - p_v_w)
            new_probs.append(current_probs[idx] * likelihood)
        s = sum(new_probs)
        return [p / s for p in new_probs] if s > 0 else current_probs

    # Phase 1: Initial pass to get a baseline for every question
    for q in questions:
        if oracle.remaining() < 1: break
        # Use careful for high difficulty if budget is very healthy
        mode = "careful" if q["difficulty"] == 3 and oracle.remaining() > n_questions * 4 else "fast"
        try:
            res = oracle.ask(q["id"], mode)
            probs[q["id"]] = get_update_ask(q["id"], mode, res, probs[q["id"]])
        except: break

    # Phase 2: Greedy EIG-based refinement
    while oracle.remaining() >= 1:
        best_action = None
        max_eig_per_cost = -1.0
        
        # Focus on the most uncertain questions to save computation time
        uncertain_qids = sorted(probs.keys(), key=lambda qid: calculate_entropy(get_marginal(qid)), reverse=True)[:20]
        
        for qid in uncertain_qids:
            current_p = probs[qid]
            marginal = get_marginal(qid)
            current_ent = calculate_entropy(marginal)
            if current_ent < 0.01: continue
            
            # Option 1: Verify the most likely candidate (Cost 1)
            best_ans = marginal.index(max(marginal))
            p_true = marginal[best_ans] * p_v_c + (1 - marginal[best_ans]) * p_v_w
            
            p_if_true = get_update_verify(qid, best_ans, True, current_p)
            m_if_true = [0.0]*10
            for idx, (c, d) in enumerate(states): m_if_true[c] += p_if_true[idx]
            
            p_if_false = get_update_verify(qid, best_ans, False, current_p)
            m_if_false = [0.0]*10
            for idx, (c, d) in enumerate(states): m_if_false[c] += p_if_false[idx]
            
            eig_verify = current_ent - (p_true * calculate_entropy(m_if_true) + (1 - p_true) * calculate_entropy(m_if_false))
            if eig_verify / 1.0 > max_eig_per_cost:
                max_eig_per_cost = eig_verify / 1.0
                best_action = ("verify", qid, best_ans)

            # Option 2 & 3: Ask Fast (Cost 1) and Careful (Cost 3)
            for mode in ["fast", "careful"]:
                cost = 1 if mode == "fast" else 3
                if oracle.remaining() < cost: continue
                
                expected_ent_ask = 0
                diff = q_map[qid]["difficulty"]
                p_corr = stats_ask[diff][mode]
                p_wrong = 1.0 - p_corr
                
                for res in range(10):
                    p_res = 0
                    for idx, (c, d) in enumerate(states):
                        lik = (p_corr if res == c else 0) + (p_wrong * 0.6 if res == d else 0) + (p_wrong * 0.04)
                        p_res += current_p[idx] * lik
                    
                    if p_res > 1e-7:
                        p_upd = get_update_ask(qid, mode, res, current_p)
                        m_upd = [0.0]*10
                        for idx, (c, d) in enumerate(states): m_upd[c] += p_upd[idx]
                        expected_ent_ask += p_res * calculate_entropy(m_upd)
                
                eig_ask = current_ent - expected_ent_ask
                if eig_ask / cost > max_eig_per_cost:
                    max_eig_per_cost = eig_ask / cost
                    best_action = ("ask", qid, mode)

        if not best_action or max_eig_per_cost <= 0.0001:
            break
            
        try:
            act_type, qid, val = best_action
            if act_type == "verify":
                res = oracle.verify(qid, val)
                probs[qid] = get_update_verify(qid, val, res, probs[qid])
            else:
                res = oracle.ask(qid, val)
                probs[qid] = get_update_ask(qid, val, res, probs[qid])
        except:
            break

    return {qid: get_marginal(qid).index(max(get_marginal(qid))) for qid in probs}
