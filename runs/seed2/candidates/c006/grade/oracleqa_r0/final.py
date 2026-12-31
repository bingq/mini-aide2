import math

def answer_all(questions, oracle):
    # Probabilities of being correct
    p_correct_fast = {1: 0.75, 2: 0.5, 3: 0.3}
    p_correct_careful = {1: 0.9, 2: 0.7, 3: 0.5}
    
    # Verification probabilities
    p_v_true_given_c = 0.85
    p_v_true_given_w = 0.3
    
    # Noise model: if wrong, 0.6 chance it's the fixed distractor, 0.4 chance it's random (1/9 each)
    p_distractor_if_wrong = 0.6
    p_random_if_wrong = 0.4 / 9.0

    # Initialize state: joint distribution P(C=i, D=j) for i != j
    # There are 10 * 9 = 90 possible (C, D) pairs.
    state = {}
    for q in questions:
        qid = q["id"]
        # Initial uniform prior: 1/90 for each valid pair
        probs = {}
        for c in range(10):
            for d in range(10):
                if c != d:
                    probs[(c, d)] = 1.0 / 90.0
        state[qid] = {"probs": probs, "diff": q["difficulty"], "id": qid}

    def update_ask(qid, obs, mode):
        diff = state[qid]["diff"]
        p_c = p_correct_fast[diff] if mode == "fast" else p_correct_careful[diff]
        
        new_probs = {}
        total = 0
        for (c, d), prior in state[qid]["probs"].items():
            # Likelihood P(obs | C=c, D=d)
            if obs == c:
                likelihood = p_c
            elif obs == d:
                likelihood = (1.0 - p_c) * (p_distractor_if_wrong + p_random_if_wrong)
            else:
                likelihood = (1.0 - p_c) * p_random_if_wrong
            
            val = prior * likelihood
            new_probs[(c, d)] = val
            total += val
        
        if total > 0:
            for k in new_probs:
                new_probs[k] /= total
            state[qid]["probs"] = new_probs

    def update_verify(qid, ans, res):
        new_probs = {}
        total = 0
        for (c, d), prior in state[qid]["probs"].items():
            # Likelihood P(res | C=c, D=d)
            if ans == c:
                likelihood = p_v_true_given_c if res else (1.0 - p_v_true_given_c)
            else:
                likelihood = p_v_true_given_w if res else (1.0 - p_v_true_given_w)
            
            val = prior * likelihood
            new_probs[(c, d)] = val
            total += val
            
        if total > 0:
            for k in new_probs:
                new_probs[k] /= total
            state[qid]["probs"] = new_probs

    def get_marginal_c(qid):
        marginal = [0.0] * 10
        for (c, d), p in state[qid]["probs"].items():
            marginal[c] += p
        return marginal

    # Phase 1: Initial information gathering
    # Start with one fast ask for everyone to get a baseline.
    for q in questions:
        qid = q["id"]
        if oracle.remaining() >= 1:
            try:
                ans = oracle.ask(qid, "fast")
                update_ask(qid, ans, "fast")
            except:
                break

    # Phase 2: Strategic refinement
    # We use a more aggressive refinement strategy for low-confidence questions.
    while oracle.remaining() >= 1:
        # Find the question that needs the most help (lowest max marginal)
        best_qid = None
        min_conf = 1.1
        
        for qid in state:
            m = get_marginal_c(qid)
            conf = max(m)
            if conf < min_conf:
                min_conf = conf
                best_qid = qid
        
        # If even the worst question is very confident, we can stop.
        if not best_qid or min_conf > 0.99:
            break
            
        try:
            m = get_marginal_c(best_qid)
            best_ans = m.index(max(m))
            
            # Decision Heuristic:
            # If the top candidate is significantly more likely than the second, verify it.
            # Otherwise, we need more broad information, so ask.
            sorted_m = sorted(m)
            if sorted_m[-1] > 1.5 * sorted_m[-2]:
                # Verify is efficient for confirming a lead or debunking a distractor.
                res = oracle.verify(best_qid, best_ans)
                update_verify(best_qid, best_ans, res)
            else:
                # Ask is better when we are unsure between multiple candidates.
                ans = oracle.ask(best_qid, "fast")
                update_ask(best_qid, ans, "fast")
        except:
            break

    # Final selection: Pick the answer with the highest marginal probability.
    results = {}
    for qid in state:
        m = get_marginal_c(qid)
        results[qid] = m.index(max(m))
    return results
