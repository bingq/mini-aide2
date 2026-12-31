import collections

def answer_all(questions, oracle):
    # Constants from the problem description
    P_ASK = {
        1: {"fast": 0.75, "careful": 0.90},
        2: {"fast": 0.50, "careful": 0.70},
        3: {"fast": 0.30, "careful": 0.50}
    }
    P_V_T_GIVEN_C = 0.85
    P_V_T_GIVEN_W = 0.30
    DISTRACTOR_PROB = 0.6

    # State: For each question, a 10x10 matrix where [c][d] is P(Correct=c, Distractor=d)
    # Since c != d, we have 90 valid hypotheses.
    states = {}
    for q in questions:
        qid = q["id"]
        prior = {}
        for c in range(10):
            for d in range(10):
                if c == d: continue
                prior[(c, d)] = 1.0 / 90.0
        states[qid] = {"probs": prior, "diff": q["difficulty"]}

    def update_ask(qid, obs_ans, mode):
        diff = states[qid]["diff"]
        p_correct = P_ASK[diff][mode]
        p_wrong = 1.0 - p_correct
        
        new_probs = {}
        for (c, d), p in states[qid]["probs"].items():
            # Likelihood P(obs_ans | c, d)
            if obs_ans == c:
                likelihood = p_correct
            elif obs_ans == d:
                # Distractor case: 60% fixed + 40% random (1/9 chance)
                likelihood = p_wrong * (DISTRACTOR_PROB + (1.0 - DISTRACTOR_PROB) / 9.0)
            else:
                # Random wrong case: 40% random (1/9 chance)
                likelihood = p_wrong * ((1.0 - DISTRACTOR_PROB) / 9.0)
            new_probs[(c, d)] = p * likelihood
        
        total = sum(new_probs.values())
        if total > 0:
            states[qid]["probs"] = {k: v / total for k, v in new_probs.items()}

    def update_verify(qid, ver_ans, result):
        p_hit = P_V_T_GIVEN_C if result else (1.0 - P_V_T_GIVEN_C)
        p_miss = P_V_T_GIVEN_W if result else (1.0 - P_V_T_GIVEN_W)
        
        new_probs = {}
        for (c, d), p in states[qid]["probs"].items():
            likelihood = p_hit if ver_ans == c else p_miss
            new_probs[(c, d)] = p * likelihood
            
        total = sum(new_probs.values())
        if total > 0:
            states[qid]["probs"] = {k: v / total for k, v in new_probs.items()}

    def get_confidence(qid):
        c_probs = collections.defaultdict(float)
        for (c, d), p in states[qid]["probs"].items():
            c_probs[c] += p
        best_c = max(c_probs, key=c_probs.get)
        return c_probs[best_c], best_c

    # Phase 1: Initial pass (Ask + Verify)
    for q in questions:
        qid = q["id"]
        if oracle.remaining() < 2: break
        try:
            ans = oracle.ask(qid, "fast")
            update_ask(qid, ans, "fast")
            conf, best_ans = get_confidence(qid)
            res = oracle.verify(qid, best_ans)
            update_verify(qid, best_ans, res)
        except: break

    # Phase 2: Strategic refinement
    while oracle.remaining() >= 1:
        # Pick question with lowest confidence
        qid = min(states.keys(), key=lambda k: get_confidence(k)[0])
        conf, best_ans = get_confidence(qid)
        
        if conf > 0.97: 
            break
            
        try:
            # If extremely uncertain, get another fast ask. Otherwise, verify.
            if conf < 0.4 and oracle.remaining() >= 1:
                ans = oracle.ask(qid, "fast")
                update_ask(qid, ans, "fast")
            elif oracle.remaining() >= 1:
                res = oracle.verify(qid, best_ans)
                update_verify(qid, best_ans, res)
            else:
                break
        except:
            break

    # Final results
    results = {}
    for qid in states:
        _, best_ans = get_confidence(qid)
        results[qid] = best_ans
    return results
