import collections

def answer_all(questions, oracle):
    # Probabilities based on difficulty
    p_ask = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    p_v_c = 0.85
    p_v_w = 0.3
    p_distractor = 0.6
    p_random = 0.4

    def get_init_probs():
        # Joint probability: P(Correct=i, Distractor=j)
        # 10 choices for i, 9 choices for j (j != i), total 90 states.
        probs = {}
        for i in range(10):
            for j in range(10):
                if i == j: continue
                probs[(i, j)] = 1.0 / 90.0
        return probs

    def update_ask(probs, obs_ans, mode, diff):
        pc = p_ask[mode][diff]
        pw = 1.0 - pc
        new_probs = {}
        for (i, j), p in probs.items():
            if obs_ans == i:
                likelihood = pc
            elif obs_ans == j:
                # Wrong answer is the distractor: 0.6 + 0.4 * (1/9)
                likelihood = pw * (p_distractor + p_random * (1.0/9.0))
            else:
                # Wrong answer is random but not the distractor: 0.4 * (1/9)
                likelihood = pw * (p_random * (1.0/9.0))
            new_probs[(i, j)] = p * likelihood
        
        s = sum(new_probs.values())
        if s == 0: return probs
        for k in new_probs: new_probs[k] /= s
        return new_probs

    def update_verify(probs, tested_ans, result):
        new_probs = {}
        for (i, j), p in probs.items():
            if i == tested_ans:
                likelihood = p_v_c if result else (1.0 - p_v_c)
            else:
                likelihood = p_v_w if result else (1.0 - p_v_w)
            new_probs[(i, j)] = p * likelihood
        
        s = sum(new_probs.values())
        if s == 0: return probs
        for k in new_probs: new_probs[k] /= s
        return new_probs

    def get_marginal(probs):
        marginal = [0.0] * 10
        for (i, j), p in probs.items():
            marginal[i] += p
        return marginal

    q_states = {q["id"]: {"probs": get_init_probs(), "diff": q["difficulty"], "calls": 0} for q in questions}
    
    # Phase 1: Initial pass
    for qid, state in q_states.items():
        try:
            rem = oracle.remaining()
            if rem < 1: break
            
            # Initial strategy: Fast for diff 1, Careful for 2 and 3
            mode = "fast" if state["diff"] == 1 else "careful"
            cost = 1 if mode == "fast" else 3
            
            if rem >= cost:
                ans = oracle.ask(qid, mode)
                state["probs"] = update_ask(state["probs"], ans, mode, state["diff"])
                state["calls"] += cost
                
                # Immediate verification if confidence is low and budget allows
                m = get_marginal(state["probs"])
                if max(m) < 0.8 and oracle.remaining() >= 1:
                    best_guess = m.index(max(m))
                    v = oracle.verify(qid, best_guess)
                    state["probs"] = update_verify(state["probs"], best_guess, v)
                    state["calls"] += 1
        except:
            break

    # Phase 2: Dynamic refinement based on confidence
    while True:
        try:
            rem = oracle.remaining()
            if rem < 1: break
            
            # Target the question with the lowest confidence that hasn't been over-queried
            best_qid = None
            best_conf = 1.1
            for qid, state in q_states.items():
                if state["calls"] >= 10: continue # Cap calls per question
                conf = max(get_marginal(state["probs"]))
                if conf < best_conf:
                    best_conf = conf
                    best_qid = qid
            
            if best_qid is None or best_conf > 0.99:
                break
                
            state = q_states[best_qid]
            m = get_marginal(state["probs"])
            best_guess = m.index(max(m))
            
            # Action selection
            if best_conf < 0.35 and rem >= 3:
                ans = oracle.ask(best_qid, "careful")
                state["probs"] = update_ask(state["probs"], ans, "careful", state["diff"])
                state["calls"] += 3
            elif best_conf < 0.55 and rem >= 1:
                ans = oracle.ask(best_qid, "fast")
                state["probs"] = update_ask(state["probs"], ans, "fast", state["diff"])
                state["calls"] += 1
            elif rem >= 1:
                v = oracle.verify(best_qid, best_guess)
                state["probs"] = update_verify(state["probs"], best_guess, v)
                state["calls"] += 1
            else:
                break
        except:
            break

    results = {}
    for qid, state in q_states.items():
        m = get_marginal(state["probs"])
        results[qid] = m.index(max(m))

    return results
