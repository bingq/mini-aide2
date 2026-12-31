import collections

def answer_all(questions, oracle):
    """
    An agent that uses a joint Bayesian distribution over (correct_answer, distractor)
    pairs to account for the oracle's biased noise model.
    """
    # P(correct | difficulty, mode)
    p_correct_map = {
        1: {"fast": 0.75, "careful": 0.9},
        2: {"fast": 0.5, "careful": 0.7},
        3: {"fast": 0.3, "careful": 0.5}
    }

    # Initialize joint distribution for each question: P(C=i, D=j)
    # i is correct answer (0-9), j is distractor (0-9), i != j.
    # Total 90 states. Initial prior is uniform 1/90.
    q_states = {}
    for q in questions:
        states = {}
        for i in range(10):
            for j in range(10):
                if i == j: continue
                states[(i, j)] = 1.0 / 90.0
        q_states[q["id"]] = states

    def get_marginal_c(states):
        marginal = [0.0] * 10
        for (i, j), prob in states.items():
            marginal[i] += prob
        return marginal

    def update_ask(qid, ans, mode, diff):
        states = q_states[qid]
        pc = p_correct_map[diff][mode]
        pw = 1.0 - pc
        
        new_states = {}
        for (i, j), prob in states.items():
            # Likelihood L(ans | C=i, D=j)
            if i == ans:
                likelihood = pc
            elif j == ans:
                # Wrong answer is distractor with 0.6, else random 0.4/9
                likelihood = pw * (0.6 + 0.4 / 9.0)
            else:
                # Wrong answer is random
                likelihood = pw * (0.4 / 9.0)
            new_states[(i, j)] = prob * likelihood
        
        s = sum(new_states.values())
        if s > 0:
            for k in new_states: new_states[k] /= s
            q_states[qid] = new_states

    def update_verify(qid, ans, result):
        states = q_states[qid]
        # P(True | correct) = 0.85, P(True | wrong) = 0.3
        p_t_c = 0.85
        p_t_w = 0.3
        
        new_states = {}
        for (i, j), prob in states.items():
            if i == ans:
                likelihood = p_t_c if result else (1.0 - p_t_c)
            else:
                likelihood = p_t_w if result else (1.0 - p_t_w)
            new_states[(i, j)] = prob * likelihood
            
        s = sum(new_states.values())
        if s > 0:
            for k in new_states: new_states[k] /= s
            q_states[qid] = new_states

    # Phase 1: Initial information gathering
    for q in questions:
        if oracle.remaining() < 1: break
        try:
            ans = oracle.ask(q["id"], "fast")
            update_ask(q["id"], ans, "fast", q["difficulty"])
        except: break

    # Phase 2: Dynamic refinement
    # We loop while budget allows, prioritizing questions with low confidence
    while oracle.remaining() > 0:
        # Calculate current best answers and confidence
        candidates = []
        for q in questions:
            marginal = get_marginal_c(q_states[q["id"]])
            conf = max(marginal)
            candidates.append((conf, q))
        
        # Sort by confidence (lowest first)
        candidates.sort(key=lambda x: x[0])
        
        # Find a question to improve
        target_q = None
        for conf, q in candidates:
            if conf < 0.98:
                target_q = q
                break
        
        if not target_q: break
        
        qid = target_q["id"]
        diff = target_q["difficulty"]
        marginal = get_marginal_c(q_states[qid])
        best_ans = marginal.index(max(marginal))
        conf = max(marginal)
        
        try:
            # Strategy: Verify if we have a strong lead, otherwise ask
            if conf > 0.45:
                res = oracle.verify(qid, best_ans)
                update_verify(qid, best_ans, res)
            else:
                # For very difficult questions, "fast" is more cost-effective for joint dist
                mode = "fast"
                ans = oracle.ask(qid, mode)
                update_ask(qid, ans, mode, diff)
        except:
            break

    # Final results
    results = {}
    for q in questions:
        marginal = get_marginal_c(q_states[q["id"]])
        results[q["id"]] = marginal.index(max(marginal))
            
    return results
