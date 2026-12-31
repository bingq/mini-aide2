import math

def answer_all(questions, oracle):
    """
    Bayesian agent with distractor modeling and optimized budget allocation.
    """
    num_questions = len(questions)
    # P(correct | mode, difficulty)
    p_ask_corr = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # P(verify=True | correct) = 0.85, P(verify=True | wrong) = 0.30
    p_v_corr = 0.85
    p_v_wrong = 0.30

    # Initialize priors: 1/10 for each answer 0-9
    probs = {q["id"]: [0.1] * 10 for q in questions}
    q_meta = {q["id"]: q for q in questions}
    
    def update_ask(qid, ans, mode, diff):
        p_c = p_ask_corr[mode][diff]
        new_probs = []
        for i in range(10):
            if i == ans:
                likelihood = p_c
            else:
                # If i is correct, oracle is wrong. 
                # P(oracle=ans | true=i) = P(wrong) * [P(distractor=ans) + P(random=ans)]
                # We approximate distractor influence by assuming the distractor is one of the 9 wrong answers.
                # P(wrong) = (1 - p_c). 
                # P(ans is distractor) = 0.6 * (1/9), P(ans is random) = 0.4 * (1/9)
                likelihood = (1.0 - p_c) / 9.0
            new_probs.append(probs[qid][i] * likelihood)
        s = sum(new_probs)
        if s > 0:
            probs[qid] = [x / s for x in new_probs]

    def update_verify(qid, ans, result):
        new_probs = []
        for i in range(10):
            if i == ans:
                likelihood = p_v_corr if result else (1.0 - p_v_corr)
            else:
                likelihood = p_v_wrong if result else (1.0 - p_v_wrong)
            new_probs.append(probs[qid][i] * likelihood)
        s = sum(new_probs)
        if s > 0:
            probs[qid] = [x / s for x in new_probs]

    # Pass 1: Initial evidence gathering
    # Prioritize careful mode for harder questions to get a reliable starting point.
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        mode = "careful" if diff >= 2 else "fast"
        cost = 3 if mode == "careful" else 1
        
        try:
            if oracle.remaining() >= cost:
                ans = oracle.ask(qid, mode)
                update_ask(qid, ans, mode, diff)
                
                if oracle.remaining() >= 1:
                    v = oracle.verify(qid, ans)
                    update_verify(qid, ans, v)
        except Exception:
            break

    # Pass 2: Uncertainty reduction
    # Target questions with low confidence using remaining budget.
    while oracle.remaining() >= 1:
        # Sort by current confidence (max probability)
        uncertain_qids = sorted(probs.keys(), key=lambda x: max(probs[x]))
        improved = False
        for qid in uncertain_qids:
            max_p = max(probs[qid])
            if max_p > 0.96: # High confidence threshold
                continue
            
            diff = q_meta[qid]["difficulty"]
            best_guess = probs[qid].index(max_p)
            
            try:
                # If we are very uncertain, another ask might be better than verify
                if max_p < 0.4 and oracle.remaining() >= 3:
                    ans = oracle.ask(qid, "careful")
                    update_ask(qid, ans, "careful", diff)
                    improved = True
                    break
                elif oracle.remaining() >= 1:
                    v = oracle.verify(qid, best_guess)
                    update_verify(qid, best_guess, v)
                    improved = True
                    break
            except Exception:
                break
        if not improved:
            break

    # Final selection
    return {qid: probs[qid].index(max(probs[qid])) for qid in probs}
