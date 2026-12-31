import numpy as np

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    num_questions = len(questions)
    budget_per_q = 5
    total_budget = num_questions * budget_per_q
    
    # Probabilities for ask(mode)
    # P(correct | difficulty, mode)
    p_correct = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    # State for each question: joint distribution P(A=a, D=d)
    # A: correct answer (0-9), D: fixed distractor (0-9), a != d
    states = {}
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        # Initial prior: 1/90 for each (a, d) pair where a != d
        dist = np.zeros((10, 10))
        for a in range(10):
            for d in range(10):
                if a != d:
                    dist[a, d] = 1.0 / 90.0
        states[qid] = {"dist": dist, "diff": diff, "id": qid}

    def update_ask(qid, mode, result):
        state = states[qid]
        dist = state["dist"]
        diff = state["diff"]
        pc = p_correct[mode][diff]
        pw = 1.0 - pc
        
        new_dist = np.zeros((10, 10))
        for a in range(10):
            for d in range(10):
                if a == d: continue
                # Likelihood P(result | A=a, D=d)
                if result == a:
                    likelihood = pc
                elif result == d:
                    likelihood = pw * 0.6 + pw * 0.4 * (1/9)
                else:
                    likelihood = pw * 0.4 * (1/9)
                new_dist[a, d] = dist[a, d] * likelihood
        
        sum_dist = new_dist.sum()
        if sum_dist > 0:
            state["dist"] = new_dist / sum_dist

    def update_verify(qid, guess, result):
        state = states[qid]
        dist = state["dist"]
        # P(True | correct) = 0.85, P(True | wrong) = 0.3
        new_dist = np.zeros((10, 10))
        for a in range(10):
            for d in range(10):
                if a == d: continue
                if result: # Oracle said True
                    likelihood = 0.85 if a == guess else 0.3
                else: # Oracle said False
                    likelihood = 0.15 if a == guess else 0.7
                new_dist[a, d] = dist[a, d] * likelihood
        
        sum_dist = new_dist.sum()
        if sum_dist > 0:
            state["dist"] = new_dist / sum_dist

    def get_best(qid):
        # Marginalize over D to find P(A)
        prob_a = states[qid]["dist"].sum(axis=1)
        best_a = int(np.argmax(prob_a))
        return best_a, prob_a[best_a]

    # Main loop: use budget until exhausted
    while oracle.remaining() >= 1:
        # Sort questions by current confidence (lowest first)
        q_list = []
        for qid in states:
            best_a, conf = get_best(qid)
            q_list.append((conf, qid))
        q_list.sort()
        
        # Pick the question we are least confident in
        conf, qid = q_list[0]
        
        # If we are very confident in all questions, stop or refine the weakest
        if conf > 0.98:
            break
            
        rem = oracle.remaining()
        diff = states[qid]["diff"]
        best_a, conf = get_best(qid)
        
        try:
            # Strategy:
            # 1. If confidence is low, ask.
            # 2. If confidence is medium, verify.
            # 3. Choose "careful" vs "fast" based on budget.
            if conf < 0.4:
                if rem > (len(questions) * 2) and diff >= 2:
                    mode = "careful"
                    if rem >= 3:
                        res = oracle.ask(qid, mode)
                        update_ask(qid, mode, res)
                    else:
                        res = oracle.ask(qid, "fast")
                        update_ask(qid, "fast", res)
                else:
                    res = oracle.ask(qid, "fast")
                    update_ask(qid, "fast", res)
            else:
                # Verify the best candidate
                update_verify(qid, best_a, oracle.verify(qid, best_a))
        except: # BudgetError
            break

    results = {}
    for qid in states:
        best_a, _ = get_best(qid)
        results[qid] = best_a
    return results
