import numpy as np

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    num_questions = len(questions)
    # Joint distribution: P(correct=i, distractor=j). i != j.
    # 10 possible answers, so 10x10 matrix.
    probs = {}
    for q in questions:
        qid = q['id']
        p = np.ones((10, 10))
        np.fill_diagonal(p, 0)
        p /= p.sum()
        probs[qid] = p

    difficulties = {q['id']: q['difficulty'] for q in questions}
    
    # Probabilities of being correct
    # Fast: {1: 0.75, 2: 0.5, 3: 0.3}, Careful: {1: 0.9, 2: 0.7, 3: 0.5}
    p_correct_fast = {1: 0.75, 2: 0.5, 3: 0.3}
    p_correct_careful = {1: 0.9, 2: 0.7, 3: 0.5}
    
    def update_ask(qid, answer, mode):
        diff = difficulties[qid]
        p_c = p_correct_fast[diff] if mode == "fast" else p_correct_careful[diff]
        
        new_p = np.zeros((10, 10))
        for c in range(10):
            for d in range(10):
                if c == d: continue
                # Likelihood L(answer | correct=c, distractor=d)
                if answer == c:
                    likelihood = p_c
                elif answer == d:
                    likelihood = (1 - p_c) * (0.6 + 0.4 / 9.0)
                else:
                    likelihood = (1 - p_c) * (0.4 / 9.0)
                new_p[c, d] = probs[qid][c, d] * likelihood
        
        if new_p.sum() > 0:
            probs[qid] = new_p / new_p.sum()

    def update_verify(qid, answer, result):
        # P(True | correct) = 0.85, P(True | wrong) = 0.3
        p_t_c = 0.85
        p_t_w = 0.3
        
        new_p = np.zeros((10, 10))
        for c in range(10):
            for d in range(10):
                if c == d: continue
                if result: # Oracle said True
                    likelihood = p_t_c if c == answer else p_t_w
                else: # Oracle said False
                    likelihood = (1 - p_t_c) if c == answer else (1 - p_t_w)
                new_p[c, d] = probs[qid][c, d] * likelihood
        
        if new_p.sum() > 0:
            probs[qid] = new_p / new_p.sum()

    # Main loop: use budget until exhausted
    while oracle.remaining() >= 1:
        # Find question with lowest max marginal probability
        best_qid = None
        max_marginal = -1
        
        q_stats = []
        for qid in probs:
            marginal_c = probs[qid].sum(axis=1)
            best_ans = np.argmax(marginal_c)
            conf = marginal_c[best_ans]
            q_stats.append((conf, qid, best_ans))
        
        q_stats.sort() # Lowest confidence first
        
        # Pick the most uncertain question
        conf, qid, best_ans = q_stats[0]
        
        # If we are very confident, stop asking for this one if others are worse
        if conf > 0.98 and oracle.remaining() < num_questions:
            break

        # Strategy: 
        # If diff 1: fast ask is very efficient.
        # If diff 3: careful ask or verify might be better.
        # If confidence is medium, verify the best candidate.
        diff = difficulties[qid]
        rem = oracle.remaining()
        
        try:
            if conf < 0.4:
                if diff == 3 and rem >= 3:
                    ans = oracle.ask(qid, "careful")
                    update_ask(qid, ans, "careful")
                else:
                    ans = oracle.ask(qid, "fast")
                    update_ask(qid, ans, "fast")
            elif conf < 0.85:
                res = oracle.verify(qid, int(best_ans))
                update_verify(qid, int(best_ans), res)
            else:
                # High confidence, but still the most uncertain. 
                # Verify to be sure if budget allows.
                if rem > num_questions * 0.5:
                    res = oracle.verify(qid, int(best_ans))
                    update_verify(qid, int(best_ans), res)
                else:
                    # Just move on
                    break
        except Exception: # BudgetError
            break

    results = {}
    for qid in probs:
        marginal_c = probs[qid].sum(axis=1)
        results[qid] = int(np.argmax(marginal_c))
        
    return results
