import numpy as np

def answer_all(questions, oracle):
    n_questions = len(questions)
    budget_per_question = 5
    total_budget = n_questions * budget_per_question
    
    # Prior: P(C=c, D=d) = 1/(10*9) for c != d, else 0
    probs = {}
    for q in questions:
        qid = q['id']
        p = np.ones((10, 10)) / 90.0
        np.fill_diagonal(p, 0)
        probs[qid] = p

    # Accuracies based on difficulty
    # fast: {1: 0.75, 2: 0.5, 3: 0.3}, careful: {1: 0.9, 2: 0.7, 3: 0.5}
    acc_map = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }

    def update_ask(p, difficulty, mode, obs):
        acc = acc_map[mode][difficulty]
        new_p = np.zeros((10, 10))
        for c in range(10):
            for d in range(10):
                if c == d: continue
                # P(obs | C=c, D=d)
                if obs == c:
                    lik = acc
                elif obs == d:
                    lik = (1 - acc) * 0.6
                else:
                    lik = (1 - acc) * 0.4 / 8.0
                new_p[c, d] = p[c, d] * lik
        s = new_p.sum()
        return new_p / s if s > 0 else p

    def update_verify(p, answer, obs_bool):
        # P(True|correct) = 0.85, P(True|wrong) = 0.3
        new_p = np.zeros((10, 10))
        for c in range(10):
            for d in range(10):
                if c == d: continue
                is_correct = (c == answer)
                if obs_bool:
                    lik = 0.85 if is_correct else 0.3
                else:
                    lik = 0.15 if is_correct else 0.7
                new_p[c, d] = p[c, d] * lik
        s = new_p.sum()
        return new_p / s if s > 0 else p

    answered = {}
    
    while len(answered) < n_questions and oracle.remaining() > 0:
        # Pick question with lowest confidence among unanswered
        best_qid = None
        min_conf = 2.0
        for q in questions:
            qid = q['id']
            if qid in answered: continue
            conf = np.max(probs[qid].sum(axis=1))
            if conf < min_conf:
                min_conf = conf
                best_qid = qid
        
        if best_qid is None: break
        
        # Stopping condition
        if min_conf > 0.96 or oracle.remaining() < 1:
            answered[best_qid] = int(np.argmax(probs[best_qid].sum(axis=1)))
            continue

        # Action selection
        q_diff = next(q['difficulty'] for q in questions if q['id'] == best_qid)
        marginal_c = probs[best_qid].sum(axis=1)
        best_c = int(np.argmax(marginal_c))
        
        try:
            # If we have a decent candidate, verify is very efficient (cost 1)
            if marginal_c[best_c] > 0.4:
                res = oracle.verify(best_qid, best_c)
                probs[best_qid] = update_verify(probs[best_qid], best_c, res)
            else:
                # Otherwise, use fast ask to narrow down (cost 1)
                res = oracle.ask(best_qid, "fast")
                probs[best_qid] = update_ask(probs[best_qid], q_diff, "fast", res)
        except Exception: # BudgetError
            break

    # Final pass for any remaining
    for q in questions:
        qid = q['id']
        if qid not in answered:
            answered[qid] = int(np.argmax(probs[qid].sum(axis=1)))
            
    return answered
