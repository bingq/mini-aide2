import collections

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    # Prior: P(A=a, D=d) = 1/90 for a != d, else 0
    probs = {}
    for q in questions:
        qid = q['id']
        # p[a][d] is P(Answer=a, Distractor=d)
        p = [[1.0 / 90.0 if a != d else 0.0 for d in range(10)] for a in range(10)]
        probs[qid] = p

    def update_ask(qid, mode, result, difficulty):
        p_correct = {
            "fast": {1: 0.75, 2: 0.5, 3: 0.3},
            "careful": {1: 0.9, 2: 0.7, 3: 0.5}
        }[mode][difficulty]
        
        p = probs[qid]
        new_p = [[0.0 for _ in range(10)] for _ in range(10)]
        total = 0.0
        for a in range(10):
            for d in range(10):
                if a == d or p[a][d] == 0: continue
                # Likelihood P(result | A=a, D=d)
                if result == a:
                    lik = p_correct
                elif result == d:
                    lik = (1 - p_correct) * 0.6 + (1 - p_correct) * 0.4 / 9.0
                else:
                    lik = (1 - p_correct) * 0.4 / 9.0
                
                val = p[a][d] * lik
                new_p[a][d] = val
                total += val
        
        if total > 0:
            for a in range(10):
                for d in range(10):
                    p[a][d] = new_p[a][d] / total

    def update_verify(qid, answer, result):
        p_true_given_correct = 0.85
        p_true_given_wrong = 0.3
        
        p = probs[qid]
        new_p = [[0.0 for _ in range(10)] for _ in range(10)]
        total = 0.0
        for a in range(10):
            prob_true = p_true_given_correct if a == answer else p_true_given_wrong
            lik = prob_true if result else (1.0 - prob_true)
            for d in range(10):
                if a == d or p[a][d] == 0: continue
                val = p[a][d] * lik
                new_p[a][d] = val
                total += val
        
        if total > 0:
            for a in range(10):
                for d in range(10):
                    p[a][d] = new_p[a][d] / total

    def get_best(qid):
        p = probs[qid]
        marginal_a = [sum(p[a][d] for d in range(10)) for a in range(10)]
        best_a = max(range(10), key=lambda i: marginal_a[i])
        return best_a, marginal_a[best_a]

    # Initial pass: Get a baseline for everyone
    for q in questions:
        if oracle.remaining() < 3: break
        # Use careful for harder questions, fast for easier ones to save budget
        mode = "careful" if q['difficulty'] >= 2 else "fast"
        try:
            res = oracle.ask(q['id'], mode)
            update_ask(q['id'], mode, res, q['difficulty'])
        except: break

    # Refinement pass: Target the most uncertain questions
    while oracle.remaining() >= 1:
        # Sort by confidence (ascending)
        candidates = []
        for q in questions:
            best_a, conf = get_best(q['id'])
            if conf < 0.99:
                candidates.append((conf, q))
        
        if not candidates:
            break
            
        candidates.sort(key=lambda x: x[0])
        conf, target_q = candidates[0]
        qid = target_q['id']
        best_a, _ = get_best(qid)
        
        try:
            # If we have a decent candidate, verify it. Otherwise, ask.
            if conf > 0.45:
                res = oracle.verify(qid, best_a)
                update_verify(qid, best_a, res)
            else:
                mode = "careful" if (oracle.remaining() >= 3 and target_q['difficulty'] == 3) else "fast"
                res = oracle.ask(qid, mode)
                update_ask(qid, mode, res, target_q['difficulty'])
        except:
            break

    ans_map = {}
    for q in questions:
        ans_map[q['id']] = get_best(q['id'])[0]
    return ans_map
