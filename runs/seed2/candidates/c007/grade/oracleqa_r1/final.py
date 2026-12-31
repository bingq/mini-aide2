import collections
import heapq

def answer_all(questions, oracle):
    n = len(questions)
    total_budget = n * 5
    
    # State: Joint distribution P(Correct=c, Distractor=d) for c, d in 0-9, c != d
    # There are 10 * 9 = 90 possible states.
    states = {}
    for q in questions:
        qid = q["id"]
        # Prior: 1/90 for each valid (c, d) pair
        dist = {}
        for c in range(10):
            for d in range(10):
                if c != d:
                    dist[(c, d)] = 1.0 / 90.0
        states[qid] = {
            "dist": dist,
            "difficulty": q["difficulty"],
            "id": qid,
            "asked_count": 0
        }

    def get_metrics(qid):
        # Marginal probability P(C=c)
        probs = [0.0] * 10
        for (c, d), p in states[qid]["dist"].items():
            probs[c] += p
        
        sorted_probs = sorted(probs, reverse=True)
        confidence = sorted_probs[0]
        margin = sorted_probs[0] - sorted_probs[1]
        best_ans = probs.index(confidence)
        return confidence, margin, best_ans, probs

    def update_ask(qid, obs, mode):
        diff = states[qid]["difficulty"]
        p_correct = {"fast": {1: 0.75, 2: 0.5, 3: 0.3}, "careful": {1: 0.9, 2: 0.7, 3: 0.5}}[mode][diff]
        
        new_dist = {}
        total = 0
        for (c, d), prior in states[qid]["dist"].items():
            # Likelihood P(obs | C=c, D=d)
            if obs == c:
                likelihood = p_correct
            elif obs == d:
                # 0.6 chance of distractor + 0.4 chance of random (1/9)
                likelihood = (1 - p_correct) * (0.6 + 0.4 / 9.0)
            else:
                # 0.4 chance of random (1/9)
                likelihood = (1 - p_correct) * (0.4 / 9.0)
            
            val = prior * likelihood
            new_dist[(c, d)] = val
            total += val
        
        if total > 0:
            for k in new_dist:
                states[qid]["dist"][k] = new_dist[k] / total

    def update_verify(qid, ans, result):
        p_t_c = 0.85 # P(True | Correct)
        p_t_w = 0.30 # P(True | Wrong)
        
        new_dist = {}
        total = 0
        for (c, d), prior in states[qid]["dist"].items():
            if c == ans:
                likelihood = p_t_c if result else (1 - p_t_c)
            else:
                likelihood = p_t_w if result else (1 - p_t_w)
            
            val = prior * likelihood
            new_dist[(c, d)] = val
            total += val
            
        if total > 0:
            for k in new_dist:
                states[qid]["dist"][k] = new_dist[k] / total

    # Initial pass: Get one observation for every question
    # For difficulty 3, a 'careful' ask is often more cost-effective than multiple fast ones.
    for q in questions:
        if oracle.remaining() >= 3:
            mode = "careful" if q["difficulty"] == 3 else "fast"
            ans = oracle.ask(q["id"], mode)
            update_ask(q["id"], ans, mode)
            states[q["id"]]["asked_count"] += (3 if mode == "careful" else 1)

    # Priority Queue to spend remaining budget
    # Priority = margin (lower margin = higher priority)
    pq = []
    for qid in states:
        conf, margin, best_ans, _ = get_metrics(qid)
        if conf < 0.99:
            heapq.heappush(pq, (margin, qid))

    while oracle.remaining() > 0 and pq:
        margin, qid = heapq.heappop(pq)
        conf, margin, best_ans, _ = get_metrics(qid)
        
        if conf > 0.99:
            continue
            
        try:
            # Decision logic: 
            # 1. If we have very low confidence, we need more 'ask' data.
            # 2. If we have a lead candidate, 'verify' is cheaper (cost 1).
            # 3. If difficulty is high, 'careful' (cost 3) is better than 'fast' (cost 1).
            
            rem = oracle.remaining()
            diff = states[qid]["difficulty"]
            
            if conf < 0.4:
                # Need more candidates
                mode = "careful" if (diff >= 2 and rem >= 3) else "fast"
                if rem >= (3 if mode == "careful" else 1):
                    ans = oracle.ask(qid, mode)
                    update_ask(qid, ans, mode)
            elif rem >= 1:
                # Verify the current best
                res = oracle.verify(qid, best_ans)
                update_verify(qid, best_ans, res)
            else:
                break
                
            new_conf, new_margin, _, _ = get_metrics(qid)
            if new_conf < 0.99:
                heapq.heappush(pq, (new_margin, qid))
        except Exception:
            break

    results = {}
    for qid in states:
        _, _, best_ans, _ = get_metrics(qid)
        results[qid] = best_ans
    return results
