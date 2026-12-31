import collections

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    num_questions = len(questions)
    total_budget = num_questions * 5
    
    # Probabilities based on difficulty
    # P(correct | mode, diff)
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # P(True | is_correct)
    P_VERIFY = {True: 0.85, False: 0.3}
    
    # State for each question
    # joint[c][d] = P(Correct=c, Distractor=d)
    # c in 0..9, d in 0..9, c != d
    states = {}
    for q in questions:
        qid = q["id"]
        joint = {}
        for c in range(10):
            for d in range(10):
                if c != d:
                    joint[(c, d)] = 1.0 / 90.0
        states[qid] = {"joint": joint, "diff": q["difficulty"], "history": []}

    def update_ask(qid, mode, obs):
        diff = states[qid]["diff"]
        p_corr = P_CORRECT[mode][diff]
        new_joint = {}
        total = 0
        for (c, d), prob in states[qid]["joint"].items():
            # Likelihood P(obs | C=c, D=d)
            if obs == c:
                likelihood = p_corr
            elif obs == d:
                likelihood = (1 - p_corr) * 0.6 + (1 - p_corr) * 0.4 * (1/9)
            else:
                likelihood = (1 - p_corr) * 0.4 * (1/9)
            
            new_val = prob * likelihood
            new_joint[(c, d)] = new_val
            total += new_val
        
        for k in new_joint:
            new_joint[k] /= total
        states[qid]["joint"] = new_joint

    def update_verify(qid, ans, obs):
        new_joint = {}
        total = 0
        for (c, d), prob in states[qid]["joint"].items():
            # Likelihood P(obs | C=c, D=d)
            is_correct = (ans == c)
            likelihood = P_VERIFY[is_correct] if obs else (1 - P_VERIFY[is_correct])
            
            new_val = prob * likelihood
            new_joint[(c, d)] = new_val
            total += new_val
            
        for k in new_joint:
            new_joint[k] /= total
        states[qid]["joint"] = new_joint

    def get_best(qid):
        probs = collections.defaultdict(float)
        for (c, d), prob in states[qid]["joint"].items():
            probs[c] += prob
        best_ans = max(probs, key=probs.get)
        return best_ans, probs[best_ans]

    # Pass 1: Initial probes
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        
        # Strategy based on difficulty
        if diff == 1:
            # Cost 1+1=2
            ans = oracle.ask(qid, "fast")
            update_ask(qid, "fast", ans)
            v = oracle.verify(qid, ans)
            update_verify(qid, ans, v)
        elif diff == 2:
            # Cost 1+1+1=3
            ans1 = oracle.ask(qid, "fast")
            update_ask(qid, "fast", ans1)
            v1 = oracle.verify(qid, ans1)
            update_verify(qid, ans1, v1)
            ans2 = oracle.ask(qid, "fast")
            update_ask(qid, "fast", ans2)
        else:
            # Cost 3+1=4
            ans = oracle.ask(qid, "careful")
            update_ask(qid, "careful", ans)
            v = oracle.verify(qid, ans)
            update_verify(qid, ans, v)

    # Pass 2: Use remaining budget on uncertain questions
    while oracle.remaining() >= 1:
        # Find question with lowest confidence
        candidates = []
        for q in questions:
            qid = q["id"]
            best_ans, conf = get_best(qid)
            candidates.append((conf, qid))
        
        candidates.sort()
        # Try to improve the most uncertain one
        conf, qid = candidates[0]
        if conf > 0.98: # Good enough
            break
            
        rem = oracle.remaining()
        diff = states[qid]["diff"]
        
        try:
            if rem >= 3 and diff >= 2:
                ans = oracle.ask(qid, "careful")
                update_ask(qid, "careful", ans)
            elif rem >= 1:
                best_ans, _ = get_best(qid)
                v = oracle.verify(qid, best_ans)
                update_verify(qid, best_ans, v)
            else:
                break
        except:
            break

    results = {}
    for q in questions:
        qid = q["id"]
        ans, _ = get_best(qid)
        results[qid] = ans
        
    return results
