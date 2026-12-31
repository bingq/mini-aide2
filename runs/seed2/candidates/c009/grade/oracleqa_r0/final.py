import heapq

def answer_all(questions, oracle):
    # Constants for the oracle model
    P_CORRECT_FAST = {1: 0.75, 2: 0.5, 3: 0.3}
    P_CORRECT_CAREFUL = {1: 0.9, 2: 0.7, 3: 0.5}
    P_VERIFY_GIVEN_CORRECT = 0.85
    P_VERIFY_GIVEN_WRONG = 0.3

    # State: (correct_answer, distractor) where correct_answer != distractor
    # There are 10 * 9 = 90 possible states.
    states = [(s, d) for s in range(10) for d in range(10) if s != d]
    
    # Initialize beliefs for each question
    beliefs = {}
    for q in questions:
        # Uniform prior over 90 states
        beliefs[q["id"]] = {state: 1.0 / 90.0 for state in states}

    def update_ask(qid, difficulty, mode, obs_val):
        p_corr = P_CORRECT_FAST[difficulty] if mode == "fast" else P_CORRECT_CAREFUL[difficulty]
        current_belief = beliefs[qid]
        new_belief = {}
        total = 0
        for (s, d) in states:
            # Likelihood P(Obs=obs_val | S=s, D=d)
            if obs_val == s:
                likelihood = p_corr
            elif obs_val == d:
                likelihood = (1 - p_corr) * (0.6 + 0.4/9.0)
            else:
                likelihood = (1 - p_corr) * (0.4/9.0)
            
            val = current_belief[(s, d)] * likelihood
            new_belief[(s, d)] = val
            total += val
        
        if total > 0:
            beliefs[qid] = {st: v / total for st, v in new_belief.items()}

    def update_verify(qid, answer, obs_bool):
        current_belief = beliefs[qid]
        new_belief = {}
        total = 0
        for (s, d) in states:
            # Likelihood P(Verify=obs_bool | S=s, D=d)
            is_correct = (s == answer)
            if obs_bool:
                likelihood = P_VERIFY_GIVEN_CORRECT if is_correct else P_VERIFY_GIVEN_WRONG
            else:
                likelihood = (1 - P_VERIFY_GIVEN_CORRECT) if is_correct else (1 - P_VERIFY_GIVEN_WRONG)
            
            val = current_belief[(s, d)] * likelihood
            new_belief[(s, d)] = val
            total += val
            
        if total > 0:
            beliefs[qid] = {st: v / total for st, v in new_belief.items()}

    def get_best_and_conf(qid):
        prob_s = [0.0] * 10
        for (s, d), p in beliefs[qid].items():
            prob_s[s] += p
        best_s = 0
        max_p = -1.0
        for s in range(10):
            if prob_s[s] > max_p:
                max_p = prob_s[s]
                best_s = s
        return best_s, max_p

    # Initial pass: Ask every question once (fast)
    for q in questions:
        try:
            if oracle.remaining() >= 1:
                ans = oracle.ask(q["id"], "fast")
                update_ask(q["id"], q["difficulty"], "fast", ans)
        except:
            break

    # Priority queue to improve low-confidence answers
    pq = []
    for q in questions:
        best_s, conf = get_best_and_conf(q["id"])
        heapq.heappush(pq, (conf, q["id"], q["difficulty"]))

    while pq and oracle.remaining() >= 1:
        conf, qid, diff = heapq.heappop(pq)
        if conf > 0.98: # Sufficiently confident
            continue
            
        try:
            best_s, _ = get_best_and_conf(qid)
            # Strategy: Verify if confidence is decent, else ask
            if conf > 0.4 and oracle.remaining() >= 1:
                res = oracle.verify(qid, best_s)
                update_verify(qid, best_s, res)
            elif oracle.remaining() >= 1:
                ans = oracle.ask(qid, "fast")
                update_ask(qid, diff, "fast", ans)
            else:
                break
                
            new_best_s, new_conf = get_best_and_conf(qid)
            heapq.heappush(pq, (new_conf, qid, diff))
        except:
            break

    # Final answers
    results = {}
    for q in questions:
        best_s, _ = get_best_and_conf(q["id"])
        results[q["id"]] = best_s
    return results
