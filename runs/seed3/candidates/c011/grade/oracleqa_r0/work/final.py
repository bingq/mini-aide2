import collections
import heapq

def answer_all(questions, oracle):
    # Constants for the oracle model
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_VERIFY_CORRECT = 0.85
    P_VERIFY_WRONG = 0.30
    P_DISTRACTOR = 0.6
    
    # State: (answer, distractor) where answer != distractor. 10 * 9 = 90 states.
    states = [(a, d) for a in range(10) for d in range(10) if a != d]
    
    def get_initial_probs():
        return [1.0 / len(states)] * len(states)

    def get_update_ask_probs(probs, difficulty, mode, result):
        p_c = P_CORRECT[mode][difficulty]
        new_probs = []
        for i, (a, d) in enumerate(states):
            if result == a:
                p_obs = p_c
            elif result == d:
                p_obs = (1 - p_c) * P_DISTRACTOR
            else:
                p_obs = (1 - p_c) * (1 - P_DISTRACTOR) / 8.0
            new_probs.append(probs[i] * p_obs)
        s = sum(new_probs)
        return [p / s for p in new_probs] if s > 0 else probs

    def get_update_verify_probs(probs, answer, result):
        new_probs = []
        for i, (a, d) in enumerate(states):
            if answer == a:
                p_obs = P_VERIFY_CORRECT if result else (1 - P_VERIFY_CORRECT)
            else:
                p_obs = P_VERIFY_WRONG if result else (1 - P_VERIFY_WRONG)
            new_probs.append(probs[i] * p_obs)
        s = sum(new_probs)
        return [p / s for p in new_probs] if s > 0 else probs

    def get_best_answer(probs):
        ans_probs = collections.defaultdict(float)
        for i, (a, d) in enumerate(states):
            ans_probs[a] += probs[i]
        best_a = max(ans_probs, key=ans_probs.get)
        return best_a, ans_probs[best_a]

    def calculate_expected_gain(probs, difficulty, action_type, best_a=None):
        expected_conf = 0
        if action_type == "verify":
            # Probability of verify returning True
            p_true = sum(probs[i] * (P_VERIFY_CORRECT if states[i][0] == best_a else P_VERIFY_WRONG) for i in range(len(states)))
            # Update for True
            p_if_true = get_update_verify_probs(probs, best_a, True)
            _, conf_true = get_best_answer(p_if_true)
            # Update for False
            p_if_false = get_update_verify_probs(probs, best_a, False)
            _, conf_false = get_best_answer(p_if_false)
            expected_conf = p_true * conf_true + (1 - p_true) * conf_false
            return (expected_conf - get_best_answer(probs)[1]) / 1.0
        else:
            # "fast" or "careful"
            mode = action_type
            cost = 1 if mode == "fast" else 3
            p_c = P_CORRECT[mode][difficulty]
            for res in range(10):
                # Probability of seeing this result
                p_res = 0
                for i, (a, d) in enumerate(states):
                    if res == a: p_obs = p_c
                    elif res == d: p_obs = (1 - p_c) * P_DISTRACTOR
                    else: p_obs = (1 - p_c) * (1 - P_DISTRACTOR) / 8.0
                    p_res += probs[i] * p_obs
                
                if p_res > 0:
                    p_next = get_update_ask_probs(probs, difficulty, mode, res)
                    _, conf_next = get_best_answer(p_next)
                    expected_conf += p_res * conf_next
            return (expected_conf - get_best_answer(probs)[1]) / cost

    q_data = {q["id"]: {"diff": q["difficulty"], "probs": get_initial_probs()} for q in questions}
    
    # Phase 1: Initial pass
    for qid in q_data:
        if oracle.remaining() <= 0: break
        try:
            res = oracle.ask(qid, "fast")
            q_data[qid]["probs"] = get_update_ask_probs(q_data[qid]["probs"], q_data[qid]["diff"], "fast", res)
        except: break

    def get_priority(qid):
        best_a, conf = get_best_answer(q_data[qid]["probs"])
        if conf > 0.99: return 0
        # Priority is expected gain from the best available action
        diff = q_data[qid]["diff"]
        gains = [calculate_expected_gain(q_data[qid]["probs"], diff, "fast")]
        gains.append(calculate_expected_gain(q_data[qid]["probs"], diff, "verify", best_a))
        if oracle.remaining() >= 3:
            gains.append(calculate_expected_gain(q_data[qid]["probs"], diff, "careful"))
        return -max(gains)

    pq = []
    for qid in q_data:
        heapq.heappush(pq, (get_priority(qid), qid))

    # Phase 2: Greedy EIG allocation
    while oracle.remaining() > 0 and pq:
        prio, qid = heapq.heappop(pq)
        if prio >= -0.001: break
            
        try:
            diff = q_data[qid]["diff"]
            rem = oracle.remaining()
            best_a, conf = get_best_answer(q_data[qid]["probs"])
            
            g_fast = calculate_expected_gain(q_data[qid]["probs"], diff, "fast")
            g_ver = calculate_expected_gain(q_data[qid]["probs"], diff, "verify", best_a)
            g_care = calculate_expected_gain(q_data[qid]["probs"], diff, "careful") if rem >= 3 else -1
            
            best_g = max(g_fast, g_ver, g_care)
            if best_g <= 0: break
            
            if best_g == g_ver:
                res = oracle.verify(qid, best_a)
                q_data[qid]["probs"] = get_update_verify_probs(q_data[qid]["probs"], best_a, res)
            elif best_g == g_care:
                res = oracle.ask(qid, "careful")
                q_data[qid]["probs"] = get_update_ask_probs(q_data[qid]["probs"], diff, "careful", res)
            else:
                res = oracle.ask(qid, "fast")
                q_data[qid]["probs"] = get_update_ask_probs(q_data[qid]["probs"], diff, "fast", res)
            
            heapq.heappush(pq, (get_priority(qid), qid))
        except: break

    return {qid: get_best_answer(data["probs"])[0] for qid, data in q_data.items()}
