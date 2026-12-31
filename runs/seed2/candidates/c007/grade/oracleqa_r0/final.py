import numpy as np

def answer_all(questions, oracle):
    # P(correct) for (fast, careful) by difficulty 1, 2, 3
    P_ASK_CORRECT = {
        1: {"fast": 0.75, "careful": 0.9},
        2: {"fast": 0.50, "careful": 0.7},
        3: {"fast": 0.30, "careful": 0.5}
    }
    P_V_T_GIVEN_C = 0.85
    P_V_T_GIVEN_W = 0.3

    num_questions = len(questions)
    q_data = {}
    
    # Initialize state for each question
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        # Joint distribution: probs[a][d] where a=answer, d=distractor
        probs = np.zeros((10, 10))
        for a in range(10):
            for d in range(10):
                if a != d:
                    probs[a, d] = 1.0 / 90.0
        q_data[qid] = {
            "probs": probs,
            "diff": diff,
            "id": qid,
            "spent": 0,
            "finished": False
        }

    def get_eig(qid):
        data = q_data[qid]
        probs = data["probs"]
        diff = data["diff"]
        ans_probs = probs.sum(axis=1)
        best_a = np.argmax(ans_probs)
        current_max_p = ans_probs[best_a]
        
        if current_max_p > 0.98: # Threshold to stop
            return None, 0

        best_action = None
        max_eig_per_cost = -1

        # Evaluate Verify
        # Cost = 1
        p_v_true = current_max_p * P_V_T_GIVEN_C + (1 - current_max_p) * P_V_T_GIVEN_W
        # If True
        p_if_true = probs.copy()
        for a in range(10):
            p_v = P_V_T_GIVEN_C if a == best_a else P_V_T_GIVEN_W
            p_if_true[a, :] *= p_v
        p_if_true /= p_if_true.sum()
        max_p_true = p_if_true.sum(axis=1).max()
        
        # If False
        p_if_false = probs.copy()
        for a in range(10):
            p_v = 1.0 - (P_V_T_GIVEN_C if a == best_a else P_V_T_GIVEN_W)
            p_if_false[a, :] *= p_v
        p_if_false /= p_if_false.sum()
        max_p_false = p_if_false.sum(axis=1).max()
        
        eig_verify = (p_v_true * max_p_true + (1 - p_v_true) * max_p_false) - current_max_p
        if eig_verify > max_eig_per_cost:
            max_eig_per_cost = eig_verify
            best_action = ("verify", best_a, 1)

        # Evaluate Ask (Fast and Careful)
        for mode, cost in [("fast", 1), ("careful", 3)]:
            p_corr = P_ASK_CORRECT[diff][mode]
            p_wrong = 1.0 - p_corr
            p_rand = p_wrong * 0.04
            p_dist = p_wrong * 0.6
            
            expected_max_p = 0
            for res in range(10):
                # Probability of getting this result
                p_res = 0
                for a in range(10):
                    for d in range(10):
                        if a == d: continue
                        if res == a: p_r = p_corr + p_rand
                        elif res == d: p_r = p_dist + p_rand
                        else: p_r = p_rand
                        p_res += probs[a, d] * p_r
                
                if p_res > 1e-9:
                    p_next = probs.copy()
                    for a in range(10):
                        for d in range(10):
                            if a == d: continue
                            if res == a: p_r = p_corr + p_rand
                            elif res == d: p_r = p_dist + p_rand
                            else: p_r = p_rand
                            p_next[a, d] *= p_r
                    p_next /= p_next.sum()
                    expected_max_p += p_res * p_next.sum(axis=1).max()
            
            eig_ask = (expected_max_p - current_max_p) / cost
            if eig_ask > max_eig_per_cost:
                max_eig_per_cost = eig_ask
                best_action = ("ask", mode, cost)
        
        return best_action, max_eig_per_cost

    # Main loop: greedily pick best action across all questions
    while oracle.remaining() > 0:
        best_q_action = None
        best_q_id = None
        max_q_eig = -1
        
        for qid in q_data:
            if q_data[qid]["finished"]: continue
            action, eig = get_eig(qid)
            if action and eig > max_q_eig:
                max_q_eig = eig
                best_q_action = action
                best_q_id = qid
        
        if not best_q_id or max_q_eig <= 0:
            break
            
        action_type, val, cost = best_q_action
        if oracle.remaining() < cost:
            q_data[best_q_id]["finished"] = True
            continue
            
        try:
            if action_type == "verify":
                res = oracle.verify(best_q_id, int(val))
                probs = q_data[best_q_id]["probs"]
                for a in range(10):
                    p_v = P_V_T_GIVEN_C if a == val else P_V_T_GIVEN_W
                    if not res: p_v = 1.0 - p_v
                    probs[a, :] *= p_v
            else:
                res = oracle.ask(best_q_id, val)
                probs = q_data[best_q_id]["probs"]
                diff = q_data[best_q_id]["diff"]
                p_corr = P_ASK_CORRECT[diff][val]
                p_wrong = 1.0 - p_corr
                p_rand = p_wrong * 0.04
                p_dist = p_wrong * 0.6
                for a in range(10):
                    for d in range(10):
                        if a == d: continue
                        if res == a: p_res = p_corr + p_rand
                        elif res == d: p_res = p_dist + p_rand
                        else: p_res = p_rand
                        probs[a, d] *= p_res
            
            # Normalize
            q_data[best_q_id]["probs"] /= q_data[best_q_id]["probs"].sum()
            q_data[best_q_id]["spent"] += cost
        except:
            break

    results = {}
    for qid, data in q_data.items():
        ans_probs = data["probs"].sum(axis=1)
        results[qid] = int(np.argmax(ans_probs))
    return results
