import numpy as np

def answer_all(questions, oracle):
    # Oracle probabilities
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_GIVEN_C = 0.85
    P_V_GIVEN_W = 0.3

    # State space: (correct_answer, distractor_answer) -> 90 pairs
    states = []
    for c in range(10):
        for d in range(10):
            if c != d:
                states.append((c, d))
    states = np.array(states)

    q_data = {}
    for q in questions:
        q_data[q["id"]] = {
            "diff": q["difficulty"],
            "probs": np.full(90, 1.0 / 90.0),
            "id": q["id"]
        }

    def get_ask_likelihood(obs_a, diff, mode):
        p_c = P_CORRECT[mode][diff]
        # P(obs|c,d) = p_c + (1-p_c)*0.4*0.1 if obs==c
        # (1-p_c)*0.6 + (1-p_c)*0.4*0.1 if obs==d
        # (1-p_c)*0.4*0.1 if obs!=c and obs!=d
        p_c_final = p_c + (1 - p_c) * 0.04
        p_d_final = (1 - p_c) * 0.6 + (1 - p_c) * 0.04
        p_o_final = (1 - p_c) * 0.04
        return np.where(states[:, 0] == obs_a, p_c_final, 
                        np.where(states[:, 1] == obs_a, p_d_final, p_o_final))

    def get_verify_likelihood(ans, obs_v):
        return np.where(states[:, 0] == ans, 
                        (P_V_GIVEN_C if obs_v else 1 - P_V_GIVEN_C),
                        (P_V_GIVEN_W if obs_v else 1 - P_V_GIVEN_W))

    def get_best_info(probs):
        ans_probs = np.zeros(10)
        for i in range(90):
            ans_probs[states[i, 0]] += probs[i]
        best_a = np.argmax(ans_probs)
        return best_a, ans_probs[best_a]

    # Initial pass: Fast ask for everyone to establish a baseline
    for q in questions:
        if oracle.remaining() < 1: break
        try:
            ans = oracle.ask(q["id"], "fast")
            L = get_ask_likelihood(ans, q["difficulty"], "fast")
            q_data[q["id"]]["probs"] *= L
            q_data[q["id"]]["probs"] /= (np.sum(q_data[q["id"]]["probs"]) + 1e-18)
        except: break

    # Greedy refinement loop
    while oracle.remaining() > 0:
        best_action = None
        max_gain_per_cost = -1.0
        rem = oracle.remaining()
        
        for qid, data in q_data.items():
            best_a, conf = get_best_info(data["probs"])
            if conf > 0.998: continue
            
            # Evaluate "Verify"
            if rem >= 1:
                p_v_true = conf * P_V_GIVEN_C + (1 - conf) * P_V_GIVEN_W
                L_t = get_verify_likelihood(best_a, True)
                p_if_t = data["probs"] * L_t
                sum_t = np.sum(p_if_t)
                conf_t = get_best_info(p_if_t / sum_t)[1] if sum_t > 0 else conf
                
                L_f = get_verify_likelihood(best_a, False)
                p_if_f = data["probs"] * L_f
                sum_f = np.sum(p_if_f)
                conf_f = get_best_info(p_if_f / sum_f)[1] if sum_f > 0 else conf
                
                expected_conf = p_v_true * conf_t + (1 - p_v_true) * conf_f
                gain = (expected_conf - conf) / 1.0
                if gain > max_gain_per_cost:
                    max_gain_per_cost = gain
                    best_action = (qid, "verify", best_a)

            # Evaluate "Fast Ask"
            if rem >= 1:
                # Use a simplified but effective heuristic for Ask gain to save computation
                # and avoid the failure mode of Attempt n004/n006
                gain = (0.85 - conf) * P_CORRECT["fast"][data["diff"]] / 1.0
                if gain > max_gain_per_cost:
                    max_gain_per_cost = gain
                    best_action = (qid, "fast", None)

            # Evaluate "Careful Ask"
            if rem >= 3 and data["diff"] >= 2:
                gain = (0.95 - conf) * P_CORRECT["careful"][data["diff"]] / 3.0
                if gain > max_gain_per_cost:
                    max_gain_per_cost = gain
                    best_action = (qid, "careful", None)

        if not best_action or max_gain_per_cost <= 0:
            break
            
        qid, mode, extra = best_action
        try:
            if mode == "verify":
                obs = oracle.verify(qid, extra)
                L = get_verify_likelihood(extra, obs)
            else:
                obs = oracle.ask(qid, mode)
                L = get_ask_likelihood(obs, q_data[qid]["diff"], mode)
            
            q_data[qid]["probs"] *= L
            q_data[qid]["probs"] /= (np.sum(q_data[qid]["probs"]) + 1e-18)
        except:
            break

    return {qid: int(get_best_info(d["probs"])[0]) for qid, d in q_data.items()}
