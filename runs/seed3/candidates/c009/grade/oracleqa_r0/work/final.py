import heapq
import math

def answer_all(questions, oracle):
    # Oracle stats
    P_CORR = {
        1: {"fast": 0.75, "careful": 0.9},
        2: {"fast": 0.5, "careful": 0.7},
        3: {"fast": 0.3, "careful": 0.5}
    }
    P_V_T_CORR = 0.85
    P_V_T_WRONG = 0.3

    state = {}
    for q in questions:
        joint_probs = {}
        for c in range(10):
            for d in range(10):
                if c != d:
                    joint_probs[(c, d)] = 1.0 / 90.0
        state[q["id"]] = {
            "joint": joint_probs,
            "diff": q["difficulty"],
            "id": q["id"]
        }

    def get_marginal_c(joint):
        marginal = [0.0] * 10
        for (c, d), p in joint.items():
            marginal[c] += p
        return marginal

    def get_entropy(marginal):
        return -sum(p * math.log(p + 1e-18) for p in marginal if p > 0)

    def update_joint(joint, action, result, difficulty, target_ans=None):
        new_joint = {}
        if action == "ask":
            val, mode = result
            p_c = P_CORR[difficulty][mode]
            p_w = 1.0 - p_c
            for (c, d), p in joint.items():
                if val == c:
                    likelihood = p_c
                elif val == d:
                    likelihood = p_w * (0.6 + 0.4 / 9.0)
                else:
                    likelihood = p_w * (0.4 / 9.0)
                new_joint[(c, d)] = p * likelihood
        elif action == "verify":
            is_true = result
            for (c, d), p in joint.items():
                if c == target_ans:
                    likelihood = P_V_T_CORR if is_true else (1.0 - P_V_T_CORR)
                else:
                    likelihood = P_V_T_WRONG if is_true else (1.0 - P_V_T_WRONG)
                new_joint[(c, d)] = p * likelihood
        
        s = sum(new_joint.values())
        if s > 1e-25:
            for k in new_joint:
                new_joint[k] /= s
        else:
            for c in range(10):
                for d in range(10):
                    if c != d: new_joint[(c, d)] = 1.0 / 90.0
        return new_joint

    # Phase 1: Initial Ask
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        mode = "careful" if diff == 3 else "fast"
        cost = 3 if mode == "careful" else 1
        if oracle.remaining() >= cost:
            try:
                val = oracle.ask(qid, mode)
                state[qid]["joint"] = update_joint(state[qid]["joint"], "ask", (val, mode), diff)
            except:
                break

    # Phase 2: EIG-based refinement
    pq = []
    for qid, s in state.items():
        m = get_marginal_c(s["joint"])
        conf = max(m)
        if conf < 0.999:
            heapq.heappush(pq, (-get_entropy(m), qid))

    while pq and oracle.remaining() >= 1:
        neg_entropy, qid = heapq.heappop(pq)
        s = state[qid]
        m = get_marginal_c(s["joint"])
        best_ans = m.index(max(m))
        
        # Calculate EIG for "fast ask" (cost 1)
        eig_ask = 0
        p_c_ask = P_CORR[s["diff"]]["fast"]
        p_w_ask = 1.0 - p_c_ask
        for val in range(10):
            p_val = 0
            for (c, d), p in s["joint"].items():
                if val == c: p_val += p * p_c_ask
                elif val == d: p_val += p * p_w_ask * (0.6 + 0.4 / 9.0)
                else: p_val += p * p_w_ask * (0.4 / 9.0)
            if p_val > 1e-9:
                updated = update_joint(s["joint"], "ask", (val, "fast"), s["diff"])
                eig_ask += p_val * (get_entropy(m) - get_entropy(get_marginal_c(updated)))

        # Calculate EIG for "verify" (cost 1)
        p_true = sum(p * (P_V_T_CORR if c == best_ans else P_V_T_WRONG) for (c, d), p in s["joint"].items())
        updated_t = update_joint(s["joint"], "verify", True, s["diff"], target_ans=best_ans)
        updated_f = update_joint(s["joint"], "verify", False, s["diff"], target_ans=best_ans)
        eig_verify = p_true * (get_entropy(m) - get_entropy(get_marginal_c(updated_t))) + \
                     (1 - p_true) * (get_entropy(m) - get_entropy(get_marginal_c(updated_f)))

        try:
            if eig_ask >= eig_verify and oracle.remaining() >= 1:
                val = oracle.ask(qid, "fast")
                s["joint"] = update_joint(s["joint"], "ask", (val, "fast"), s["diff"])
            elif oracle.remaining() >= 1:
                res = oracle.verify(qid, best_ans)
                s["joint"] = update_joint(s["joint"], "verify", res, s["diff"], target_ans=best_ans)
            
            new_m = get_marginal_c(s["joint"])
            if max(new_m) < 0.999:
                heapq.heappush(pq, (-get_entropy(new_m), qid))
        except:
            break

    results = {q["id"]: get_marginal_c(state[q["id"]]["joint"]).index(max(get_marginal_c(state[q["id"]]["joint"]))) for q in questions}
    return results
