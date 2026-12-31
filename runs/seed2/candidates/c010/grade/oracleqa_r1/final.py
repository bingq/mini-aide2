import math

def answer_all(questions, oracle):
    # Oracle performance constants
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_GIVEN_C = 0.85
    P_V_GIVEN_W = 0.30

    # Initialize state for each question
    state = {}
    for q in questions:
        qid = q["id"]
        # Joint probability of (Correct Answer, Fixed Distractor)
        # 10 choices for C, 9 choices for D (D != C), total 90 pairs.
        joint_probs = {}
        for c in range(10):
            for d in range(10):
                if c != d:
                    joint_probs[(c, d)] = 1.0 / 90.0
        
        state[qid] = {
            "joint": joint_probs,
            "difficulty": q["difficulty"],
            "id": qid,
            "marginal": [0.1] * 10,
            "cost_spent": 0
        }

    def update_marginal(q_state):
        marginal = [0.0] * 10
        for (c, d), p in q_state["joint"].items():
            marginal[c] += p
        q_state["marginal"] = marginal

    def update_ask(q_state, r, mode):
        p_c = P_CORRECT[mode][q_state["difficulty"]]
        p_w = 1.0 - p_c
        
        new_joint = {}
        total = 0.0
        for (c, d), p in q_state["joint"].items():
            if r == c:
                likelihood = p_c
            elif r == d:
                likelihood = p_w * (0.6 + 0.4 / 9.0)
            else:
                likelihood = p_w * (0.4 / 9.0)
            
            val = p * likelihood
            new_joint[(c, d)] = val
            total += val
        
        if total > 0:
            for pair in new_joint:
                new_joint[pair] = new_joint[pair] / total
            q_state["joint"] = new_joint
            update_marginal(q_state)

    def update_verify(q_state, a, result):
        new_joint = {}
        total = 0.0
        for (c, d), p in q_state["joint"].items():
            if c == a:
                likelihood = P_V_GIVEN_C if result else (1.0 - P_V_GIVEN_C)
            else:
                likelihood = P_V_GIVEN_W if result else (1.0 - P_V_GIVEN_W)
            
            val = p * likelihood
            new_joint[(c, d)] = val
            total += val
            
        if total > 0:
            for pair in new_joint:
                new_joint[pair] = new_joint[pair] / total
            q_state["joint"] = new_joint
            update_marginal(q_state)

    # Phase 1: Initial triage. Every question gets one fast ask to establish a baseline.
    for qid in state:
        if oracle.remaining() < 1:
            break
        try:
            res = oracle.ask(qid, "fast")
            state[qid]["cost_spent"] += 1
            update_ask(state[qid], res, "fast")
        except:
            break

    # Phase 2: Dynamic refinement
    while oracle.remaining() >= 1:
        best_q = None
        max_priority = -1.0
        
        for qid, s in state.items():
            sorted_m = sorted(s["marginal"], reverse=True)
            confidence = sorted_m[0]
            
            # Priority: Focus on questions with low confidence, 
            # but scale by difficulty since they are harder to solve.
            # We also cap the cost per question to prevent one question from eating the budget.
            if confidence < 0.98 and s["cost_spent"] < 15:
                priority = (1.0 - confidence) * (1.0 + 0.5 * s["difficulty"])
                if priority > max_priority:
                    max_priority = priority
                    best_q = s
        
        if not best_q:
            break

        qid = best_q["id"]
        best_ans = best_q["marginal"].index(max(best_q["marginal"]))
        rem = oracle.remaining()

        try:
            # Decision logic:
            # If confidence is very low, we need more broad info (ask).
            # If we have a clear leader, verify it.
            # 'Careful' is used only if we have plenty of budget and high difficulty.
            if max(best_q["marginal"]) < 0.4:
                mode = "fast"
                if rem >= 3 and best_q["difficulty"] == 3 and max(best_q["marginal"]) < 0.25:
                    mode = "careful"
                
                res = oracle.ask(qid, mode)
                best_q["cost_spent"] += (3 if mode == "careful" else 1)
                update_ask(best_q, res, mode)
            else:
                # Verify is cost-efficient (1 unit)
                res = oracle.verify(qid, best_ans)
                best_q["cost_spent"] += 1
                update_verify(best_q, best_ans, res)
        except:
            break

    # Final selection
    results = {}
    for qid, s in state.items():
        results[qid] = s["marginal"].index(max(s["marginal"]))
    return results
