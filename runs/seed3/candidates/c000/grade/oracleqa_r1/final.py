import collections

def answer_all(questions, oracle):
    num_questions = len(questions)
    
    # State for each question
    q_states = {}
    for q in questions:
        q_states[q["id"]] = {
            "probs": [0.1] * 10,
            "diff": q["difficulty"],
            "id": q["id"]
        }

    # Probabilities from the problem description
    P_ASK_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_VERIFY_T_GIVEN_C = 0.85
    P_VERIFY_T_GIVEN_W = 0.3

    def update_ask(state, ans, mode):
        p_c = P_ASK_CORRECT[mode][state["diff"]]
        p_w = 1.0 - p_c
        new_probs = []
        for i in range(10):
            if i == ans:
                likelihood = p_c
            else:
                # P(ans | i is correct) = P(wrong) * [P(ans is distractor)*0.6 + P(ans is random)*0.4/8]
                # Averaging over possible distractors: (1/9 * 0.6) + (8/9 * 0.05) = 0.111...
                likelihood = p_w * 0.1111111111111111
            new_probs.append(state["probs"][i] * likelihood)
        
        s = sum(new_probs)
        if s > 0:
            state["probs"] = [p / s for p in new_probs]

    def update_verify(state, ans, result):
        new_probs = []
        for i in range(10):
            if i == ans:
                likelihood = P_VERIFY_T_GIVEN_C if result else (1.0 - P_VERIFY_T_GIVEN_C)
            else:
                likelihood = P_VERIFY_T_GIVEN_W if result else (1.0 - P_VERIFY_T_GIVEN_W)
            new_probs.append(state["probs"][i] * likelihood)
        
        s = sum(new_probs)
        if s > 0:
            state["probs"] = [p / s for p in new_probs]

    # Initial pass: Get one fast answer for every question
    for qid in q_states:
        if oracle.remaining() >= 1:
            try:
                ans = oracle.ask(qid, "fast")
                update_ask(q_states[qid], ans, "fast")
            except:
                break

    # Greedy refinement
    while oracle.remaining() >= 1:
        # Pick the question where we can gain the most confidence
        # Priority: (Uncertainty) * (Difficulty Weight)
        target_qid = None
        max_priority = -1.0
        
        for qid, state in q_states.items():
            max_p = max(state["probs"])
            if max_p < 0.99:
                # Weight difficulty 3 more heavily as it needs more samples
                priority = (1.0 - max_p) * (1.0 + 0.5 * state["diff"])
                if priority > max_priority:
                    max_priority = priority
                    target_qid = qid
        
        if not target_qid:
            break
            
        state = q_states[target_qid]
        best_ans = state["probs"].index(max(state["probs"]))
        
        try:
            # If we have a candidate with some evidence, verify is extremely efficient (cost 1)
            if max(state["probs"]) > 0.35:
                res = oracle.verify(target_qid, best_ans)
                update_verify(state, best_ans, res)
            else:
                # Discovery mode: use fast ask to find candidates
                if oracle.remaining() >= 1:
                    ans = oracle.ask(target_qid, "fast")
                    update_ask(state, ans, "fast")
                else:
                    break
        except:
            break

    # Final answers
    results = {}
    for qid, state in q_states.items():
        results[qid] = state["probs"].index(max(state["probs"]))
    return results
