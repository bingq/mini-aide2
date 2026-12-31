import collections
import math

def answer_all(questions, oracle):
    """
    An agent that uses a dynamic multi-pass strategy to allocate a shared budget
    based on the confidence margin between the top two candidates.
    """
    results = {}
    # P(correct | mode, difficulty)
    p_ask = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # Verify: P(True | correct) = 0.85, P(True | wrong) = 0.3
    p_v_corr = 0.85
    p_v_wrong = 0.3

    # State for each question
    q_states = {}
    for q in questions:
        q_states[q["id"]] = {
            "probs": [0.1] * 10,
            "diff": q["difficulty"],
            "id": q["id"]
        }

    def update_ask(qid, ans, mode):
        state = q_states[qid]
        p = p_ask[mode][state["diff"]]
        for i in range(10):
            if i == ans:
                state["probs"][i] *= p
            else:
                state["probs"][i] *= (1 - p) / 9.0
        normalize(qid)

    def update_verify(qid, ans, val):
        state = q_states[qid]
        for i in range(10):
            if i == ans:
                state["probs"][i] *= p_v_corr if val else (1 - p_v_corr)
            else:
                state["probs"][i] *= p_v_wrong if val else (1 - p_v_wrong)
        normalize(qid)

    def normalize(qid):
        probs = q_states[qid]["probs"]
        s = sum(probs)
        if s > 1e-12:
            for i in range(10):
                probs[i] /= s
        else:
            q_states[qid]["probs"] = [0.1] * 10

    def get_margin(probs):
        sorted_p = sorted(probs, reverse=True)
        return sorted_p[0] - sorted_p[1]

    # Round 1: Initial assessment
    for qid in q_states:
        if oracle.remaining() < 1:
            break
        state = q_states[qid]
        try:
            # Difficulty 1: Start cheap
            if state["diff"] == 1:
                a = oracle.ask(qid, "fast")
                update_ask(qid, a, "fast")
            # Difficulty 2/3: Start careful
            else:
                a = oracle.ask(qid, "careful")
                update_ask(qid, a, "careful")
            
            # Immediate verification if budget allows and we have a lead
            if oracle.remaining() >= 1:
                best_a = state["probs"].index(max(state["probs"]))
                v = oracle.verify(qid, best_a)
                update_verify(qid, best_a, v)
        except Exception:
            break

    # Round 2: Dynamic refinement based on confidence margin
    while oracle.remaining() >= 1:
        # Target questions with the smallest margin between top 2 answers
        candidates = [s for s in q_states.values() if max(s["probs"]) < 0.99]
        if not candidates:
            break
        
        # Prioritize by smallest margin (highest ambiguity)
        target = min(candidates, key=lambda s: get_margin(s["probs"]))
        qid = target["id"]
        
        try:
            max_p = max(target["probs"])
            best_a = target["probs"].index(max_p)
            
            # If extremely uncertain, get a second careful opinion
            if max_p < 0.35 and oracle.remaining() >= 3:
                a = oracle.ask(qid, "careful")
                update_ask(qid, a, "careful")
            # If moderately uncertain, get a fast opinion
            elif max_p < 0.55 and oracle.remaining() >= 1:
                a = oracle.ask(qid, "fast")
                update_ask(qid, a, "fast")
            # Otherwise, verify the current leader
            else:
                v = oracle.verify(qid, best_a)
                update_verify(qid, best_a, v)
        except Exception:
            break

    # Final results
    for qid in q_states:
        results[qid] = q_states[qid]["probs"].index(max(q_states[qid]["probs"]))
    
    return results
