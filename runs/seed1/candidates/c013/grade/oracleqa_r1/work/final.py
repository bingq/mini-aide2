import numpy as np

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    results = {}
    num_questions = len(questions)
    total_budget = oracle.remaining()
    
    # P(correct | mode, difficulty)
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    # P(verify=True | is_correct)
    P_V_CORR = 0.85
    P_V_WRONG = 0.30

    # Initialize probabilities for each question: P(Correct=c, Distractor=d)
    # 10 choices for c, 10 for d, c != d => 90 states.
    q_states = []
    for q in questions:
        probs = np.ones((10, 10))
        np.fill_diagonal(probs, 0)
        probs /= probs.sum()
        q_states.append({
            "id": q["id"],
            "diff": q["difficulty"],
            "probs": probs,
            "spent": 0,
            "done": False
        })

    # Process questions in a loop to allow budget redistribution
    # We'll use a simple multi-pass approach
    for pass_idx in range(10): # Max 10 actions per question
        any_action = False
        for state in q_states:
            if state["done"] or oracle.remaining() <= 0:
                continue
            
            qid = state["id"]
            diff = state["diff"]
            probs = state["probs"]
            
            marginal_c = probs.sum(axis=1)
            best_c = np.argmax(marginal_c)
            conf = marginal_c[best_c]
            
            # Stopping criteria
            if conf > 0.95 or state["spent"] >= 8:
                state["done"] = True
                continue

            # Decide next action
            if state["spent"] == 0:
                # Initial information gathering
                if diff == 3 and oracle.remaining() >= 3:
                    mode = "careful"
                    cost = 3
                else:
                    mode = "fast"
                    cost = 1
            elif conf > 0.4 and oracle.remaining() >= 1:
                mode = "verify"
                cost = 1
            elif oracle.remaining() >= 1:
                mode = "fast"
                cost = 1
            else:
                state["done"] = True
                continue

            if oracle.remaining() < cost:
                state["done"] = True
                continue

            # Execute action
            try:
                if mode == "verify":
                    v_ans = int(best_c)
                    obs = oracle.verify(qid, v_ans)
                    state["spent"] += 1
                    # Update: P(V|C)
                    for c in range(10):
                        likelihood = P_V_CORR if c == v_ans else P_V_WRONG
                        if not obs: likelihood = 1.0 - likelihood
                        probs[c, :] *= likelihood
                else:
                    obs = oracle.ask(qid, mode)
                    state["spent"] += cost
                    p_c = P_CORRECT[mode][diff]
                    p_w = 1.0 - p_c
                    # Update: P(Ask|C, D)
                    # If Ask=c: p_c
                    # If Ask=d: p_w * 0.6
                    # If Ask=other: p_w * 0.4 / 8
                    for c in range(10):
                        for d in range(10):
                            if c == d: continue
                            if obs == c:
                                L = p_c
                            elif obs == d:
                                L = p_w * 0.6
                            else:
                                L = p_w * 0.05 # 0.4 / 8
                            probs[c, d] *= L
                
                # Normalize
                s = probs.sum()
                if s > 0:
                    probs /= s
                else:
                    probs.fill(1.0/90.0)
                    np.fill_diagonal(probs, 0)
                any_action = True
                
            except Exception:
                state["done"] = True
                break
        
        if not any_action:
            break

    # Final answers
    for state in q_states:
        marginal_c = state["probs"].sum(axis=1)
        results[state["id"]] = int(np.argmax(marginal_c))
        
    return results
