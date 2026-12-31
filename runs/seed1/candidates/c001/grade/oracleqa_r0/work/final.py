import numpy as np

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    num_questions = len(questions)
    total_budget = oracle.remaining()
    
    # Probabilities
    # P(correct | difficulty, mode)
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # P(verify=True | is_correct)
    P_VERIFY_TRUE = {True: 0.85, False: 0.3}
    
    # Initialize joint distributions P(A=a, D=d) where a is answer, d is distractor
    # Since a != d, there are 10 * 9 = 90 possible states.
    states = []
    for a in range(10):
        for d in range(10):
            if a != d:
                states.append((a, d))
    
    q_data = {}
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        # Uniform prior
        dist = np.ones(len(states)) / len(states)
        q_data[qid] = {
            "id": qid,
            "diff": diff,
            "dist": dist,
            "conf": 0.0,
            "best_a": -1
        }
        
    def update_conf(qid):
        dist = q_data[qid]["dist"]
        # Marginal probability of each answer a
        probs = np.zeros(10)
        for i, (a, d) in enumerate(states):
            probs[a] += dist[i]
        best_a = np.argmax(probs)
        q_data[qid]["conf"] = probs[best_a]
        q_data[qid]["best_a"] = best_a

    for qid in q_data:
        update_conf(qid)

    # Strategy: Use a priority queue or iterative refinement
    # We'll use a simple greedy approach: while budget allows, pick the least confident question.
    # We use "fast" and "verify" as they are more cost-effective than "careful".
    
    while oracle.remaining() >= 1:
        # Pick question with lowest confidence that isn't already near-certain
        target_qid = min(q_data.keys(), key=lambda x: q_data[x]["conf"])
        
        if q_data[target_qid]["conf"] > 0.98:
            # If even the least confident is very confident, we might as well stop or 
            # just pick one to polish if budget remains.
            if oracle.remaining() < 1: break
            
        # Choose action: if we have a strong candidate, verify it. Otherwise, ask.
        # Cost of fast=1, verify=1.
        if q_data[target_qid]["conf"] > 0.4:
            # Verify the best candidate
            best_a = q_data[target_qid]["best_a"]
            try:
                res = oracle.verify(target_qid, best_a)
                # Update distribution
                new_dist = np.zeros(len(states))
                for i, (a, d) in enumerate(states):
                    p_obs = P_VERIFY_TRUE[a == best_a] if res else (1 - P_VERIFY_TRUE[a == best_a])
                    new_dist[i] = q_data[target_qid]["dist"][i] * p_obs
                q_data[target_qid]["dist"] = new_dist / np.sum(new_dist)
            except: break
        else:
            # Ask fast
            try:
                res = oracle.ask(target_qid, "fast")
                diff = q_data[target_qid]["diff"]
                p_corr = P_CORRECT["fast"][diff]
                
                new_dist = np.zeros(len(states))
                for i, (a, d) in enumerate(states):
                    if a == res:
                        p_obs = p_corr
                    elif d == res:
                        p_obs = (1 - p_corr) * (0.6 + 0.4/9)
                    else:
                        p_obs = (1 - p_corr) * (0.4/9)
                    new_dist[i] = q_data[target_qid]["dist"][i] * p_obs
                q_data[target_qid]["dist"] = new_dist / np.sum(new_dist)
            except: break
            
        update_conf(target_qid)

    return {qid: int(q_data[qid]["best_a"]) for qid in q_data}
