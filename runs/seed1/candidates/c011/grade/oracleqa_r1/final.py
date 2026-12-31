import numpy as np

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    results = {}
    n_questions = len(questions)
    total_budget = n_questions * 5
    
    # Probabilities based on difficulty
    # P(correct | mode, diff)
    p_correct = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    # P(verify=True | correct) = 0.85
    # P(verify=True | wrong) = 0.30
    pv_true_corr = 0.85
    pv_true_wrong = 0.30

    # Initialize state for each question
    # Joint distribution P(C=i, D=j) where i is correct, j is distractor (i != j)
    # 10x10 matrix, diagonal is 0.
    states = []
    for q in questions:
        dist = np.ones((10, 10))
        np.fill_diagonal(dist, 0)
        dist /= dist.sum()
        states.append({
            "id": q["id"],
            "diff": q["difficulty"],
            "dist": dist,
            "done": False
        })

    def get_marginal(dist):
        return dist.sum(axis=1)

    def update_ask(dist, diff, mode, obs):
        pc = p_correct[mode][diff]
        new_dist = np.zeros((10, 10))
        for c in range(10):
            for d in range(10):
                if c == d: continue
                # P(obs | C=c, D=d)
                if obs == c:
                    p_obs = pc
                elif obs == d:
                    p_obs = (1 - pc) * 0.6 + (1 - pc) * 0.4 * (1/9)
                else:
                    p_obs = (1 - pc) * 0.4 * (1/9)
                new_dist[c, d] = dist[c, d] * p_obs
        
        s = new_dist.sum()
        return new_dist / s if s > 0 else dist

    def update_verify(dist, ans, obs_bool):
        new_dist = np.zeros((10, 10))
        for c in range(10):
            for d in range(10):
                if c == d: continue
                if c == ans:
                    p_obs = pv_true_corr if obs_bool else (1 - pv_true_corr)
                else:
                    p_obs = pv_true_wrong if obs_bool else (1 - pv_true_wrong)
                new_dist[c, d] = dist[c, d] * p_obs
        s = new_dist.sum()
        return new_dist / s if s > 0 else dist

    # Simple greedy strategy with budget awareness
    # We iterate and pick the best action for the question with the lowest max marginal
    while oracle.remaining() >= 1:
        # Find question that is not "done" (confidence < 0.98) and has lowest confidence
        best_q_idx = -1
        max_conf = -1
        min_conf = 2.0
        
        for i, s in enumerate(states):
            if s["done"]: continue
            marg = get_marginal(s["dist"])
            conf = np.max(marg)
            if conf < min_conf:
                min_conf = conf
                best_q_idx = i
        
        if best_q_idx == -1 or min_conf > 0.99:
            break
            
        s = states[best_q_idx]
        rem = oracle.remaining()
        
        # Heuristic action selection
        marg = get_marginal(s["dist"])
        best_ans = np.argmax(marg)
        
        # If we have budget and low confidence, ask. If medium confidence, verify.
        if min_conf < 0.4:
            mode = "careful" if rem > (n_questions * 2) and s["diff"] >= 2 else "fast"
            if mode == "careful" and rem < 3: mode = "fast"
            
            obs = oracle.ask(s["id"], mode)
            s["dist"] = update_ask(s["dist"], s["diff"], mode, obs)
        else:
            # Verify the current best guess
            obs_bool = oracle.verify(s["id"], int(best_ans))
            s["dist"] = update_verify(s["dist"], int(best_ans), obs_bool)
            
        # Check if we should mark as done
        new_marg = get_marginal(s["dist"])
        if np.max(new_marg) > 0.99:
            s["done"] = True

    # Final answers
    for s in states:
        marg = get_marginal(s["dist"])
        results[s["id"]] = int(np.argmax(marg))
        
    return results
