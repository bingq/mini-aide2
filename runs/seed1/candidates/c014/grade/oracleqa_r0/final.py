import numpy as np

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    num_questions = len(questions)
    budget = oracle.remaining()
    
    # Probabilities based on difficulty
    # P(correct | mode, difficulty)
    p_correct_map = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    # Joint distribution: P(C=i, D=j) where C is correct, D is distractor
    # i, j in 0..9, i != j. Total 90 states.
    states = []
    for i in range(10):
        for j in range(10):
            if i != j:
                states.append((i, j))
    
    q_data = {}
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        # Uniform prior over 90 possible (C, D) pairs
        probs = np.ones(len(states)) / len(states)
        q_data[qid] = {
            "diff": diff,
            "probs": probs,
            "done": False
        }

    def update_ask(qid, mode, obs):
        diff = q_data[qid]["diff"]
        p_c = p_correct_map[mode][diff]
        new_probs = np.zeros(len(states))
        for idx, (c, d) in enumerate(states):
            if obs == c:
                # P(obs|C, D) = P(correct) + P(wrong) * 0.4 * 0.1
                # (Assuming 'random' means 1/10 chance for any answer)
                p_obs = p_c + (1 - p_c) * (0.4 * 0.1)
            elif obs == d:
                # P(obs|C, D) = P(wrong) * (0.6 + 0.4 * 0.1)
                p_obs = (1 - p_c) * (0.6 + 0.04)
            else:
                # P(obs|C, D) = P(wrong) * (0.4 * 0.1)
                p_obs = (1 - p_c) * 0.04
            new_probs[idx] = q_data[qid]["probs"][idx] * p_obs
        
        total = np.sum(new_probs)
        if total > 0:
            q_data[qid]["probs"] = new_probs / total

    def update_verify(qid, ans, obs):
        # P(True | correct) = 0.85, P(True | wrong) = 0.3
        p_v_given_c = 0.85 if obs else 0.15
        p_v_given_not_c = 0.3 if obs else 0.7
        
        new_probs = np.zeros(len(states))
        for idx, (c, d) in enumerate(states):
            p_obs = p_v_given_c if c == ans else p_v_given_not_c
            new_probs[idx] = q_data[qid]["probs"][idx] * p_obs
            
        total = np.sum(new_probs)
        if total > 0:
            q_data[qid]["probs"] = new_probs / total

    def get_best_guess(qid):
        marginal_c = np.zeros(10)
        for idx, (c, d) in enumerate(states):
            marginal_c[c] += q_data[qid]["probs"][idx]
        return np.argmax(marginal_c), np.max(marginal_c)

    # Strategy: 
    # 1. Initial fast ask for every question (Cost: N)
    # 2. Repeatedly pick the question with lowest confidence and verify/ask until budget low
    
    qids = [q["id"] for q in questions]
    
    # Phase 1: Initial information
    for qid in qids:
        if oracle.remaining() >= 1:
            res = oracle.ask(qid, "fast")
            update_ask(qid, "fast", res)
            
    # Phase 2: Refine
    while oracle.remaining() >= 1:
        # Find question with lowest max marginal probability
        best_guesses = {qid: get_best_guess(qid) for qid in qids}
        target_qid = min(qids, key=lambda q: best_guesses[q][1])
        
        current_conf = best_guesses[target_qid][1]
        if current_conf > 0.98: # Sufficiently confident
            # If all are confident, break or pick the absolute lowest
            if all(best_guesses[q][1] > 0.98 for q in qids):
                break
        
        # Decide action: verify best guess or ask again
        # If confidence is low, ask is better. If high, verify is better.
        if current_conf < 0.4 and oracle.remaining() >= 1:
            res = oracle.ask(target_qid, "fast")
            update_ask(target_qid, "fast", res)
        elif oracle.remaining() >= 1:
            ans, _ = best_guesses[target_qid]
            res = oracle.verify(target_qid, ans)
            update_verify(target_qid, ans, res)
        else:
            break

    results = {}
    for qid in qids:
        ans, _ = get_best_guess(qid)
        results[qid] = int(ans)
        
    return results
