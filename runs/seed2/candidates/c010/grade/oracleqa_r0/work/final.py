import numpy as np

def answer_all(questions, oracle):
    # Constants from the problem description
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_CORR = 0.85
    P_V_WRO = 0.30
    P_DISTRACTOR_FIXED = 0.6
    
    num_q = len(questions)
    total_budget = num_q * 5
    results = {}
    
    # State for each question: 10x10 matrix (Correct Answer C, Distractor D)
    # probs[q_idx][c, d] where c != d
    q_states = []
    for q in questions:
        p = np.ones((10, 10))
        np.fill_diagonal(p, 0)
        p /= p.sum()
        q_states.append({
            "id": q["id"],
            "diff": q["difficulty"],
            "probs": p,
            "spent": 0
        })

    def get_entropy(p):
        # Marginal entropy of the correct answer C
        marginal_c = p.sum(axis=1)
        return -np.sum(marginal_c * np.log2(marginal_c + 1e-12))

    def get_expected_gain(q_idx, action):
        state = q_states[q_idx]
        p = state["probs"]
        diff = state["diff"]
        current_ent = get_entropy(p)
        
        expected_ent = 0
        if action == "verify":
            # Candidate is the most likely C
            best_c = np.argmax(p.sum(axis=1))
            # P(obs=True)
            p_true = p.sum(axis=1)[best_c] * P_V_CORR + (1 - p.sum(axis=1)[best_c]) * P_V_WRO
            
            for obs in [True, False]:
                p_obs = p_true if obs else (1 - p_true)
                if p_obs < 1e-6: continue
                new_p = p.copy()
                for c in range(10):
                    lik = P_V_CORR if c == best_c else P_V_WRO
                    if not obs: lik = 1 - lik
                    new_p[c, :] *= lik
                new_p /= new_p.sum()
                expected_ent += p_obs * get_entropy(new_p)
            cost = 1
        else:
            cost = 3 if action == "careful" else 1
            p_corr = P_CORRECT[action][diff]
            # Probabilities of observing each digit 0-9
            marginal_c = p.sum(axis=1)
            for obs in range(10):
                # P(obs | C, D) * P(C, D)
                p_obs = 0
                for c in range(10):
                    for d in range(10):
                        if c == d: continue
                        if obs == c:
                            lik = p_corr
                        elif obs == d:
                            lik = (1 - p_corr) * (P_DISTRACTOR_FIXED + (1 - P_DISTRACTOR_FIXED) / 9)
                        else:
                            lik = (1 - p_corr) * ((1 - P_DISTRACTOR_FIXED) / 9)
                        p_obs += p[c, d] * lik
                
                if p_obs < 1e-6: continue
                new_p = p.copy()
                for c in range(10):
                    for d in range(10):
                        if c == d: continue
                        if obs == c:
                            lik = p_corr
                        elif obs == d:
                            lik = (1 - p_corr) * (P_DISTRACTOR_FIXED + (1 - P_DISTRACTOR_FIXED) / 9)
                        else:
                            lik = (1 - p_corr) * ((1 - P_DISTRACTOR_FIXED) / 9)
                        new_p[c, d] *= lik
                new_p /= new_p.sum()
                expected_ent += p_obs * get_entropy(new_p)
                
        return (current_ent - expected_ent) / cost

    # Main loop: Greedy Information Gain
    while oracle.remaining() > 0:
        best_q_idx = -1
        best_action = None
        max_eig = 0
        
        # To save time, we only check a subset or prioritize
        for i in range(num_q):
            # If confidence is already very high, skip
            if np.max(q_states[i]["probs"].sum(axis=1)) > 0.98:
                continue
                
            for action in ["fast", "careful", "verify"]:
                cost = 3 if action == "careful" else 1
                if oracle.remaining() < cost:
                    continue
                
                eig = get_expected_gain(i, action)
                if eig > max_eig:
                    max_eig = eig
                    best_q_idx = i
                    best_action = action
        
        if best_q_idx == -1 or max_eig < 0.001:
            break
            
        # Execute best action
        state = q_states[best_q_idx]
        try:
            if best_action == "verify":
                best_c = int(np.argmax(state["probs"].sum(axis=1)))
                obs = oracle.verify(state["id"], best_c)
                for c in range(10):
                    lik = P_V_CORR if c == best_c else P_V_WRO
                    if not obs: lik = 1 - lik
                    state["probs"][c, :] *= lik
            else:
                obs = oracle.ask(state["id"], best_action)
                p_corr = P_CORRECT[best_action][state["diff"]]
                for c in range(10):
                    for d in range(10):
                        if c == d: continue
                        if obs == c:
                            lik = p_corr
                        elif obs == d:
                            lik = (1 - p_corr) * (P_DISTRACTOR_FIXED + (1 - P_DISTRACTOR_FIXED) / 9)
                        else:
                            lik = (1 - p_corr) * ((1 - P_DISTRACTOR_FIXED) / 9)
                        state["probs"][c, d] *= lik
            
            state["probs"] /= (state["probs"].sum() + 1e-12)
        except Exception:
            break

    for state in q_states:
        results[state["id"]] = int(np.argmax(state["probs"].sum(axis=1)))
        
    return results
