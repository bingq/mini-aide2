import numpy as np

def answer_all(questions, oracle):
    results = {}
    
    # Oracle parameters
    acc_map = {
        1: {"fast": 0.75, "careful": 0.90},
        2: {"fast": 0.50, "careful": 0.70},
        3: {"fast": 0.30, "careful": 0.50}
    }
    P_V_T_GIVEN_C = 0.85
    P_V_T_GIVEN_W = 0.30
    
    total_q = len(questions)
    
    for q_idx, q in enumerate(questions):
        qid = q["id"]
        diff = q["difficulty"]
        
        # Joint distribution: P(Correct=i, Distractor=j)
        # i, j in 0..9, i != j. 90 possible states.
        joint_probs = np.zeros((10, 10))
        for i in range(10):
            for j in range(10):
                if i != j:
                    joint_probs[i, j] = 1.0 / 90.0

        def update_ask(obs, mode):
            p_c = acc_map[diff][mode]
            p_err = 1.0 - p_c
            likelihood = np.zeros((10, 10))
            for i in range(10):
                for j in range(10):
                    if i == j: continue
                    if i == obs:
                        likelihood[i, j] = p_c
                    elif j == obs:
                        # Distractor case: 0.6 fixed + 0.4 random/9
                        likelihood[i, j] = p_err * (0.6 + 0.4/9.0)
                    else:
                        # Random error case: 0.4 random/9
                        likelihood[i, j] = p_err * (0.4/9.0)
            
            nonlocal joint_probs
            joint_probs *= likelihood
            s = joint_probs.sum()
            if s > 0: joint_probs /= s

        def update_verify(obs_bool, ans_tested):
            likelihood = np.zeros((10, 10))
            for i in range(10):
                for j in range(10):
                    if i == j: continue
                    if i == ans_tested:
                        likelihood[i, j] = P_V_T_GIVEN_C if obs_bool else (1.0 - P_V_T_GIVEN_C)
                    else:
                        likelihood[i, j] = P_V_T_GIVEN_W if obs_bool else (1.0 - P_V_T_GIVEN_W)
            
            nonlocal joint_probs
            joint_probs *= likelihood
            s = joint_probs.sum()
            if s > 0: joint_probs /= s

        def get_marginal_correct():
            return joint_probs.sum(axis=1)

        try:
            # Initial query: Careful for high difficulty, Fast for low if budget is tight
            if oracle.remaining() >= 3:
                update_ask(oracle.ask(qid, "careful"), "careful")
            elif oracle.remaining() >= 1:
                update_ask(oracle.ask(qid, "fast"), "fast")

            # Dynamic refinement
            # Adjust max_cost based on remaining budget relative to remaining questions
            q_remaining = total_q - q_idx
            avg_budget_left = oracle.remaining() / q_remaining if q_remaining > 0 else 0
            
            # Target budget based on difficulty and global availability
            max_cost = {1: 3, 2: 5, 3: 7}[diff]
            if avg_budget_left > 6:
                max_cost += 2
            
            spent = 3
            while oracle.remaining() >= 1 and spent < max_cost:
                marginal = get_marginal_correct()
                best_ans = np.argmax(marginal)
                conf = marginal[best_ans]
                
                # Confidence thresholds (slightly more aggressive to save budget)
                if diff == 1 and conf > 0.96: break
                if diff == 2 and conf > 0.92: break
                if diff == 3 and conf > 0.88: break
                
                # Safety check: ensure we have at least 2 units per remaining question
                if oracle.remaining() < q_remaining * 2.5 and conf > 0.7:
                    break

                # Strategy: Verify is very cost-effective for confirmation
                if conf > 0.35:
                    update_verify(oracle.verify(qid, int(best_ans)), int(best_ans))
                    spent += 1
                else:
                    # If very uncertain, use fast ask to narrow down candidates
                    update_ask(oracle.ask(qid, "fast"), "fast")
                    spent += 1
                        
        except Exception:
            pass
        
        results[qid] = int(np.argmax(get_marginal_correct()))
        
    return results
