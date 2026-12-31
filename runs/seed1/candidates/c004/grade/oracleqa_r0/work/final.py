import numpy as np

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    results = {}
    
    # Probabilities for 'ask'
    # P(correct | difficulty, mode)
    p_correct_map = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    # Probabilities for 'verify'
    p_v_true_given_correct = 0.85
    p_v_true_given_wrong = 0.3
    
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        
        # Joint distribution P(C=c, D=d) where c is correct, d is distractor
        # c in 0-9, d in 0-9, c != d. Total 90 states.
        probs = np.zeros((10, 10))
        for c in range(10):
            for d in range(10):
                if c != d:
                    probs[c, d] = 1.0 / 90.0
        
        def update_ask(ans, mode):
            nonlocal probs
            p_c = p_correct_map[mode][diff]
            p_w = 1.0 - p_c
            
            likelihood = np.zeros((10, 10))
            for c in range(10):
                for d in range(10):
                    if c == d: continue
                    if ans == c:
                        likelihood[c, d] = p_c
                    elif ans == d:
                        # Wrong and is distractor: 0.6 + 0.4 * (1/9)
                        likelihood[c, d] = p_w * (0.6 + 0.4 / 9.0)
                    else:
                        # Wrong and not distractor: 0.4 * (1/9)
                        likelihood[c, d] = p_w * (0.4 / 9.0)
            
            probs *= likelihood
            prob_sum = probs.sum()
            if prob_sum > 0:
                probs /= prob_sum

        def update_verify(ans, result):
            nonlocal probs
            likelihood = np.zeros((10, 10))
            for c in range(10):
                for d in range(10):
                    if c == d: continue
                    is_correct = (ans == c)
                    if result: # Oracle said True
                        likelihood[c, d] = p_v_true_given_correct if is_correct else p_v_true_given_wrong
                    else: # Oracle said False
                        likelihood[c, d] = (1 - p_v_true_given_correct) if is_correct else (1 - p_v_true_given_wrong)
            
            probs *= likelihood
            prob_sum = probs.sum()
            if prob_sum > 0:
                probs /= prob_sum

        # Strategy: 1 fast (1), 1 careful (3), 1 verify (1) = 5 units
        try:
            # 1. Fast Ask
            if oracle.remaining() >= 1:
                a1 = oracle.ask(qid, "fast")
                update_ask(a1, "fast")
            
            # 2. Careful Ask
            if oracle.remaining() >= 3:
                a2 = oracle.ask(qid, "careful")
                update_ask(a2, "careful")
            
            # 3. Verify most likely
            if oracle.remaining() >= 1:
                marginal_c = probs.sum(axis=1)
                best_guess = int(np.argmax(marginal_c))
                v_res = oracle.verify(qid, best_guess)
                update_verify(best_guess, v_res)
                
        except Exception: # Handle BudgetError or other issues
            pass

        # Final decision
        marginal_c = probs.sum(axis=1)
        results[qid] = int(np.argmax(marginal_c))
        
    return results
