import math

def answer_all(questions, oracle):
    results = {}
    total_q = len(questions)
    
    # Oracle Probabilities
    p_ask_correct = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    p_v_c = 0.85
    p_v_w = 0.3

    def get_initial_probs():
        # Joint distribution: P(Correct=i, Distractor=j) where i != j
        # 10 choices for i, 9 choices for j = 90 states
        p = {}
        for i in range(10):
            for j in range(10):
                if i == j: continue
                p[(i, j)] = 1.0 / 90.0
        return p

    def update_ask(probs, ans, mode, diff):
        p_c = p_ask_correct[mode][diff]
        new_probs = {}
        total = 0
        for (i, j), val in probs.items():
            if i == ans:
                likelihood = p_c
            elif j == ans:
                # Wrong answer is the fixed distractor
                likelihood = (1 - p_c) * 0.6
            else:
                # Wrong answer is one of the other 8 random choices
                likelihood = (1 - p_c) * 0.4 / 8.0
            new_val = val * likelihood
            new_probs[(i, j)] = new_val
            total += new_val
        
        if total == 0: return probs
        return {k: v / total for k, v in new_probs.items()}

    def update_verify(probs, ans, result):
        new_probs = {}
        total = 0
        for (i, j), val in probs.items():
            if i == ans:
                likelihood = p_v_c if result else (1 - p_v_c)
            else:
                likelihood = p_v_w if result else (1 - p_v_w)
            new_val = val * likelihood
            new_probs[(i, j)] = new_val
            total += new_val
        
        if total == 0: return probs
        return {k: v / total for k, v in new_probs.items()}

    def get_marginal_correct(probs):
        marginal = [0.0] * 10
        for (i, j), val in probs.items():
            marginal[i] += val
        return marginal

    for idx, q in enumerate(questions):
        qid = q["id"]
        diff = q["difficulty"]
        probs = get_initial_probs()
        spent = 0
        
        # Dynamic budget allocation
        remaining_q = total_q - idx
        current_budget = oracle.remaining()
        avg_remaining = current_budget / remaining_q if remaining_q > 0 else 5
        
        # Set limits and thresholds based on difficulty
        if diff == 1:
            limit = 3
            threshold = 0.96
        elif diff == 2:
            limit = max(4, int(avg_remaining))
            threshold = 0.95
        else:
            limit = max(6, int(avg_remaining + 1))
            threshold = 0.90

        try:
            while spent < limit:
                marginal = get_marginal_correct(probs)
                best_ans = marginal.index(max(marginal))
                conf = marginal[best_ans]

                if conf >= threshold and spent >= 2:
                    break
                
                # Decision logic
                if spent == 0:
                    ans = oracle.ask(qid, "fast")
                    probs = update_ask(probs, ans, "fast", diff)
                    spent += 1
                elif diff == 3 and spent == 1 and conf < 0.5:
                    # For very hard questions, a second fast probe helps identify the distractor
                    ans = oracle.ask(qid, "fast")
                    probs = update_ask(probs, ans, "fast", diff)
                    spent += 1
                elif conf < 0.25 and spent <= limit - 3:
                    # Use careful only if we are extremely unsure
                    ans = oracle.ask(qid, "careful")
                    probs = update_ask(probs, ans, "careful", diff)
                    spent += 3
                elif spent < limit:
                    # Verify is cost-effective for confirming candidates
                    res = oracle.verify(qid, best_ans)
                    probs = update_verify(probs, best_ans, res)
                    spent += 1
                else:
                    break
            
            final_marginal = get_marginal_correct(probs)
            results[qid] = final_marginal.index(max(final_marginal))
            
        except Exception:
            final_marginal = get_marginal_correct(probs)
            results[qid] = final_marginal.index(max(final_marginal))
            for i in range(idx + 1, total_q):
                if questions[i]["id"] not in results:
                    results[questions[i]["id"]] = 0
            return results

    return results
