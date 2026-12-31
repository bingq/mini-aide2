import numpy as np

def answer_all(questions, oracle):
    """
    Improved Bayesian agent modeling (Correct, Distractor) pairs.
    Optimizes action selection by refining 'careful' query usage for hard questions
    and adjusting verification thresholds based on budget pressure.
    """
    results = {}
    
    # Oracle Probabilities
    p_ask_fast = {1: 0.75, 2: 0.5, 3: 0.3}
    p_ask_careful = {1: 0.9, 2: 0.7, 3: 0.5}
    p_v_corr = 0.85
    p_v_wrong = 0.3
    
    # State space: 90 pairs of (Correct Answer, Distractor)
    states = []
    for i in range(10):
        for j in range(10):
            if i != j:
                states.append((i, j))
    states = np.array(states) # (90, 2)

    def get_ask_likelihood(ans, diff, mode):
        p = p_ask_fast[diff] if mode == "fast" else p_ask_careful[diff]
        # P(ans | C, D) = p*[ans==C] + (1-p)*0.6*[ans==D] + (1-p)*0.4*0.1
        l = np.full(90, (1 - p) * 0.04)
        l[states[:, 0] == ans] += p
        l[states[:, 1] == ans] += (1 - p) * 0.6
        return l

    def get_verify_likelihood(ans, res):
        # P(V=res | C)
        l = np.where(states[:, 0] == ans, p_v_corr, p_v_wrong)
        return l if res else (1.0 - l)

    total_q = len(questions)
    
    for idx, q in enumerate(questions):
        qid = q["id"]
        diff = q["difficulty"]
        probs = np.full(90, 1.0 / 90.0)
        spent = 0
        
        # Dynamic budget allocation
        remaining_budget = oracle.remaining()
        qs_left = total_q - idx
        
        # Target spend based on difficulty
        # Diff 1: 2, Diff 2: 4-5, Diff 3: 8-9
        base_target = {1: 2, 2: 4, 3: 8}[diff]
        # Distribute surplus budget
        surplus = max(0, (remaining_budget - (qs_left * 3.2)) / (qs_left if qs_left > 0 else 1))
        max_spend = base_target + surplus

        try:
            while spent < max_spend and oracle.remaining() > 0:
                # Calculate marginal probability for each answer
                marginal = np.zeros(10)
                for i in range(10):
                    marginal[i] = np.sum(probs[states[:, 0] == i])
                
                best_ans = np.argmax(marginal)
                confidence = marginal[best_ans]
                
                if confidence > 0.97:
                    break
                
                # Action Selection
                # 1. Verification: use if we have a decent candidate
                v_thresh = 0.55 if (remaining_budget / (qs_left + 1)) < 3.5 else 0.48
                if confidence > v_thresh:
                    res = oracle.verify(qid, int(best_ans))
                    spent += 1
                    probs *= get_verify_likelihood(best_ans, res)
                # 2. Careful Query: High difficulty needs better signal
                elif diff == 3 and spent <= 3 and oracle.remaining() >= (qs_left + 3):
                    # Use careful if we haven't spent much or confidence is very low
                    ans = oracle.ask(qid, "careful")
                    spent += 3
                    probs *= get_ask_likelihood(ans, diff, "careful")
                # 3. Careful Query: Difficulty 2 if we are really struggling
                elif diff == 2 and spent == 0 and oracle.remaining() >= (qs_left + 5):
                    ans = oracle.ask(qid, "careful")
                    spent += 3
                    probs *= get_ask_likelihood(ans, diff, "careful")
                # 4. Default to Fast
                else:
                    ans = oracle.ask(qid, "fast")
                    spent += 1
                    probs *= get_ask_likelihood(ans, diff, "fast")
                
                probs /= (np.sum(probs) + 1e-18)
                
                # Safety: ensure at least 1 unit per remaining question
                if oracle.remaining() <= (qs_left - 1):
                    break
            
            final_marginal = np.zeros(10)
            for i in range(10):
                final_marginal[i] = np.sum(probs[states[:, 0] == i])
            results[qid] = int(np.argmax(final_marginal))
            
        except Exception:
            final_marginal = np.zeros(10)
            for i in range(10):
                final_marginal[i] = np.sum(probs[states[:, 0] == i])
            results[qid] = int(np.argmax(final_marginal))
            if oracle.remaining() <= 0:
                break

    # Fill missing answers if budget ran out
    for q in questions:
        if q["id"] not in results:
            results[q["id"]] = 0
            
    return results
