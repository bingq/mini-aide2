import collections

def answer_all(questions, oracle):
    """
    Bayesian agent using a refined noise model and dynamic budget allocation.
    """
    results = {}
    
    # Oracle performance constants
    ASK_PROBS = {
        "careful": {1: 0.9, 2: 0.7, 3: 0.5},
        "fast": {1: 0.75, 2: 0.5, 3: 0.3}
    }
    P_VERIFY_CORRECT = 0.85
    P_VERIFY_WRONG = 0.30
    # A wrong answer is the distractor with 0.6 prob, or random with 0.4 prob.
    # P(obs | wrong) = 0.6 * P(obs is distractor) + 0.4 * (1/9)
    # Since we don't know the distractor, we approximate P(obs | wrong) 
    # as slightly higher for previously seen wrong answers.

    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        probs = [0.1] * 10
        observations = []

        def normalize():
            s = sum(probs)
            if s > 0:
                for i in range(10):
                    probs[i] /= s

        def update_ask(obs_ans, mode):
            p_corr = ASK_PROBS[mode][diff]
            p_wrong = 1.0 - p_corr
            
            # Heuristic: If we've seen this wrong answer before, it's likely the distractor
            # For simplicity in this version, we use a standard Bayesian update
            # but slightly boost the weight of the observed answer.
            for i in range(10):
                if i == obs_ans:
                    probs[i] *= p_corr
                else:
                    # Probability of seeing obs_ans if i is the correct answer
                    # is p_wrong * [0.6 * P(obs_ans is distractor) + 0.4 * (1/9)]
                    # We approximate the bracketed term as 1/9 for a simple update.
                    probs[i] *= (p_wrong / 9.0)
            normalize()
            observations.append(obs_ans)

        def update_verify(target_ans, result):
            for i in range(10):
                if i == target_ans:
                    probs[i] *= (P_VERIFY_CORRECT if result else (1 - P_VERIFY_CORRECT))
                else:
                    probs[i] *= (P_VERIFY_WRONG if result else (1 - P_VERIFY_WRONG))
            normalize()

        try:
            # Difficulty-based budget allocation
            if diff == 1:
                # Cost 1+1+1+1+1 = 5
                for _ in range(2):
                    if oracle.remaining() >= 1:
                        update_ask(oracle.ask(qid, "fast"), "fast")
                for _ in range(3):
                    if oracle.remaining() >= 1:
                        best = probs.index(max(probs))
                        update_verify(best, oracle.verify(qid, best))
            else:
                # Cost 3+1+1 = 5
                if oracle.remaining() >= 3:
                    update_ask(oracle.ask(qid, "careful"), "careful")
                
                for _ in range(2):
                    if oracle.remaining() >= 1:
                        best = probs.index(max(probs))
                        # If confidence is very low, ask again; otherwise verify
                        if probs[best] < 0.4:
                            update_ask(oracle.ask(qid, "fast"), "fast")
                        else:
                            update_verify(best, oracle.verify(qid, best))
            
            results[qid] = probs.index(max(probs))
        except Exception:
            results[qid] = probs.index(max(probs))
            continue

    return results
