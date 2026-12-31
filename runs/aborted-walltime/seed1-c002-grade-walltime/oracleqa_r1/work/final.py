import collections

def answer_all(questions, oracle):
    """
    Strategic agent using Bayesian updates with a distractor-aware likelihood 
    and optimized budget allocation across difficulties.
    """
    results = {}
    
    # P(correct | mode, difficulty)
    P_ASK = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # P(True | answer is correct) = 0.85, P(True | answer is wrong) = 0.3
    P_VERIFY_CORRECT = 0.85
    P_VERIFY_WRONG = 0.3

    # Track how many times each answer has been seen for a question to detect potential distractors
    observations = collections.defaultdict(list)

    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        probs = [0.1] * 10
        
        def update_probs_ask(obs, mode):
            observations[qid].append(obs)
            p_corr = P_ASK[mode][diff]
            
            # If we've seen this answer before, it might be the fixed distractor.
            # We slightly penalize the likelihood of repeated answers to avoid being 
            # overconfident in a fixed distractor.
            count = observations[qid].count(obs)
            if count > 1:
                # Reduce effective p_corr for repeats to account for distractor bias
                adj_p_corr = p_corr * (0.9 ** (count - 1))
            else:
                adj_p_corr = p_corr
                
            p_wrong_avg = (1 - adj_p_corr) / 9.0
            
            new_probs = []
            for i in range(10):
                likelihood = adj_p_corr if i == obs else p_wrong_avg
                new_probs.append(probs[i] * likelihood)
            
            total = sum(new_probs)
            if total > 0:
                for i in range(10): probs[i] = new_probs[i] / total

        def update_probs_verify(ans, result):
            new_probs = []
            for i in range(10):
                if i == ans:
                    likelihood = P_VERIFY_CORRECT if result else (1 - P_VERIFY_CORRECT)
                else:
                    likelihood = P_VERIFY_WRONG if result else (1 - P_VERIFY_WRONG)
                new_probs.append(probs[i] * likelihood)
            
            total = sum(new_probs)
            if total > 0:
                for i in range(10): probs[i] = new_probs[i] / total

        try:
            # Strategy: Allocate budget based on difficulty and real-time confidence
            if diff == 1:
                ans = oracle.ask(qid, "careful")
                update_probs_ask(ans, "careful")
                if probs[ans] < 0.90:
                    v = oracle.verify(qid, ans)
                    update_probs_verify(ans, v)
            
            elif diff == 2:
                ans = oracle.ask(qid, "careful")
                update_probs_ask(ans, "careful")
                v = oracle.verify(qid, ans)
                update_probs_verify(ans, v)
                if max(probs) < 0.75 and oracle.remaining() >= 1:
                    ans2 = oracle.ask(qid, "fast")
                    update_probs_ask(ans2, "fast")

            else: # Difficulty 3
                ans = oracle.ask(qid, "careful")
                update_probs_ask(ans, "careful")
                v = oracle.verify(qid, ans)
                update_probs_verify(ans, v)
                
                # Hard questions need more evidence
                if max(probs) < 0.65:
                    if oracle.remaining() >= 3:
                        ans2 = oracle.ask(qid, "careful")
                        update_probs_ask(ans2, "careful")
                    elif oracle.remaining() >= 1:
                        ans2 = oracle.ask(qid, "fast")
                        update_probs_ask(ans2, "fast")
                
                # Final verification if still very uncertain
                if max(probs) < 0.55 and oracle.remaining() >= 1:
                    best_guess = probs.index(max(probs))
                    v2 = oracle.verify(qid, best_guess)
                    update_probs_verify(best_guess, v2)

            results[qid] = probs.index(max(probs))

        except Exception:
            if qid not in results:
                results[qid] = probs.index(max(probs))
            continue

    return results
