import collections

def answer_all(questions, oracle):
    """
    An agent that uses Bayesian inference to track the probability of (correct_answer, distractor) pairs.
    It allocates a budget of 5 units per question.
    """
    results = {}
    
    # Oracle probabilities
    # P(correct) for (fast, careful) by difficulty 1, 2, 3
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # Verification probabilities
    P_VERIFY_TRUE_GIVEN_CORRECT = 0.85
    P_VERIFY_TRUE_GIVEN_WRONG = 0.30

    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        
        # Initialize joint distribution: (correct_answer, distractor)
        # There are 10 possible correct answers and 9 possible distractors for each.
        # Total 90 pairs.
        joint_probs = {}
        for c in range(10):
            for d in range(10):
                if c != d:
                    joint_probs[(c, d)] = 1.0 / 90.0

        def update_ask(obs, mode):
            p_c = P_CORRECT[mode][diff]
            p_w = 1.0 - p_c
            new_probs = {}
            total = 0
            for (c, d), prob in joint_probs.items():
                if obs == c:
                    likelihood = p_c
                elif obs == d:
                    likelihood = p_w * (0.6 + 0.4 / 9.0)
                else:
                    likelihood = p_w * (0.4 / 9.0)
                new_val = prob * likelihood
                new_probs[(c, d)] = new_val
                total += new_val
            
            if total > 0:
                for k in joint_probs:
                    joint_probs[k] = new_probs[k] / total

        def update_verify(ans, result):
            new_probs = {}
            total = 0
            for (c, d), prob in joint_probs.items():
                if ans == c:
                    likelihood = P_VERIFY_TRUE_GIVEN_CORRECT if result else (1 - P_VERIFY_TRUE_GIVEN_CORRECT)
                else:
                    likelihood = P_VERIFY_TRUE_GIVEN_WRONG if result else (1 - P_VERIFY_TRUE_GIVEN_WRONG)
                new_val = prob * likelihood
                new_probs[(c, d)] = new_val
                total += new_val
            
            if total > 0:
                for k in joint_probs:
                    joint_probs[k] = new_probs[k] / total

        try:
            # Strategy: 1 Careful (3) + 2 Fast (2) = 5 units
            # Or 1 Careful (3) + 1 Fast (1) + 1 Verify (1) = 5 units
            if oracle.remaining() >= 3:
                ans = oracle.ask(qid, "careful")
                update_ask(ans, "careful")
            
            # Use remaining 2 units for this question
            for _ in range(2):
                if oracle.remaining() >= 1:
                    # Decide: verify the current best guess or ask again?
                    # If one answer is very likely, verify it. Otherwise, ask.
                    marginal = collections.defaultdict(float)
                    for (c, d), p in joint_probs.items():
                        marginal[c] += p
                    best_guess = max(marginal, key=marginal.get)
                    
                    if marginal[best_guess] > 0.7:
                        res = oracle.verify(qid, best_guess)
                        update_verify(best_guess, res)
                    else:
                        ans = oracle.ask(qid, "fast")
                        update_ask(ans, "fast")
                else:
                    break
                    
            # Final decision
            marginal = collections.defaultdict(float)
            for (c, d), p in joint_probs.items():
                marginal[c] += p
            results[qid] = max(marginal, key=marginal.get)
            
        except Exception: # Handle BudgetError or unexpected issues
            # Fallback to the most likely answer found so far
            marginal = collections.defaultdict(float)
            for (c, d), p in joint_probs.items():
                marginal[c] += p
            results[qid] = max(marginal, key=marginal.get) if marginal else 0

    return results
