import collections

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    # Probabilities from the problem description
    # P(correct) for ask(mode)
    P_ASK = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # P(verify=True | answer is correct/wrong)
    P_VERIFY_CORRECT = 0.85
    P_VERIFY_WRONG = 0.30
    
    # Joint probability P(correct=c, distractor=d)
    # Since c != d, there are 10 * 9 = 90 states.
    states = [(c, d) for c in range(10) for d in range(10) if c != d]
    
    results = {}
    q_probs = {} # qid -> list of 90 probabilities
    q_best_guess = {} # qid -> current best answer
    
    for q in questions:
        qid = q["id"]
        q_probs[qid] = [1.0 / 90.0] * 90
        q_best_guess[qid] = 0

    def update_ask(qid, difficulty, mode, observed_a):
        p_acc = P_ASK[mode][difficulty]
        new_probs = []
        for (c, d) in states:
            # P(observed_a | c, d)
            if observed_a == c:
                p_obs = p_acc
            elif observed_a == d:
                # 60% chance of distractor + 40% chance of random (1/9)
                p_obs = (1 - p_acc) * (0.6 + 0.4 / 9.0)
            else:
                # 40% chance of random (1/9)
                p_obs = (1 - p_acc) * (0.4 / 9.0)
            new_probs.append(p_obs)
        
        # Bayesian update
        probs = q_probs[qid]
        updated = [p * w for p, w in zip(probs, new_probs)]
        s = sum(updated)
        q_probs[qid] = [u / s for u in updated]
        update_best_guess(qid)

    def update_verify(qid, answer, observed_v):
        new_probs = []
        for (c, d) in states:
            # P(observed_v | c, d)
            if answer == c:
                p_obs = P_VERIFY_CORRECT if observed_v else (1 - P_VERIFY_CORRECT)
            else:
                p_obs = P_VERIFY_WRONG if observed_v else (1 - P_VERIFY_WRONG)
            new_probs.append(p_obs)
            
        probs = q_probs[qid]
        updated = [p * w for p, w in zip(probs, new_probs)]
        s = sum(updated)
        q_probs[qid] = [u / s for u in updated]
        update_best_guess(qid)

    def update_best_guess(qid):
        marginal = [0.0] * 10
        for i, (c, d) in enumerate(states):
            marginal[c] += q_probs[qid][i]
        q_best_guess[qid] = marginal.index(max(marginal))

    def get_confidence(qid):
        marginal = [0.0] * 10
        for i, (c, d) in enumerate(states):
            marginal[c] += q_probs[qid][i]
        return max(marginal)

    # Initial pass: Get one answer for every question
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        # Use careful for hard, fast for easy
        mode = "careful" if diff >= 2 else "fast"
        try:
            ans = oracle.ask(qid, mode)
            update_ask(qid, diff, mode, ans)
        except: break

    # Refinement pass: Use remaining budget to verify or re-ask
    while oracle.remaining() >= 1:
        # Pick the question we are least confident about
        qid_to_improve = min(q_probs.keys(), key=get_confidence)
        if get_confidence(qid_to_improve) > 0.98:
            break
            
        q_meta = next(q for q in questions if q["id"] == qid_to_improve)
        diff = q_meta["difficulty"]
        best_a = q_best_guess[qid_to_improve]
        
        try:
            # If very low confidence and enough budget, ask again
            if get_confidence(qid_to_improve) < 0.4 and oracle.remaining() >= 3:
                mode = "careful" if diff >= 2 else "fast"
                ans = oracle.ask(qid_to_improve, mode)
                update_ask(qid_to_improve, diff, mode, ans)
            else:
                # Otherwise verify the current best guess
                v = oracle.verify(qid_to_improve, best_a)
                update_verify(qid_to_improve, best_a, v)
        except:
            break

    for qid in q_probs:
        results[qid] = q_best_guess[qid]
    
    return results
