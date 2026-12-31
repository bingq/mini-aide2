import numpy as np

def answer_all(questions, oracle):
    num_questions = len(questions)
    budget_per_question = 5
    total_budget = num_questions * budget_per_question
    
    # Probabilities for ask(mode)
    # P(ans | C, D, mode, diff)
    # fast: {1: 0.75, 2: 0.5, 3: 0.3}, careful: {1: 0.9, 2: 0.7, 3: 0.5}
    p_correct = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    # Probabilities for verify(qid, answer)
    # P(True | correct) = 0.85, P(True | wrong) = 0.30
    p_verify_true_given_correct = 0.85
    p_verify_true_given_wrong = 0.30

    # Initialize joint probability P(C, D) for each question
    # C is correct answer (0-9), D is distractor (0-9), C != D
    states = []
    for q in questions:
        prob = np.zeros((10, 10))
        for c in range(10):
            for d in range(10):
                if c != d:
                    prob[c, d] = 1.0 / 90.0
        states.append({
            "id": q["id"],
            "difficulty": q["difficulty"],
            "prob": prob,
            "spent": 0
        })

    def get_marginal_c(prob):
        return np.sum(prob, axis=1)

    def update_ask(prob, diff, mode, answer):
        p = p_correct[mode][diff]
        new_prob = np.zeros((10, 10))
        for c in range(10):
            for d in range(10):
                if c == d: continue
                # Likelihood L = P(ans | C=c, D=d)
                # Wrong answer is D with 0.6, else random (0.4 * 1/10)
                if answer == c:
                    likelihood = p + (1 - p) * 0.04
                elif answer == d:
                    likelihood = (1 - p) * 0.6 + (1 - p) * 0.04
                else:
                    likelihood = (1 - p) * 0.04
                new_prob[c, d] = prob[c, d] * likelihood
        
        s = np.sum(new_prob)
        return new_prob / s if s > 0 else prob

    def update_verify(prob, answer, result):
        new_prob = np.zeros((10, 10))
        for c in range(10):
            for d in range(10):
                if c == d: continue
                if answer == c:
                    likelihood = p_verify_true_given_correct if result else (1 - p_verify_true_given_correct)
                else:
                    likelihood = p_verify_true_given_wrong if result else (1 - p_verify_true_given_wrong)
                new_prob[c, d] = prob[c, d] * likelihood
        
        s = np.sum(new_prob)
        return new_prob / s if s > 0 else prob

    # Main loop: spend budget until exhausted
    while oracle.remaining() >= 1:
        # Find question with lowest confidence (max marginal C)
        best_q_idx = -1
        min_conf = 1.1
        
        for i, s in enumerate(states):
            marginal = get_marginal_c(s["prob"])
            conf = np.max(marginal)
            if conf < min_conf:
                min_conf = conf
                best_q_idx = i
        
        if best_q_idx == -1:
            break
            
        target = states[best_q_idx]
        marginal = get_marginal_c(target["prob"])
        best_guess = np.argmax(marginal)
        
        # Decision: verify if confidence is decent, else ask
        # Cost check: careful costs 3, fast/verify cost 1
        rem = oracle.remaining()
        if min_conf > 0.45 and rem >= 1:
            res = oracle.verify(target["id"], int(best_guess))
            target["prob"] = update_verify(target["prob"], best_guess, res)
        elif rem >= 1:
            # Prefer fast to get more samples
            res = oracle.ask(target["id"], "fast")
            target["prob"] = update_ask(target["prob"], target["difficulty"], "fast", res)
        else:
            break

    # Final answers
    results = {}
    for s in states:
        marginal = get_marginal_c(s["prob"])
        results[s["id"]] = int(np.argmax(marginal))
        
    return results
