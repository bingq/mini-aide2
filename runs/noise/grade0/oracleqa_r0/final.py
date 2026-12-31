import numpy as np

def answer_all(questions, oracle):
    num_questions = len(questions)
    total_budget = oracle.remaining()
    results = {}
    
    # P(correct) for (fast, careful)
    p_success = {
        1: (0.75, 0.9),
        2: (0.5, 0.7),
        3: (0.3, 0.5)
    }
    
    # Verification probabilities
    # P(V=True | correct) = 0.85, P(V=True | wrong) = 0.3
    P_V_CORR = 0.85
    P_V_WRO = 0.30

    def get_initial_probs():
        # State: (answer, distractor) where answer != distractor
        # 10 possible answers * 9 possible distractors = 90 states
        probs = np.ones((10, 10)) / 90.0
        np.fill_diagonal(probs, 0)
        return probs

    def update_ask(probs, difficulty, mode, result):
        p = p_success[difficulty][0 if mode == "fast" else 1]
        new_probs = np.zeros((10, 10))
        for a in range(10):
            for d in range(10):
                if a == d: continue
                if result == a:
                    likelihood = p
                elif result == d:
                    likelihood = (1 - p) * 0.6
                else:
                    # 8 other possible wrong answers (excluding answer and distractor)
                    likelihood = (1 - p) * 0.4 / 8
                new_probs[a, d] = probs[a, d] * likelihood
        s = new_probs.sum()
        return new_probs / s if s > 0 else probs

    def update_verify(probs, answer, result):
        new_probs = np.zeros((10, 10))
        for a in range(10):
            for d in range(10):
                if a == d: continue
                if a == answer:
                    likelihood = P_V_CORR if result else (1 - P_V_CORR)
                else:
                    likelihood = P_V_WRO if result else (1 - P_V_WRO)
                new_probs[a, d] = probs[a, d] * likelihood
        s = new_probs.sum()
        return new_probs / s if s > 0 else probs

    for i, q in enumerate(questions):
        qid = q["id"]
        diff = q["difficulty"]
        probs = get_initial_probs()
        q_spent = 0
        
        # Dynamic limit based on difficulty and remaining budget
        # Average budget is 5. We shift more to difficulty 3.
        limit = {1: 3, 2: 5, 3: 9}[diff]
        conf_threshold = {1: 0.99, 2: 0.94, 3: 0.85}[diff]

        try:
            while q_spent < limit and oracle.remaining() > 0:
                ans_probs = probs.sum(axis=1)
                best_ans = np.argmax(ans_probs)
                confidence = ans_probs[best_ans]

                if confidence >= conf_threshold and q_spent >= 1:
                    break
                
                rem = oracle.remaining()
                if q_spent == 0:
                    # Start with "fast" for all to maximize initial info/cost
                    # Only use careful if it's a very hard question and we have surplus
                    mode = "careful" if (diff == 3 and rem > (num_questions - i) * 5) else "fast"
                    cost = 3 if mode == "careful" else 1
                    
                    if rem >= cost:
                        res = oracle.ask(qid, mode)
                        q_spent += cost
                        probs = update_ask(probs, diff, mode, res)
                    else: break
                else:
                    # Decide: Verify is cheap (1) and good for confirming/rejecting
                    if confidence > 0.3 and rem >= 1:
                        res = oracle.verify(qid, int(best_ans))
                        q_spent += 1
                        probs = update_verify(probs, int(best_ans), res)
                    elif rem >= 1:
                        res = oracle.ask(qid, "fast")
                        q_spent += 1
                        probs = update_ask(probs, diff, "fast", res)
                    else: break
            
            results[qid] = int(np.argmax(probs.sum(axis=1)))
        except Exception:
            if qid not in results:
                results[qid] = 0

    # Ensure all questions have an answer
    for q in questions:
        if q["id"] not in results:
            results[q["id"]] = 0
            
    return results
