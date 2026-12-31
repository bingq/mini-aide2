import collections

def answer_all(questions, oracle):
    results = {}
    
    # Oracle probabilities
    P_ASK_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_VERIFY_GIVEN_CORRECT = 0.85
    P_VERIFY_GIVEN_WRONG = 0.3

    # Total budget management
    total_q = len(questions)
    
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        
        # State: (correct_answer, distractor) where c != d
        # 10 * 9 = 90 states
        states = []
        for c in range(10):
            for d in range(10):
                if c != d:
                    states.append((c, d))
        
        probs = [1.0 / len(states)] * len(states)

        def update_ask(res, mode):
            p_c = P_ASK_CORRECT[mode][diff]
            p_distractor_if_wrong = 0.6
            p_random_if_wrong = 0.4 / 9.0
            
            for idx, (c, d) in enumerate(states):
                if res == c:
                    likelihood = p_c + (1 - p_c) * p_random_if_wrong
                elif res == d:
                    likelihood = (1 - p_c) * (p_distractor_if_wrong + p_random_if_wrong)
                else:
                    likelihood = (1 - p_c) * p_random_if_wrong
                probs[idx] *= likelihood
            normalize()

        def update_verify(ans, val):
            for idx, (c, d) in enumerate(states):
                if c == ans:
                    likelihood = P_VERIFY_GIVEN_CORRECT if val else (1 - P_VERIFY_GIVEN_CORRECT)
                else:
                    likelihood = P_VERIFY_GIVEN_WRONG if val else (1 - P_VERIFY_GIVEN_WRONG)
                probs[idx] *= likelihood
            normalize()

        def normalize():
            s = sum(probs)
            if s > 0:
                for i in range(len(probs)):
                    probs[i] /= s

        def get_best_c():
            c_probs = collections.defaultdict(float)
            for idx, (c, d) in enumerate(states):
                c_probs[c] += probs[idx]
            return max(c_probs, key=c_probs.get), max(c_probs.values())

        try:
            spent = 0
            # Initial query: Careful for hard, Fast for easy
            mode = "careful" if diff >= 2 else "fast"
            cost = 3 if mode == "careful" else 1
            if oracle.remaining() >= cost:
                res = oracle.ask(qid, mode)
                update_ask(res, mode)
                spent += cost
            
            # Refinement loop
            while spent < 5 and oracle.remaining() >= 1:
                best_c, conf = get_best_c()
                if conf > 0.96:
                    break
                
                # If we have a decent candidate, verify it. 
                # Otherwise, get more data with a fast ask.
                if conf > 0.4:
                    val = oracle.verify(qid, best_c)
                    update_verify(best_c, val)
                    spent += 1
                else:
                    res = oracle.ask(qid, "fast")
                    update_ask(res, "fast")
                    spent += 1
            
            final_ans, _ = get_best_c()
            results[qid] = final_ans
            
        except Exception:
            final_ans, _ = get_best_c()
            results[qid] = final_ans
            continue

    return results
