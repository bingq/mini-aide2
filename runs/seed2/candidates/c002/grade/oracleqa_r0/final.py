import numpy as np

def answer_all(questions, oracle):
    # Probabilities based on difficulty
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    P_VERIFY_T_GIVEN_CORRECT = 0.85
    P_VERIFY_T_GIVEN_WRONG = 0.3

    answers = {}
    total_questions = len(questions)
    
    for i, q in enumerate(questions):
        qid = q["id"]
        diff = q["difficulty"]
        
        # State: joint probability of (Correct Answer A, Distractor D)
        # A != D, so 90 possible states.
        probs = np.zeros((10, 10))
        for a in range(10):
            for d in range(10):
                if a != d:
                    probs[a, d] = 1.0 / 90.0

        def update_ask(res, mode):
            nonlocal probs
            p_c = P_CORRECT[mode][diff]
            p_w = 1.0 - p_c
            
            # Likelihood L(result | A=a, D=d)
            # If a == res: prob is p_c
            # If a != res:
            #    If d == res: prob is p_w * (0.6 + 0.4/9)
            #    Else: prob is p_w * (0.4/9)
            likelihood = np.zeros((10, 10))
            p_distractor = p_w * (0.6 + 0.4/9.0)
            p_random = p_w * (0.4/9.0)
            
            for a in range(10):
                for d in range(10):
                    if a == d: continue
                    if a == res:
                        likelihood[a, d] = p_c
                    elif d == res:
                        likelihood[a, d] = p_distractor
                    else:
                        likelihood[a, d] = p_random
            
            probs *= likelihood
            probs /= (probs.sum() + 1e-12)

        def update_verify(ans, res_bool):
            nonlocal probs
            likelihood = np.zeros((10, 10))
            p_t_c = P_VERIFY_T_GIVEN_CORRECT
            p_t_w = P_VERIFY_T_GIVEN_WRONG
            
            for a in range(10):
                p = (p_t_c if res_bool else 1-p_t_c) if a == ans else (p_t_w if res_bool else 1-p_t_w)
                likelihood[a, :] = p
            
            for i in range(10):
                likelihood[i, i] = 0
                
            probs *= likelihood
            probs /= (probs.sum() + 1e-12)

        def get_best():
            marginal_a = probs.sum(axis=1)
            return int(np.argmax(marginal_a)), float(np.max(marginal_a))

        spent = 0
        try:
            while spent < 5:
                best_a, conf = get_best()
                remaining_total_budget = oracle.remaining()
                questions_left = total_questions - len(answers)
                avg_budget_left = remaining_total_budget / max(1, questions_left)
                
                # Thresholds for stopping
                threshold = 0.99 if diff == 1 else (0.95 if diff == 2 else 0.90)
                if conf >= threshold and spent >= 2:
                    break

                # Action selection
                if spent == 0:
                    # Use careful if we have budget and it's a hard question
                    if diff >= 2 and avg_budget_left >= 5.0:
                        mode = "careful"
                        res = oracle.ask(qid, mode)
                        update_ask(res, mode)
                        spent += 3
                    else:
                        res = oracle.ask(qid, "fast")
                        update_ask(res, "fast")
                        spent += 1
                elif spent <= 2 and diff == 3 and conf < 0.5 and avg_budget_left > 4.5:
                    res = oracle.ask(qid, "careful")
                    update_ask(res, "careful")
                    spent += 3
                elif spent <= 4:
                    # Verify is very cost-effective for confirming a likely answer
                    if conf > 0.4:
                        v_res = oracle.verify(qid, best_a)
                        update_verify(best_a, v_res)
                        spent += 1
                    else:
                        res = oracle.ask(qid, "fast")
                        update_ask(res, "fast")
                        spent += 1
                else:
                    break
            
            best_a, _ = get_best()
            answers[qid] = best_a
            
        except Exception:
            best_a, _ = get_best()
            answers[qid] = best_a
            continue

    return answers
