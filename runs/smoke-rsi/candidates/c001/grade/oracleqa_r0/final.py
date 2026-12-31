import collections

def answer_all(questions, oracle):
    """
    Refined Bayesian agent that models the fixed distractor and dynamically allocates budget.
    """
    results = {}
    
    # Oracle performance profiles
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_TRUE_GIVEN_CORRECT = 0.85
    P_V_TRUE_GIVEN_WRONG = 0.3

    total_questions = len(questions)
    
    # Pre-generate states: (correct_answer, distractor)
    states = []
    for i in range(10):
        for d in range(10):
            if i != d:
                states.append((i, d))
    
    for q_idx, q in enumerate(questions):
        qid = q["id"]
        diff = q["difficulty"]
        
        # Initial uniform distribution over 90 states
        probs = [1.0 / 90.0] * 90

        def update_ask(obs_ans, mode):
            p_c = P_CORRECT[mode][diff]
            p_w = 1.0 - p_c
            # If wrong, 0.6 chance it's the fixed distractor, 0.4 chance it's random (1/9 each)
            p_distractor = p_w * (0.6 + 0.4 / 9.0)
            p_other_wrong = p_w * (0.4 / 9.0)
            
            for idx, (i, d) in enumerate(states):
                if obs_ans == i:
                    p = p_c
                elif obs_ans == d:
                    p = p_distractor
                else:
                    p = p_other_wrong
                probs[idx] *= p
            normalize()

        def update_verify(obs_ans, result):
            for idx, (i, d) in enumerate(states):
                if i == obs_ans:
                    p = P_V_TRUE_GIVEN_CORRECT if result else (1 - P_V_TRUE_GIVEN_CORRECT)
                else:
                    p = P_V_TRUE_GIVEN_WRONG if result else (1 - P_V_TRUE_GIVEN_WRONG)
                probs[idx] *= p
            normalize()

        def normalize():
            s = sum(probs)
            if s > 1e-18:
                for i in range(len(probs)):
                    probs[i] /= s
            else:
                for i in range(len(probs)):
                    probs[i] = 1.0 / 90.0

        def get_best_ans():
            ans_probs = [0.0] * 10
            for idx, (i, d) in enumerate(states):
                ans_probs[i] += probs[idx]
            best_val = max(ans_probs)
            return ans_probs.index(best_val), best_val

        # Budget management
        remaining_q = total_questions - q_idx
        current_total_budget = oracle.remaining()
        fair_share = current_total_budget / remaining_q if remaining_q > 0 else 5
        
        # Allocate more budget to harder questions
        q_limit = fair_share * (1.6 if diff == 3 else 1.1 if diff == 2 else 0.6)
        spent = 0
        
        try:
            while spent < q_limit - 0.5:
                best_ans, confidence = get_best_ans()
                if confidence > 0.98:
                    break
                
                # Decision logic: ask if confidence is low, verify if we have a lead
                # Lowered threshold to 0.4 to leverage cost-effective verify
                if confidence < 0.4:
                    # Prefer careful mode for harder questions if budget allows
                    mode = "careful" if (diff >= 2 and current_total_budget > remaining_q * 4) else "fast"
                    cost = 3 if mode == "careful" else 1
                    if oracle.remaining() < cost: break
                    ans = oracle.ask(qid, mode)
                    update_ask(ans, mode)
                    spent += cost
                else:
                    if oracle.remaining() < 1: break
                    res = oracle.verify(qid, best_ans)
                    update_verify(best_ans, res)
                    spent += 1
                
                current_total_budget = oracle.remaining()
        except Exception:
            pass

        final_ans, _ = get_best_ans()
        results[qid] = final_ans
        
    return results
