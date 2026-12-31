import math

def answer_all(questions, oracle):
    """
    An agent that uses Bayesian updates over the joint distribution of the 
    correct answer and the fixed distractor, with refined budget allocation
    and decision thresholds.
    """
    P_CORRECT_FAST = {1: 0.75, 2: 0.5, 3: 0.3}
    P_CORRECT_CAREFUL = {1: 0.9, 2: 0.7, 3: 0.5}
    P_VERIFY_CORRECT = 0.85
    P_VERIFY_WRONG = 0.3
    
    results = {}
    total_q = len(questions)
    
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        
        # Joint distribution: P(Correct=c, Distractor=d)
        # c is the correct answer, d is the fixed distractor (c != d)
        joint_probs = {}
        for c in range(10):
            for d in range(10):
                if c != d:
                    joint_probs[(c, d)] = 1.0 / 90.0

        def update_ask(obs_ans, mode):
            acc = P_CORRECT_FAST[diff] if mode == "fast" else P_CORRECT_CAREFUL[diff]
            p_wrong = 1.0 - acc
            for (c, d), prob in joint_probs.items():
                if obs_ans == c:
                    likelihood = acc
                elif obs_ans == d:
                    # 0.6 chance it's the distractor + 0.4 chance it's a random wrong answer (1/9)
                    likelihood = p_wrong * (0.6 + 0.4 * (1.0/9.0))
                else:
                    # 0.4 chance it's a random wrong answer (1/9)
                    likelihood = p_wrong * (0.4 * (1.0/9.0))
                joint_probs[(c, d)] *= likelihood
            normalize()

        def update_verify(tested_ans, result):
            p_hit = P_VERIFY_CORRECT if result else (1.0 - P_VERIFY_CORRECT)
            p_miss = P_VERIFY_WRONG if result else (1.0 - P_VERIFY_WRONG)
            for (c, d), prob in joint_probs.items():
                likelihood = p_hit if c == tested_ans else p_miss
                joint_probs[(c, d)] *= likelihood
            normalize()

        def normalize():
            s = sum(joint_probs.values())
            if s > 1e-25:
                for k in joint_probs:
                    joint_probs[k] /= s

        def get_marginal_correct():
            marginal = [0.0] * 10
            for (c, d), prob in joint_probs.items():
                marginal[c] += prob
            return marginal

        try:
            spent = 0
            # Dynamic budget: allow more for harder questions
            rem_q = total_q - len(results)
            avg_remaining = oracle.remaining() / rem_q if rem_q > 0 else 0
            
            # Increase max_cost for difficulty 3 to handle noise
            max_cost = {1: 3, 2: 5, 3: 8}[diff]
            if avg_remaining > 5.5:
                max_cost += 2

            while spent < max_cost and oracle.remaining() > 0:
                marginal = get_marginal_correct()
                best_ans = marginal.index(max(marginal))
                conf = marginal[best_ans]
                
                # Stop if we are very confident
                stop_conf = {1: 0.96, 2: 0.92, 3: 0.88}[diff]
                if conf > stop_conf:
                    break
                
                # Decision logic: Verify is cheap and effective if we have any lead
                if conf > 0.35 and oracle.remaining() >= 1:
                    res = oracle.verify(qid, best_ans)
                    update_verify(best_ans, res)
                    spent += 1
                else:
                    # Use careful mode for harder questions if budget is healthy
                    use_careful = (diff >= 2 and oracle.remaining() >= 4 and (max_cost - spent) >= 3)
                    mode = "careful" if use_careful else "fast"
                    cost = 3 if mode == "careful" else 1
                    
                    if oracle.remaining() >= cost:
                        ans = oracle.ask(qid, mode)
                        update_ask(ans, mode)
                        spent += cost
                    else:
                        break
            
            final_marginal = get_marginal_correct()
            results[qid] = final_marginal.index(max(final_marginal))
            
        except Exception:
            if qid not in results:
                results[qid] = 0
            continue

    return results
