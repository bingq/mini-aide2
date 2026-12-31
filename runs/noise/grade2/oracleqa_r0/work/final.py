import collections

def answer_all(questions, oracle):
    """
    Bayesian agent that explicitly models the joint probability of the correct 
    answer and the fixed distractor to improve robustness against noisy oracle calls.
    """
    # P(correct | mode, difficulty)
    ASK_PROBS = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # Verification: P(True | correct) = 0.85, P(True | wrong) = 0.3
    V_T_GIVEN_C = 0.85
    V_T_GIVEN_W = 0.30

    results = {}

    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        
        # Joint distribution: joint[c][d] is P(correct=c, distractor=d)
        # c and d are in 0-9, and c != d. Total 90 states.
        joint = {}
        for c in range(10):
            for d in range(10):
                if c != d:
                    joint[(c, d)] = 1.0 / 90.0

        def update_ask(obs, mode):
            nonlocal joint
            p_c = ASK_PROBS[mode][diff]
            p_w = 1.0 - p_c
            
            new_joint = {}
            for (c, d), prob in joint.items():
                # Likelihood L(obs | correct=c, distractor=d)
                if obs == c:
                    likelihood = p_c
                elif obs == d:
                    # 60% chance it's the distractor, 40% chance it's random (1/9)
                    likelihood = p_w * (0.6 + 0.4 / 9.0)
                else:
                    # Not correct, not distractor -> must be random (1/9)
                    likelihood = p_w * (0.4 / 9.0)
                new_joint[(c, d)] = prob * likelihood
            
            s = sum(new_joint.values())
            if s > 0:
                joint = {k: v / s for k, v in new_joint.items()}

        def update_verify(target_ans, res):
            nonlocal joint
            new_joint = {}
            for (c, d), prob in joint.items():
                if c == target_ans:
                    likelihood = V_T_GIVEN_C if res else (1.0 - V_T_GIVEN_C)
                else:
                    likelihood = V_T_GIVEN_W if res else (1.0 - V_T_GIVEN_W)
                new_joint[(c, d)] = prob * likelihood
            s = sum(new_joint.values())
            if s > 0:
                joint = {k: v / s for k, v in new_joint.items()}

        def get_marginal_correct():
            m = [0.0] * 10
            for (c, d), prob in joint.items():
                m[c] += prob
            return m

        try:
            spent = 0
            # Strategy based on difficulty and budget
            if diff == 3 and oracle.remaining() >= 3:
                ans = oracle.ask(qid, "careful")
                update_ask(ans, "careful")
                spent += 3
            elif oracle.remaining() >= 1:
                ans = oracle.ask(qid, "fast")
                update_ask(ans, "fast")
                spent += 1

            while spent < 5 and oracle.remaining() >= 1:
                m_probs = get_marginal_correct()
                best_ans = m_probs.index(max(m_probs))
                conf = max(m_probs)
                
                if conf > 0.99:
                    break
                
                # If we have enough budget and confidence is low on hard questions, use careful
                if diff == 3 and spent <= 1 and oracle.remaining() >= 3:
                    ans = oracle.ask(qid, "careful")
                    update_ask(ans, "careful")
                    spent += 3
                elif conf < 0.45 and oracle.remaining() >= 1:
                    ans = oracle.ask(qid, "fast")
                    update_ask(ans, "fast")
                    spent += 1
                elif oracle.remaining() >= 1:
                    res = oracle.verify(qid, best_ans)
                    update_verify(best_ans, res)
                    spent += 1
                else:
                    break
            
            final_probs = get_marginal_correct()
            results[qid] = final_probs.index(max(final_probs))
            
        except Exception:
            final_probs = get_marginal_correct()
            results[qid] = final_probs.index(max(final_probs))
            break

    return results
