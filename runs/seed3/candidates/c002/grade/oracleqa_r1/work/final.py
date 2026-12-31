import collections

def answer_all(questions, oracle):
    """
    Bayesian agent tracking joint probability of (Correct Answer, Distractor).
    Allocates budget dynamically based on difficulty and confidence.
    """
    results = {}
    
    # P(correct | mode, difficulty)
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # P(True | correct) = 0.85, P(True | wrong) = 0.3
    P_V_GIVEN_C = 0.85
    P_V_GIVEN_W = 0.3

    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        
        # State: (correct_candidate, distractor_candidate)
        # 10 * 9 = 90 possible states. Initial prior is uniform.
        states = {}
        for c in range(10):
            for d in range(10):
                if c != d:
                    states[(c, d)] = 1.0 / 90.0

        def normalize():
            total = sum(states.values())
            if total > 0:
                for k in states:
                    states[k] /= total

        def update_ask(obs_ans, mode):
            p_c = P_CORRECT[mode][diff]
            p_w = 1.0 - p_c
            for (c, d), prob in states.items():
                if obs_ans == c:
                    likelihood = p_c
                elif obs_ans == d:
                    likelihood = p_w * (0.6 + 0.4 / 9.0)
                else:
                    likelihood = p_w * (0.4 / 9.0)
                states[(c, d)] *= likelihood
            normalize()

        def update_verify(ans, outcome):
            for (c, d), prob in states.items():
                if c == ans:
                    likelihood = P_V_GIVEN_C if outcome else (1 - P_V_GIVEN_C)
                else:
                    likelihood = P_V_GIVEN_W if outcome else (1 - P_V_GIVEN_W)
                states[(c, d)] *= likelihood
            normalize()

        def get_best():
            marginal = collections.defaultdict(float)
            for (c, d), prob in states.items():
                marginal[c] += prob
            best_c = max(marginal.keys(), key=lambda k: marginal[k])
            return best_c, marginal[best_c]

        try:
            # Strategy: Minimum 1 ask, then verify or ask more based on confidence
            # Difficulty 1: Fast + Verify
            # Difficulty 2: Careful + Verify
            # Difficulty 3: Careful + Fast/Careful + Verify
            
            if diff == 1:
                ans = oracle.ask(qid, "fast")
                update_ask(ans, "fast")
                v = oracle.verify(qid, ans)
                update_verify(ans, v)
            elif diff == 2:
                ans = oracle.ask(qid, "careful")
                update_ask(ans, "careful")
                v = oracle.verify(qid, ans)
                update_verify(ans, v)
                best_c, conf = get_best()
                if conf < 0.7 and oracle.remaining() > len(questions):
                    ans2 = oracle.ask(qid, "fast")
                    update_ask(ans2, "fast")
            else:
                ans = oracle.ask(qid, "careful")
                update_ask(ans, "careful")
                best_c, conf = get_best()
                if conf < 0.6:
                    ans2 = oracle.ask(qid, "careful")
                    update_ask(ans2, "careful")
                v = oracle.verify(qid, get_best()[0])
                update_verify(get_best()[0], v)

            results[qid] = get_best()[0]
            
        except Exception:
            results[qid] = get_best()[0]
            continue

    return results
