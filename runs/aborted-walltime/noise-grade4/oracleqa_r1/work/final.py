import collections

def answer_all(questions, oracle):
    # Oracle performance constants
    P_ASK_CORR = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_CORR = 0.85
    P_V_WRONG = 0.3
    P_DISTRACTOR = 0.6

    results = {}
    
    # Process questions; difficulty 1 is easiest to solve quickly
    sorted_questions = sorted(questions, key=lambda x: x["difficulty"])

    for q in sorted_questions:
        qid = q["id"]
        diff = q["difficulty"]
        
        # Joint distribution: joint[c][d] = P(correct=c, distractor=d)
        # There are 10 choices for c, and 9 choices for d (d != c).
        joint = [[1.0/90.0 if c != d else 0.0 for d in range(10)] for c in range(10)]
        
        def get_marginal_c():
            return [sum(joint[c]) for c in range(10)]

        def normalize():
            total = sum(sum(row) for row in joint)
            if total > 0:
                for c in range(10):
                    for d in range(10):
                        joint[c][d] /= total

        def update_ask(obs, mode):
            p_c = P_ASK_CORR[mode][diff]
            p_w = 1.0 - p_c
            for c in range(10):
                for d in range(10):
                    if c == d: continue
                    if obs == c:
                        likelihood = p_c
                    elif obs == d:
                        likelihood = p_w * P_DISTRACTOR + p_w * (1 - P_DISTRACTOR) / 9.0
                    else:
                        likelihood = p_w * (1 - P_DISTRACTOR) / 9.0
                    joint[c][d] *= likelihood
            normalize()

        def update_verify(val, outcome):
            l_true = P_V_CORR
            l_false = 1.0 - P_V_CORR
            w_true = P_V_WRONG
            w_false = 1.0 - P_V_WRONG
            
            for c in range(10):
                for d in range(10):
                    if c == d: continue
                    if c == val:
                        joint[c][d] *= (l_true if outcome else l_false)
                    else:
                        joint[c][d] *= (w_true if outcome else w_false)
            normalize()

        spent = 0
        max_spent = 4 if diff == 1 else (6 if diff == 2 else 9)
        conf_threshold = 0.98 if diff == 1 else (0.94 if diff == 2 else 0.88)

        try:
            while spent < max_spent and oracle.remaining() > 0:
                probs_c = get_marginal_c()
                best_c = probs_c.index(max(probs_c))
                conf = probs_c[best_c]
                
                if conf >= conf_threshold:
                    break
                
                rem = oracle.remaining()
                # Strategy selection
                if spent == 0:
                    update_ask(oracle.ask(qid, "fast"), "fast")
                    spent += 1
                elif conf < 0.3 and diff >= 2 and rem >= 3:
                    update_ask(oracle.ask(qid, "careful"), "careful")
                    spent += 3
                elif conf < 0.5 and rem >= 1:
                    update_ask(oracle.ask(qid, "fast"), "fast")
                    spent += 1
                elif rem >= 1:
                    update_verify(best_c, oracle.verify(qid, best_c))
                    spent += 1
                else:
                    break
            
            final_probs = get_marginal_c()
            results[qid] = final_probs.index(max(final_probs))
        except Exception:
            final_probs = get_marginal_c()
            results[qid] = final_probs.index(max(final_probs))

    # Ensure all questions are answered
    final_answers = {}
    for q in questions:
        final_answers[q["id"]] = results.get(q["id"], 0)
    return final_answers
