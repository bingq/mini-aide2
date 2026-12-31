import collections

def answer_all(questions, oracle):
    results = {}
    
    # Oracle noise profiles
    # Fast: {1: 0.75, 2: 0.5, 3: 0.3}, Careful: {1: 0.9, 2: 0.7, 3: 0.5}
    p_correct = {
        1: {"fast": 0.75, "careful": 0.9},
        2: {"fast": 0.5, "careful": 0.7},
        3: {"fast": 0.3, "careful": 0.5}
    }
    P_V_T_GIVEN_C = 0.85
    P_V_T_GIVEN_W = 0.3

    # Precompute (C, D) pairs where C is correct, D is distractor (C != D)
    pairs = [(c, d) for c in range(10) for d in range(10) if c != d]

    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        
        # Joint distribution P(C=c, D=d). Initial prior is uniform 1/90.
        joint_probs = {pair: 1.0 / 90.0 for pair in pairs}

        def normalize():
            total = sum(joint_probs.values())
            if total > 0:
                for p in joint_probs:
                    joint_probs[p] /= total

        def update_ask(ans, mode):
            pc = p_correct[diff][mode]
            pw = 1.0 - pc
            # A wrong answer is the distractor with 60% prob, or random (1/9 of 40%)
            p_dist = pw * (0.6 + 0.4 / 9.0)
            p_rand = pw * (0.4 / 9.0)
            
            for (c, d) in pairs:
                if ans == c:
                    likelihood = pc
                elif ans == d:
                    likelihood = p_dist
                else:
                    likelihood = p_rand
                joint_probs[(c, d)] *= likelihood
            normalize()

        def update_verify(ans, result):
            for (c, d) in pairs:
                if ans == c:
                    likelihood = P_V_T_GIVEN_C if result else (1 - P_V_T_GIVEN_C)
                else:
                    likelihood = P_V_T_GIVEN_W if result else (1 - P_V_T_GIVEN_W)
                joint_probs[(c, d)] *= likelihood
            normalize()

        def get_best():
            c_probs = collections.defaultdict(float)
            for (c, d), prob in joint_probs.items():
                c_probs[c] += prob
            best_c = max(c_probs, key=c_probs.get)
            return best_c, c_probs[best_c]

        try:
            spent = 0
            # Heuristic: limit per-question spending based on difficulty
            # Average budget is 5. We use more for hard, less for easy.
            limit = {1: 3, 2: 5, 3: 7}[diff]
            
            while spent < limit and oracle.remaining() > 0:
                best_c, confidence = get_best()
                if confidence > 0.98:
                    break
                
                # Decision logic: 
                # 1. Verify if we have a strong candidate (cost 1).
                # 2. Use careful ask for hard questions if it's the first move (cost 3).
                # 3. Otherwise, use fast ask (cost 1).
                if confidence > 0.4 and oracle.remaining() >= 1:
                    res = oracle.verify(qid, best_c)
                    update_verify(best_c, res)
                    spent += 1
                elif diff >= 2 and spent == 0 and oracle.remaining() >= 3:
                    ans = oracle.ask(qid, "careful")
                    update_ask(ans, "careful")
                    spent += 3
                elif oracle.remaining() >= 1:
                    ans = oracle.ask(qid, "fast")
                    update_ask(ans, "fast")
                    spent += 1
                else:
                    break

            results[qid] = get_best()[0]

        except Exception:
            # Fallback for BudgetError or unexpected issues
            if qid not in results:
                try:
                    results[qid] = get_best()[0]
                except:
                    results[qid] = 0
            continue

    return results
