import math

def answer_all(questions, oracle):
    """
    Bayesian agent modeling joint probability of (Correct Answer, Distractor).
    Optimized for Difficulty 3 performance and cost-effective verification.
    """
    results = {}
    total_questions = len(questions)
    
    # Oracle Probabilities
    p_ask_configs = {
        1: {"fast": 0.75, "careful": 0.9},
        2: {"fast": 0.5, "careful": 0.7},
        3: {"fast": 0.3, "careful": 0.5}
    }
    P_V_T_C = 0.85
    P_V_T_W = 0.3

    # Sort questions by difficulty: D1, then D2, then D3
    sorted_qs = sorted(questions, key=lambda x: x["difficulty"])
    
    for idx, q in enumerate(sorted_qs):
        qid = q["id"]
        diff = q["difficulty"]
        
        # Joint distribution: (correct_answer, distractor)
        # 10 possible correct answers, 9 possible distractors for each.
        states = []
        for c in range(10):
            for d in range(10):
                if c == d: continue
                states.append({'c': c, 'd': d, 'p': 1.0 / 90.0})
        
        spent_on_q = 0
        remaining_qs = total_questions - idx
        avg_budget_left = oracle.remaining() / remaining_qs if remaining_qs > 0 else 0
        
        # Budget limits: Save for D3
        limit = {1: 3, 2: 5, 3: 8}[diff]
        if avg_budget_left > 6: limit += 1
        if avg_budget_left < 3 and diff > 1: limit -= 1

        try:
            while spent_on_q < limit and oracle.remaining() > 0:
                # Calculate marginal probability for each answer
                marginals = [0.0] * 10
                for s in states:
                    marginals[s['c']] += s['p']
                
                best_p = max(marginals)
                best_idx = marginals.index(best_p)
                
                # Stopping thresholds
                threshold = 0.95 if diff == 1 else (0.88 if diff == 2 else 0.82)
                if best_p >= threshold:
                    break

                # Action Selection
                # Verify is extremely efficient once a candidate is identified (>0.4)
                if best_p > 0.4:
                    res = oracle.verify(qid, best_idx)
                    spent_on_q += 1
                    for s in states:
                        if s['c'] == best_idx:
                            likelihood = P_V_T_C if res else (1 - P_V_T_C)
                        else:
                            likelihood = P_V_T_W if res else (1 - P_V_T_W)
                        s['p'] *= likelihood
                else:
                    # Use careful for D3 if we have budget and no clear candidate
                    mode = "careful" if (diff == 3 and spent_on_q == 0 and avg_budget_left > 5.0) else "fast"
                    cost = 3 if mode == "careful" else 1
                    
                    if oracle.remaining() < cost:
                        if cost == 3 and oracle.remaining() >= 1:
                            mode, cost = "fast", 1
                        else:
                            break
                    
                    ans = oracle.ask(qid, mode)
                    spent_on_q += cost
                    
                    p_corr = p_ask_configs[diff][mode]
                    p_wrong = 1.0 - p_corr
                    # P(ans | c, d) = p_corr if ans==c
                    # If ans != c: 0.6 if ans==d, else 0.4/8
                    for s in states:
                        if ans == s['c']:
                            likelihood = p_corr
                        elif ans == s['d']:
                            likelihood = p_wrong * 0.6
                        else:
                            likelihood = p_wrong * 0.4 / 8.0
                        s['p'] *= likelihood
                
                # Normalize
                total_p = sum(s['p'] for s in states)
                if total_p > 0:
                    for s in states: s['p'] /= total_p
                else:
                    for s in states: s['p'] = 1.0 / 90.0

            final_marginals = [0.0] * 10
            for s in states:
                final_marginals[s['c']] += s['p']
            results[qid] = final_marginals.index(max(final_marginals))
            
        except Exception:
            final_marginals = [0.0] * 10
            for s in states: final_marginals[s['c']] += s['p']
            results[qid] = final_marginals.index(max(final_marginals))
            break

    # Ensure all questions have an answer
    for q in questions:
        if q["id"] not in results:
            results[q["id"]] = 0
            
    return results
