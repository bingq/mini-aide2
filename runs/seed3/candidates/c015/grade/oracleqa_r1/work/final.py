import collections

def answer_all(questions, oracle):
    results = {}
    
    # Probabilities based on difficulty
    P_CORRECT_FAST = {1: 0.75, 2: 0.5, 3: 0.3}
    P_CORRECT_CAREFUL = {1: 0.9, 2: 0.7, 3: 0.5}
    
    # Verification: P(True|Correct) = 0.85, P(True|Wrong) = 0.3
    P_V_CORR = 0.85
    P_V_WRONG = 0.30

    num_questions = len(questions)
    
    for i, q in enumerate(questions):
        qid = q["id"]
        diff = q["difficulty"]
        
        # State: (correct_answer, distractor) where c != d
        states = []
        for c in range(10):
            for d in range(10):
                if c != d:
                    states.append({'c': c, 'd': d, 'p': 1.0/90.0})
        
        def get_marginal_c(current_states):
            marg = [0.0] * 10
            for s in current_states:
                marg[s['c']] += s['p']
            return marg

        local_spent = 0
        # Dynamic budget: calculate remaining average budget per question
        remaining_q = num_questions - i
        avg_remaining = oracle.remaining() / remaining_q if remaining_q > 0 else 0
        
        # Heuristic local limit based on difficulty and available resources
        if diff == 1:
            max_local = min(4, oracle.remaining())
        elif diff == 2:
            max_local = min(6, int(avg_remaining * 1.2))
        else:
            max_local = min(8, int(avg_remaining * 1.5))
        
        # Ensure we always have at least 1 unit if possible
        max_local = max(max_local, 1 if oracle.remaining() > 0 else 0)

        while local_spent < max_local and oracle.remaining() > 0:
            marg_c = get_marginal_c(states)
            best_ans = marg_c.index(max(marg_c))
            confidence = marg_c[best_ans]
            
            # Thresholds: easier questions need less confidence to move on
            threshold = 0.96 if diff == 1 else 0.92
            if confidence > threshold:
                break
            
            try:
                # Strategy selection
                # Use 'careful' for diff 3 if we have budget and no info yet
                if diff == 3 and local_spent == 0 and oracle.remaining() >= 3:
                    mode = "careful"
                    cost = 3
                    ans = oracle.ask(qid, mode)
                    p_corr = P_CORRECT_CAREFUL[diff]
                elif confidence < 0.6 and local_spent < max_local:
                    mode = "fast"
                    cost = 1
                    ans = oracle.ask(qid, mode)
                    p_corr = P_CORRECT_FAST[diff]
                else:
                    # Verify
                    cost = 1
                    v = oracle.verify(qid, best_ans)
                    for s in states:
                        if s['c'] == best_ans:
                            likelihood = P_V_CORR if v else (1 - P_V_CORR)
                        else:
                            likelihood = P_V_WRONG if v else (1 - P_V_WRONG)
                        s['p'] *= likelihood
                    local_spent += cost
                    ans = None # Skip the 'ask' update logic

                if ans is not None:
                    local_spent += cost
                    for s in states:
                        if s['c'] == ans:
                            likelihood = p_corr + (1 - p_corr) * (0.4 / 9.0)
                        elif s['d'] == ans:
                            likelihood = (1 - p_corr) * (0.6 + 0.4 / 9.0)
                        else:
                            likelihood = (1 - p_corr) * (0.4 / 9.0)
                        s['p'] *= likelihood
                
                # Normalize
                total_p = sum(s['p'] for s in states)
                if total_p > 0:
                    inv_total = 1.0 / total_p
                    for s in states: s['p'] *= inv_total
                else:
                    for s in states: s['p'] = 1.0/90.0
                    
            except Exception:
                break
        
        final_marg = get_marginal_c(states)
        results[qid] = final_marg.index(max(final_marg))
        
    return results
