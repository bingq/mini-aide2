import collections

def answer_all(questions, oracle):
    # P(correct | mode, diff)
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    # Initialize joint beliefs P(C=i, D=j) for i != j
    # There are 10*9 = 90 possible pairs.
    beliefs = {}
    for q in questions:
        qid = q["id"]
        # matrix[c][d]
        matrix = [[1.0/90.0 if c != d else 0.0 for d in range(10)] for c in range(10)]
        beliefs[qid] = matrix

    difficulties = {q["id"]: q["difficulty"] for q in questions}
    q_ids = [q["id"] for q in questions]

    def update_ask(qid, obs_val, mode):
        diff = difficulties[qid]
        p_c = P_CORRECT[mode][diff]
        p_w = 1.0 - p_c
        
        prob_distractor = 0.6
        prob_random = 0.4 / 9.0
        
        new_matrix = [[0.0 for _ in range(10)] for _ in range(10)]
        total = 0.0
        current_matrix = beliefs[qid]
        for c in range(10):
            for d in range(10):
                if c == d: continue
                
                if obs_val == c:
                    likelihood = p_c
                elif obs_val == d:
                    likelihood = p_w * (prob_distractor + prob_random)
                else:
                    likelihood = p_w * prob_random
                
                new_val = current_matrix[c][d] * likelihood
                new_matrix[c][d] = new_val
                total += new_val
        
        if total > 0:
            for c in range(10):
                for d in range(10):
                    new_matrix[c][d] /= total
            beliefs[qid] = new_matrix

    def update_verify(qid, verify_ans, result):
        # P(V=True | C) = 0.85 if verify_ans == C else 0.30
        p_v_if_c = 0.85
        p_v_if_w = 0.30
        
        new_matrix = [[0.0 for _ in range(10)] for _ in range(10)]
        total = 0.0
        current_matrix = beliefs[qid]
        for c in range(10):
            for d in range(10):
                if c == d: continue
                
                if verify_ans == c:
                    likelihood = p_v_if_c if result else (1.0 - p_v_if_c)
                else:
                    likelihood = p_v_if_w if result else (1.0 - p_v_if_w)
                
                new_val = current_matrix[c][d] * likelihood
                new_matrix[c][d] = new_val
                total += new_val
        
        if total > 0:
            for c in range(10):
                for d in range(10):
                    new_matrix[c][d] /= total
            beliefs[qid] = new_matrix

    def get_marginal_c(qid):
        marginal = [0.0] * 10
        matrix = beliefs[qid]
        for c in range(10):
            marginal[c] = sum(matrix[c])
        return marginal

    # Phase 1: Initial Scan
    # Use fast for diff 1 and 2, careful for diff 3 to get a better baseline
    for qid in q_ids:
        if oracle.remaining() < 3: break
        try:
            diff = difficulties[qid]
            mode = "fast" # Default to fast to conserve budget for refinement
            ans = oracle.ask(qid, mode)
            update_ask(qid, ans, mode)
        except: break

    # Phase 2: Strategic refinement
    while oracle.remaining() >= 1:
        best_qid = None
        best_score = -1.0
        
        for qid in q_ids:
            marginal = get_marginal_c(qid)
            conf = max(marginal)
            if conf >= 0.98: continue
            
            # Priority: focus on questions where we can gain the most confidence
            # Adjust score by difficulty: easier questions are prioritized for "finishing"
            score = (1.0 - conf) * (4 - difficulties[qid])
            if score > best_score:
                best_score = score
                best_qid = qid
        
        if not best_qid:
            break
            
        try:
            rem = oracle.remaining()
            marginal = get_marginal_c(best_qid)
            conf = max(marginal)
            best_ans = marginal.index(conf)
            diff = difficulties[best_qid]
            
            # Decision logic:
            # 1. If we have a strong candidate, verify is the most cost-effective way to boost confidence.
            # 2. If we are very uncertain and have budget, use 'careful' to get high-quality info.
            # 3. Otherwise, use 'fast'.
            if conf > 0.40 and rem >= 1:
                res = oracle.verify(best_qid, best_ans)
                update_verify(best_qid, best_ans, res)
            elif rem >= 3 and (conf < 0.25 or diff == 3):
                ans = oracle.ask(best_qid, "careful")
                update_ask(best_qid, ans, "careful")
            elif rem >= 1:
                ans = oracle.ask(best_qid, "fast")
                update_ask(best_qid, ans, "fast")
            else:
                break
        except:
            break

    final_answers = {}
    for qid in q_ids:
        marginal = get_marginal_c(qid)
        final_answers[qid] = marginal.index(max(marginal))
        
    return final_answers
