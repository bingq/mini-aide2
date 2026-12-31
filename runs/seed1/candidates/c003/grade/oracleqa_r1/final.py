import numpy as np

def answer_all(questions, oracle):
    num_questions = len(questions)
    budget = oracle.remaining()
    
    # Probabilities based on difficulty (1, 2, 3)
    # P(correct | mode, diff)
    p_correct_fast = {1: 0.75, 2: 0.5, 3: 0.3}
    p_correct_careful = {1: 0.9, 2: 0.7, 3: 0.5}
    
    # P(verify=True | is_correct)
    p_v_true_if_c = 0.85
    p_v_true_if_not_c = 0.3
    
    # Joint distribution P(C=i, D=j)
    # C: correct answer, D: fixed distractor
    # i, j in 0..9, i != j
    probs = {}
    for q in questions:
        qid = q['id']
        p = np.ones((10, 10)) / 90.0
        np.fill_diagonal(p, 0)
        probs[qid] = p

    def get_marginal_c(p):
        return np.sum(p, axis=1)

    def update_ask(p, diff, mode, result):
        p_c = p_correct_fast[diff] if mode == "fast" else p_correct_careful[diff]
        p_w = 1.0 - p_c
        
        new_p = np.zeros((10, 10))
        for i in range(10): # Possible C
            for j in range(10): # Possible D
                if i == j: continue
                
                if result == i:
                    likelihood = p_c
                elif result == j:
                    likelihood = p_w * 0.6
                else:
                    likelihood = p_w * 0.4 / 8.0
                
                new_p[i, j] = p[i, j] * likelihood
        
        total = np.sum(new_p)
        return new_p / total if total > 0 else p

    def update_verify(p, answer, result):
        new_p = np.zeros((10, 10))
        for i in range(10):
            for j in range(10):
                if i == j: continue
                
                if i == answer:
                    likelihood = p_v_true_if_c if result else (1.0 - p_v_true_if_c)
                else:
                    likelihood = p_v_true_if_not_c if result else (1.0 - p_v_true_if_not_c)
                
                new_p[i, j] = p[i, j] * likelihood
        
        total = np.sum(new_p)
        return new_p / total if total > 0 else p

    # Strategy: Iteratively spend budget on the most uncertain questions
    while oracle.remaining() >= 1:
        # Sort questions by current max confidence in C
        q_stats = []
        for q in questions:
            qid = q['id']
            m_c = get_marginal_c(probs[qid])
            max_p = np.max(m_c)
            q_stats.append((max_p, qid, q['difficulty']))
        
        q_stats.sort() # Lowest confidence first
        
        # Pick the question with the lowest confidence
        best_q = None
        for max_p, qid, diff in q_stats:
            if max_p < 0.98: # Threshold to stop refining
                best_q = (max_p, qid, diff)
                break
        
        if not best_q:
            break
            
        max_p, qid, diff = best_q
        rem = oracle.remaining()
        
        # Decision logic for action
        if max_p < 0.4:
            # Very uncertain: use ask
            mode = "careful" if (diff >= 2 and rem > num_questions * 2) else "fast"
            if rem < (3 if mode == "careful" else 1):
                break
            res = oracle.ask(qid, mode)
            probs[qid] = update_ask(probs[qid], diff, mode, res)
        elif max_p < 0.85:
            # Moderately certain: verify the best candidate
            m_c = get_marginal_c(probs[qid])
            best_ans = int(np.argmax(m_c))
            res = oracle.verify(qid, best_ans)
            probs[qid] = update_verify(probs[qid], best_ans, res)
        else:
            # High confidence: verify to be sure
            m_c = get_marginal_c(probs[qid])
            best_ans = int(np.argmax(m_c))
            res = oracle.verify(qid, best_ans)
            probs[qid] = update_verify(probs[qid], best_ans, res)

    # Final answers
    results = {}
    for q in questions:
        qid = q['id']
        m_c = get_marginal_c(probs[qid])
        results[qid] = int(np.argmax(m_c))
        
    return results
