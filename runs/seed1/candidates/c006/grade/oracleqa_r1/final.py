import numpy as np

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    num_questions = len(questions)
    total_budget = num_questions * 5
    
    # Probabilities for ask(mode)
    # P(correct | difficulty)
    p_correct_fast = {1: 0.75, 2: 0.5, 3: 0.3}
    p_correct_careful = {1: 0.9, 2: 0.7, 3: 0.5}
    
    # Probabilities for verify(answer)
    p_v_true_given_correct = 0.85
    p_v_true_given_wrong = 0.30

    # Initialize beliefs: P(Answer=i, Distractor=j) for i, j in 0..9, i != j
    # There are 10 * 9 = 90 possible states per question.
    beliefs = {}
    for q in questions:
        qid = q['id']
        # Uniform prior over 90 states
        b = np.ones((10, 10))
        np.fill_diagonal(b, 0)
        b /= b.sum()
        beliefs[qid] = b

    def update_ask(qid, difficulty, mode, observed_ans):
        b = beliefs[qid]
        p_c = p_correct_fast[difficulty] if mode == "fast" else p_correct_careful[difficulty]
        p_w = 1.0 - p_c
        
        new_b = np.zeros((10, 10))
        for i in range(10): # True answer
            for j in range(10): # Distractor
                if i == j: continue
                
                # Likelihood P(obs | i, j)
                if observed_ans == i:
                    likelihood = p_c
                elif observed_ans == j:
                    # Wrong and it's the distractor: 0.6 + 0.4 * (1/9)
                    likelihood = p_w * (0.6 + 0.4 / 9.0)
                else:
                    # Wrong and it's a random other: 0.4 * (1/9)
                    likelihood = p_w * (0.4 / 9.0)
                
                new_b[i, j] = b[i, j] * likelihood
        
        sum_b = new_b.sum()
        if sum_b > 0:
            beliefs[qid] = new_b / sum_b

    def update_verify(qid, tested_ans, result):
        b = beliefs[qid]
        new_b = np.zeros((10, 10))
        for i in range(10):
            for j in range(10):
                if i == j: continue
                
                if result: # Oracle said True
                    likelihood = p_v_true_given_correct if i == tested_ans else p_v_true_given_wrong
                else: # Oracle said False
                    likelihood = (1 - p_v_true_given_correct) if i == tested_ans else (1 - p_v_true_given_wrong)
                
                new_b[i, j] = b[i, j] * likelihood
        
        sum_b = new_b.sum()
        if sum_b > 0:
            beliefs[qid] = new_b / sum_b

    def get_best_ans(qid):
        # Marginalize over distractor j
        marginal = beliefs[qid].sum(axis=1)
        return int(np.argmax(marginal)), float(np.max(marginal))

    # Phase 1: Initial sampling (Cost 2 per question)
    for q in questions:
        qid = q['id']
        try:
            ans = oracle.ask(qid, "fast")
            update_ask(qid, q['difficulty'], "fast", ans)
            
            best_ans, _ = get_best_ans(qid)
            res = oracle.verify(qid, best_ans)
            update_verify(qid, best_ans, res)
        except:
            break

    # Phase 2: Dynamic refinement
    # Spend remaining budget on questions with lowest confidence
    while oracle.remaining() >= 1:
        # Sort questions by current confidence (max marginal probability)
        q_stats = []
        for q in questions:
            best_ans, conf = get_best_ans(q['id'])
            q_stats.append((conf, q['id'], q['difficulty'], best_ans))
        
        q_stats.sort() # Lowest confidence first
        
        target_q = q_stats[0]
        conf, qid, diff, best_ans = target_q
        
        if conf > 0.98 and oracle.remaining() > num_questions:
             # If even the least confident is very high, we might be done
             pass 

        try:
            # Heuristic: if very uncertain, ask. If somewhat certain, verify.
            if conf < 0.4 and oracle.remaining() >= 1:
                ans = oracle.ask(qid, "fast")
                update_ask(qid, diff, "fast", ans)
            elif oracle.remaining() >= 1:
                res = oracle.verify(qid, best_ans)
                update_verify(qid, best_ans, res)
            else:
                break
        except:
            break

    results = {}
    for q in questions:
        ans, _ = get_best_ans(q['id'])
        results[q['id']] = ans
        
    return results
