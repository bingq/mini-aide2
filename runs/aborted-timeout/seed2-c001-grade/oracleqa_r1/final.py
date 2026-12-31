import math

def answer_all(questions, oracle):
    num_questions = len(questions)
    # Joint probabilities for (correct_answer, distractor)
    # pairs[qid][c][d] where c is correct, d is distractor, c != d
    pairs = {}
    for q in questions:
        qid = q["id"]
        # 10 choices for c, 9 choices for d = 90 pairs
        p_initial = 1.0 / 90.0
        pairs[qid] = [[p_initial if c != d else 0.0 for d in range(10)] for c in range(10)]
    
    diffs = {q["id"]: q["difficulty"] for q in questions}
    
    # P(correct) for ask(mode)
    p_ask_corr = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    p_v_true_corr = 0.85
    p_v_true_wrong = 0.3

    def update_ask(qid, obs_ans, mode):
        d_lvl = diffs[qid]
        p_c = p_ask_corr[mode][d_lvl]
        p_w = 1.0 - p_c
        
        new_total = 0.0
        for c in range(10):
            for d in range(10):
                if c == d: continue
                # A wrong answer is the distractor with prob 0.6, else random (1/9)
                if obs_ans == c:
                    likelihood = p_c + p_w * (0.4 / 9.0) # Can be correct OR random wrong
                elif obs_ans == d:
                    likelihood = p_w * (0.6 + 0.4 / 9.0)
                else:
                    likelihood = p_w * (0.4 / 9.0)
                
                pairs[qid][c][d] *= likelihood
                new_total += pairs[qid][c][d]
        
        if new_total > 0:
            for c in range(10):
                for d in range(10):
                    pairs[qid][c][d] /= new_total

    def update_verify(qid, v_ans, result):
        p_true_if_c = p_v_true_corr if result else (1.0 - p_v_true_corr)
        p_true_if_w = p_v_true_wrong if result else (1.0 - p_v_true_wrong)
        
        new_total = 0.0
        for c in range(10):
            likelihood = p_true_if_c if c == v_ans else p_true_if_w
            for d in range(10):
                if c == d: continue
                pairs[qid][c][d] *= likelihood
                new_total += pairs[qid][c][d]
        
        if new_total > 0:
            for c in range(10):
                for d in range(10):
                    pairs[qid][c][d] /= new_total

    def get_stats(qid):
        c_probs = [sum(pairs[qid][c]) for c in range(10)]
        best_c = c_probs.index(max(c_probs))
        conf = c_probs[best_c]
        entropy = -sum(p * math.log2(p + 1e-12) for p in c_probs)
        return best_c, conf, entropy

    # Initial pass: Ask every question once using "fast"
    for q in questions:
        qid = q["id"]
        if oracle.remaining() >= 1:
            try:
                ans = oracle.ask(qid, "fast")
                update_ask(qid, ans, "fast")
            except: break

    # Refinement pass: Prioritize questions with high entropy
    while oracle.remaining() >= 1:
        q_stats = []
        for q in questions:
            qid = q["id"]
            best_ans, conf, ent = get_stats(qid)
            q_stats.append((qid, best_ans, conf, ent))
        
        # Sort by entropy descending to target most uncertain questions
        q_stats.sort(key=lambda x: x[3], reverse=True)
        target_qid, target_ans, target_conf, target_ent = q_stats[0]
        
        if target_ent < 1e-6: # Effectively certain
            break
            
        try:
            # Verify is extremely efficient (cost 1) if we have a likely candidate
            if target_conf > 0.25:
                res = oracle.verify(target_qid, target_ans)
                update_verify(target_qid, target_ans, res)
            else:
                # Multiple "fast" calls are generally more cost-effective than "careful"
                ans = oracle.ask(target_qid, "fast")
                update_ask(target_qid, ans, "fast")
        except:
            break

    return {q["id"]: get_stats(q["id"])[0] for q in questions}
