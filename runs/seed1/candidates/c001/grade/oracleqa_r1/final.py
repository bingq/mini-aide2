import numpy as np

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    num_questions = len(questions)
    # Joint probability of (correct_answer, distractor)
    # Since C != D, we have 10 * 9 = 90 possible states
    states = []
    for c in range(10):
        for d in range(10):
            if c != d:
                states.append((c, d))
    
    # Initialize priors for each question
    probs = {q['id']: np.ones(len(states)) / len(states) for q in questions}
    q_map = {q['id']: q for q in questions}
    
    # Oracle parameters
    # P(ans | C, D, diff, mode)
    p_correct = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }

    def update_ask(qid, mode, obs_ans):
        diff = q_map[qid]['difficulty']
        pc = p_correct[mode][diff]
        new_p = np.zeros(len(states))
        for idx, (c, d) in enumerate(states):
            # P(obs | C, D) = P(obs|correct)*P(correct) + P(obs|wrong)*P(wrong)
            # P(obs|wrong) = 0.6 if obs==D else 0.4 * (1/10)
            p_obs_given_c = 1.0 if obs_ans == c else 0.0
            p_obs_given_d = 0.6 + 0.04 if obs_ans == d else 0.04
            if obs_ans != c and obs_ans != d:
                p_obs_given_wrong = 0.04
            elif obs_ans == d:
                p_obs_given_wrong = 0.64
            else: # obs_ans == c
                p_obs_given_wrong = 0.04
            
            likelihood = pc * p_obs_given_c + (1 - pc) * p_obs_given_wrong
            new_p[idx] = probs[qid][idx] * likelihood
        
        sum_p = np.sum(new_p)
        if sum_p > 0:
            probs[qid] = new_p / sum_p

    def update_verify(qid, ans, obs_bool):
        # P(True | correct) = 0.85, P(True | wrong) = 0.3
        new_p = np.zeros(len(states))
        for idx, (c, d) in enumerate(states):
            is_correct = (ans == c)
            if obs_bool:
                likelihood = 0.85 if is_correct else 0.3
            else:
                likelihood = 0.15 if is_correct else 0.7
            new_p[idx] = probs[qid][idx] * likelihood
        
        sum_p = np.sum(new_p)
        if sum_p > 0:
            probs[qid] = new_p / sum_p

    def get_best(qid):
        # Marginalize over D to find best C
        c_probs = np.zeros(10)
        for idx, (c, d) in enumerate(states):
            c_probs[c] += probs[qid][idx]
        return np.argmax(c_probs), np.max(c_probs)

    # Initial pass: one fast ask for every question
    for q in questions:
        if oracle.remaining() >= 1:
            res = oracle.ask(q['id'], "fast")
            update_ask(q['id'], "fast", res)

    # Iterative refinement
    while oracle.remaining() >= 1:
        # Pick question with lowest confidence
        best_q = None
        min_conf = 1.1
        for q in questions:
            _, conf = get_best(q['id'])
            if conf < min_conf:
                min_conf = conf
                best_q = q['id']
        
        if min_conf > 0.98: # Sufficiently confident
            break
            
        best_ans, conf = get_best(best_q)
        
        # Heuristic: if confidence is very low, ask. If medium, verify.
        if conf < 0.45 and oracle.remaining() >= 1:
            res = oracle.ask(best_q, "fast")
            update_ask(best_q, "fast", res)
        elif oracle.remaining() >= 1:
            res = oracle.verify(best_q, best_ans)
            update_verify(best_q, best_ans, res)
        else:
            break

    results = {}
    for q in questions:
        ans, _ = get_best(q['id'])
        results[q['id']] = int(ans)
    
    return results
