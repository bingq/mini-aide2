import numpy as np

def answer_all(questions, oracle):
    results = {}
    n_questions = len(questions)
    total_budget = n_questions * 5
    
    # Probabilities based on difficulty
    # P(correct | mode, diff)
    p_correct_map = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    # State: Joint probability P(C=i, D=j) where i is correct, j is distractor, i != j
    # There are 10 * 9 = 90 possible states.
    states = []
    for i in range(10):
        for j in range(10):
            if i != j:
                states.append((i, j))
    
    beliefs = {}
    for q in questions:
        qid = q['id']
        # Initial prior: uniform over all 90 valid (C, D) pairs
        beliefs[qid] = np.full(len(states), 1.0 / len(states))

    def update_ask(qid, mode, obs_a, diff):
        p_c = p_correct_map[mode][diff]
        new_belief = beliefs[qid].copy()
        for idx, (c, d) in enumerate(states):
            # P(obs_a | C=c, D=d)
            if obs_a == c:
                # Correct answer case
                prob = p_c + (1 - p_c) * (0.4 * 0.1)
            elif obs_a == d:
                # Distractor case
                prob = (1 - p_c) * (0.6 + 0.4 * 0.1)
            else:
                # Random other case
                prob = (1 - p_c) * (0.4 * 0.1)
            new_belief[idx] *= prob
        
        total = np.sum(new_belief)
        if total > 0:
            beliefs[qid] = new_belief / total

    def update_verify(qid, answer, obs_v):
        # P(V=True | C=answer) = 0.85, P(V=True | C!=answer) = 0.3
        new_belief = beliefs[qid].copy()
        for idx, (c, d) in enumerate(states):
            if obs_v: # Oracle said True
                prob = 0.85 if c == answer else 0.3
            else: # Oracle said False
                prob = 0.15 if c == answer else 0.7
            new_belief[idx] *= prob
            
        total = np.sum(new_belief)
        if total > 0:
            beliefs[qid] = new_belief / total

    def get_confidence(qid):
        # Marginal probability of the most likely correct answer C
        c_probs = np.zeros(10)
        for idx, (c, d) in enumerate(states):
            c_probs[c] += beliefs[qid][idx]
        return np.max(c_probs), np.argmax(c_probs)

    # Strategy: 
    # 1. Initial pass: Ask "fast" for every question to get a baseline.
    for q in questions:
        if oracle.remaining() >= 1:
            ans = oracle.ask(q['id'], "fast")
            update_ask(q['id'], "fast", ans, q['difficulty'])

    # 2. Iterative refinement: Target questions with lowest confidence
    while oracle.remaining() >= 1:
        # Sort questions by current confidence
        q_confs = []
        for q in questions:
            conf, best_c = get_confidence(q['id'])
            q_confs.append((conf, best_c, q))
        
        q_confs.sort(key=lambda x: x[0])
        
        # Pick the least confident question
        conf, best_c, q = q_confs[0]
        if conf > 0.98: # Sufficiently confident
            break
            
        qid = q['id']
        diff = q['difficulty']
        
        # Decide action based on budget and difficulty
        rem = oracle.remaining()
        if rem >= 1:
            # If confidence is medium, verify the best guess; otherwise ask again
            if conf > 0.4:
                obs_v = oracle.verify(qid, int(best_c))
                update_verify(qid, int(best_c), obs_v)
            else:
                mode = "fast" # Fast is generally more cost-efficient for information gain
                ans = oracle.ask(qid, mode)
                update_ask(qid, mode, ans, diff)
        else:
            break

    # Final answers
    for q in questions:
        _, best_c = get_confidence(q['id'])
        results[q['id']] = int(best_c)
        
    return results
