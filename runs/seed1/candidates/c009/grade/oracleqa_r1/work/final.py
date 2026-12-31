import numpy as np

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    num_questions = len(questions)
    budget_per_q = 5
    total_budget = num_questions * budget_per_q
    
    # Probabilities for ask(mode)
    # P(correct)
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    # P(verify=True | correct) = 0.85
    # P(verify=True | wrong) = 0.30
    
    # State: joint distribution P(C, D) where C is correct answer, D is distractor
    # C in 0-9, D in 0-9, C != D. Total 10 * 9 = 90 states.
    states = []
    for c in range(10):
        for d in range(10):
            if c != d:
                states.append((c, d))
    
    # Initialize priors
    probs = {q['id']: np.ones(len(states)) / len(states) for q in questions}
    q_map = {q['id']: q for q in questions}
    results = {}

    def update_ask(qid, mode, obs):
        diff = q_map[qid]['difficulty']
        p_c = P_CORRECT[mode][diff]
        new_p = np.zeros(len(states))
        for i, (c, d) in enumerate(states):
            if obs == c:
                prob_obs = p_c
            elif obs == d:
                # Wrong answer is distractor with 0.6, else random (0.4 * 1/9)
                prob_obs = (1 - p_c) * (0.6 + 0.4 * (1/9))
            else:
                # Wrong answer is random (0.4 * 1/9)
                prob_obs = (1 - p_c) * (0.4 * (1/9))
            new_p[i] = probs[qid][i] * prob_obs
        
        sum_p = np.sum(new_p)
        if sum_p > 0:
            probs[qid] = new_p / sum_p

    def update_verify(qid, answer, obs_bool):
        new_p = np.zeros(len(states))
        for i, (c, d) in enumerate(states):
            if obs_bool: # Oracle said True
                prob_obs = 0.85 if c == answer else 0.30
            else: # Oracle said False
                prob_obs = 0.15 if c == answer else 0.70
            new_p[i] = probs[qid][i] * prob_obs
        
        sum_p = np.sum(new_p)
        if sum_p > 0:
            probs[qid] = new_p / sum_p

    def get_marginal_c(qid):
        m = np.zeros(10)
        for i, (c, d) in enumerate(states):
            m[c] += probs[qid][i]
        return m

    # Initial pass: 1 fast ask + 1 verify per question (Cost 2 per q)
    for q in questions:
        qid = q['id']
        if oracle.remaining() >= 1:
            ans = oracle.ask(qid, "fast")
            update_ask(qid, "fast", ans)
        
        if oracle.remaining() >= 1:
            m = get_marginal_c(qid)
            best_guess = int(np.argmax(m))
            v = oracle.verify(qid, best_guess)
            update_verify(qid, best_guess, v)

    # Dynamic allocation: spend remaining budget on lowest confidence questions
    while oracle.remaining() >= 1:
        # Find qid with lowest max marginal probability
        best_q = None
        min_conf = 1.1
        
        for q in questions:
            qid = q['id']
            m = get_marginal_c(qid)
            conf = np.max(m)
            if conf < min_conf:
                min_conf = conf
                best_q = qid
        
        if not best_q:
            break
            
        # Decision: If very uncertain and enough budget, do careful (3).
        # Otherwise, verify (1) or fast (1).
        m = get_marginal_c(best_q)
        best_guess = int(np.argmax(m))
        
        rem = oracle.remaining()
        if rem >= 3 and min_conf < 0.4:
            ans = oracle.ask(best_q, "careful")
            update_ask(best_q, "careful", ans)
        elif rem >= 1:
            # If we have a strong candidate, verify it. Otherwise, ask fast.
            if min_conf > 0.5:
                v = oracle.verify(best_q, best_guess)
                update_verify(best_q, best_guess, v)
            else:
                ans = oracle.ask(best_q, "fast")
                update_ask(best_q, "fast", ans)
        else:
            break

    # Final answers
    final_answers = {}
    for q in questions:
        qid = q['id']
        m = get_marginal_c(qid)
        final_answers[qid] = int(np.argmax(m))
        
    return final_answers
