import math

def answer_all(questions, oracle):
    # Constants based on oracle specification
    P_FAST = {1: 0.75, 2: 0.5, 3: 0.3}
    P_CAREFUL = {1: 0.9, 2: 0.7, 3: 0.5}
    P_V_CORRECT = 0.85
    P_V_WRONG = 0.3
    
    # State for each question: joint probability P(Correct=i, Distractor=j)
    # There are 10 choices, so 10*9 = 90 possible (i, j) pairs.
    states = {}
    for q in questions:
        # Initial uniform prior for (correct, distractor) pairs
        prior = {(i, j): 1.0 / 90.0 for i in range(10) for j in range(10) if i != j}
        states[q["id"]] = {"probs": prior, "difficulty": q["difficulty"]}

    def update_ask(qid, result, mode):
        diff = states[qid]["difficulty"]
        p = P_FAST[diff] if mode == "fast" else P_CAREFUL[diff]
        
        # Likelihood P(Result=R | C=i, D=j)
        # If R == i: p + (1-p) * (0.4 / 9)
        # If R == j: (1-p) * 0.6 + (1-p) * (0.4 / 9)
        # Else: (1-p) * (0.4 / 9)
        p_rand = (1 - p) * 0.4 / 9.0
        p_corr = p + p_rand
        p_dist = (1 - p) * 0.6 + p_rand
        
        new_probs = {}
        total = 0
        for (i, j), prob in states[qid]["probs"].items():
            if result == i:
                likelihood = p_corr
            elif result == j:
                likelihood = p_dist
            else:
                likelihood = p_rand
            
            new_val = prob * likelihood
            new_probs[(i, j)] = new_val
            total += new_val
        
        if total > 0:
            for k in new_probs:
                states[qid]["probs"][k] = new_probs[k] / total

    def update_verify(qid, answer, result):
        new_probs = {}
        total = 0
        for (i, j), prob in states[qid]["probs"].items():
            if result: # Oracle said True
                likelihood = P_V_CORRECT if i == answer else P_V_WRONG
            else: # Oracle said False
                likelihood = (1 - P_V_CORRECT) if i == answer else (1 - P_V_WRONG)
            
            new_val = prob * likelihood
            new_probs[(i, j)] = new_val
            total += new_val
            
        if total > 0:
            for k in new_probs:
                states[qid]["probs"][k] = new_probs[k] / total

    def get_best(qid):
        marginal = [0.0] * 10
        for (i, j), prob in states[qid]["probs"].items():
            marginal[i] += prob
        best_val = max(marginal)
        return marginal.index(best_val), best_val

    # Phase 1: Initial Fast Ask for all questions to establish a baseline
    for q in questions:
        try:
            if oracle.remaining() >= 1:
                res = oracle.ask(q["id"], "fast")
                update_ask(q["id"], res, "fast")
        except: break

    # Phase 2: Adaptive refinement
    # Prioritize questions with lowest confidence, weighting by difficulty
    while oracle.remaining() >= 1:
        target_qid = None
        min_score = 2.0
        for q in questions:
            _, conf = get_best(q["id"])
            # Heuristic: Prioritize harder questions and lower confidence.
            # Difficulty 3 (hardest) gets the lowest score offset.
            score = conf + (0.15 * (q["difficulty"] - 1))
            if score < min_score:
                min_score = score
                target_qid = q["id"]
        
        if not target_qid or min_score > 1.1:
            break
            
        try:
            best_ans, conf = get_best(target_qid)
            # If we have a reasonable lead, verify is a cost-effective confirmation.
            # Otherwise, use fast ask to gather more evidence.
            if conf > 0.4 and oracle.remaining() >= 1:
                res = oracle.verify(target_qid, best_ans)
                update_verify(target_qid, best_ans, res)
            elif oracle.remaining() >= 1:
                res = oracle.ask(target_qid, "fast")
                update_ask(target_qid, res, "fast")
            else:
                break
        except: break

    return {q["id"]: get_best(q["id"])[0] for q in questions}
