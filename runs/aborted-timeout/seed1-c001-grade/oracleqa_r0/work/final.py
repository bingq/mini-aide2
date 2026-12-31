import numpy as np

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    results = {}
    # Probabilities of being correct
    # Fast: {1: 0.75, 2: 0.5, 3: 0.3}, Careful: {1: 0.9, 2: 0.7, 3: 0.5}
    p_correct = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    
    # Verify probabilities
    # P(True | correct) = 0.85, P(True | wrong) = 0.3
    p_verify_true_given_correct = 0.85
    p_verify_true_given_wrong = 0.3

    # Initialize probabilities for each question
    probs = {q['id']: np.ones(10) / 10.0 for q in questions}
    q_dict = {q['id']: q for q in questions}
    
    def update_ask(qid, answer, mode):
        diff = q_dict[qid]['difficulty']
        p = p_correct[mode][diff]
        new_probs = np.copy(probs[qid])
        for i in range(10):
            if i == answer:
                # Likelihood: P(observe answer | true is i)
                likelihood = p + (1 - p) * (1.0 / 9.0)
            else:
                likelihood = (1 - p) * (1.0 / 9.0)
            new_probs[i] *= likelihood
        probs[qid] = new_probs / np.sum(new_probs)

    def update_verify(qid, answer, result):
        new_probs = np.copy(probs[qid])
        for i in range(10):
            if i == answer:
                likelihood = p_verify_true_given_correct if result else (1 - p_verify_true_given_correct)
            else:
                likelihood = p_verify_true_given_wrong if result else (1 - p_verify_true_given_wrong)
            new_probs[i] *= likelihood
        probs[qid] = new_probs / np.sum(new_probs)

    # Phase 1: Initial pass
    for q in questions:
        qid = q['id']
        diff = q['difficulty']
        
        try:
            if diff == 1:
                ans = oracle.ask(qid, "fast")
                update_ask(qid, ans, "fast")
                v = oracle.verify(qid, ans)
                update_verify(qid, ans, v)
            elif diff == 2:
                ans = oracle.ask(qid, "careful")
                update_ask(qid, ans, "careful")
                v = oracle.verify(qid, ans)
                update_verify(qid, ans, v)
            else: # diff == 3
                ans = oracle.ask(qid, "careful")
                update_ask(qid, ans, "careful")
                v = oracle.verify(qid, ans)
                update_verify(qid, ans, v)
        except Exception:
            break

    # Phase 2: Use remaining budget on low-confidence questions
    while oracle.remaining() >= 1:
        # Find question with lowest max probability
        best_qid = None
        min_conf = 1.1
        for qid in probs:
            conf = np.max(probs[qid])
            if conf < min_conf:
                min_conf = conf
                best_qid = qid
        
        if best_qid is None or min_conf > 0.98:
            break
            
        try:
            current_best_ans = int(np.argmax(probs[best_qid]))
            if oracle.remaining() >= 3 and min_conf < 0.6:
                ans = oracle.ask(best_qid, "careful")
                update_ask(best_qid, ans, "careful")
            else:
                v = oracle.verify(best_qid, current_best_ans)
                update_verify(best_qid, current_best_ans, v)
        except Exception:
            break

    for qid in probs:
        results[qid] = int(np.argmax(probs[qid]))
        
    return results
