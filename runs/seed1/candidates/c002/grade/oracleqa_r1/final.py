import math
import heapq

def answer_all(questions, oracle):
    # Oracle probabilities
    P_ASK_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    V_TRUE_CORRECT = 0.85
    V_TRUE_WRONG = 0.3
    P_DISTRACTOR_IF_WRONG = 0.6
    P_RANDOM_IF_WRONG = 0.4 / 9.0

    # State for each question
    states = {}
    for q in questions:
        qid = q["id"]
        diff = q["difficulty"]
        # Joint probability P(Correct=i, Distractor=j)
        # 10 choices for i, 9 choices for j (i != j) -> 90 states
        joint_probs = {}
        for i in range(10):
            for j in range(10):
                if i != j:
                    joint_probs[(i, j)] = 1.0 / 90.0
        states[qid] = {
            "joint_probs": joint_probs,
            "diff": diff,
            "spent": 0,
            "id": qid
        }

    def update_ask(qid, ans, mode):
        diff = states[qid]["diff"]
        p_c = P_ASK_CORRECT[mode][diff]
        p_w = 1.0 - p_c
        new_probs = {}
        total = 0.0
        for (i, j), p in states[qid]["joint_probs"].items():
            if ans == i:
                likelihood = p_c
            elif ans == j:
                likelihood = p_w * (P_DISTRACTOR_IF_WRONG + P_RANDOM_IF_WRONG)
            else:
                likelihood = p_w * P_RANDOM_IF_WRONG
            new_p = p * likelihood
            new_probs[(i, j)] = new_p
            total += new_p
        if total > 0:
            for k in new_probs:
                states[qid]["joint_probs"][k] = new_probs[k] / total

    def update_verify(qid, ans, result):
        new_probs = {}
        total = 0.0
        for (i, j), p in states[qid]["joint_probs"].items():
            if ans == i:
                likelihood = V_TRUE_CORRECT if result else (1 - V_TRUE_CORRECT)
            else:
                likelihood = V_TRUE_WRONG if result else (1 - V_TRUE_WRONG)
            new_p = p * likelihood
            new_probs[(i, j)] = new_p
            total += new_p
        if total > 0:
            for k in new_probs:
                states[qid]["joint_probs"][k] = new_probs[k] / total

    def get_marginal(qid):
        marginal = [0.0] * 10
        for (i, j), p in states[qid]["joint_probs"].items():
            marginal[i] += p
        return marginal

    def get_priority(qid):
        marginal = get_marginal(qid)
        conf = max(marginal)
        diff = states[qid]["diff"]
        # Prioritize lower confidence and lower difficulty
        # We want to reach a high confidence (e.g., 0.95)
        if conf >= 0.96:
            return 100.0  # Low priority
        return conf + (diff * 0.1)

    # Initial priority queue
    pq = []
    for q in questions:
        heapq.heappush(pq, (get_priority(q["id"]), q["id"]))

    while pq and oracle.remaining() > 0:
        prio, qid = heapq.heappop(pq)
        if prio >= 100.0:
            continue
            
        diff = states[qid]["diff"]
        marginal = get_marginal(qid)
        best_ans = marginal.index(max(marginal))
        conf = marginal[best_ans]
        
        # Spending caps to prevent one question from draining the budget
        max_q_spend = 5 if diff == 1 else (7 if diff == 2 else 9)
        if states[qid]["spent"] >= max_q_spend:
            continue

        try:
            # Decision logic
            if states[qid]["spent"] == 0 and diff >= 2:
                # Start hard questions with a careful ask
                if oracle.remaining() >= 3:
                    ans = oracle.ask(qid, "careful")
                    update_ask(qid, ans, "careful")
                    states[qid]["spent"] += 3
                else:
                    ans = oracle.ask(qid, "fast")
                    update_ask(qid, ans, "fast")
                    states[qid]["spent"] += 1
            elif conf > 0.5:
                # If we have a lead, verify is efficient
                res = oracle.verify(qid, best_ans)
                update_verify(qid, best_ans, res)
                states[qid]["spent"] += 1
            else:
                # Otherwise, explore with fast ask
                ans = oracle.ask(qid, "fast")
                update_ask(qid, ans, "fast")
                states[qid]["spent"] += 1
        except:
            break
            
        # Re-evaluate priority and push back if not finished
        heapq.heappush(pq, (get_priority(qid), qid))

    results = {}
    for q in questions:
        qid = q["id"]
        marginal = get_marginal(qid)
        results[qid] = marginal.index(max(marginal))
        
    return results
