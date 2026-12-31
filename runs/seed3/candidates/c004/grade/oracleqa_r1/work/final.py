import numpy as np
import heapq

def answer_all(questions, oracle):
    # Oracle parameters
    P_ASK = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_C = 0.85  # P(True | correct)
    P_V_W = 0.30  # P(True | wrong)

    # State space: (correct_answer, distractor)
    # 10 choices for C, 9 choices for D (D != C) = 90 states
    states = []
    for c in range(10):
        for d in range(10):
            if c != d:
                states.append((c, d))
    states = np.array(states)
    num_states = len(states)

    # Pre-calculate likelihoods for efficiency
    ask_lik = {"fast": {}, "careful": {}}
    for mode in ["fast", "careful"]:
        for diff in [1, 2, 3]:
            p_c = P_ASK[mode][diff]
            p_w = 1.0 - p_c
            lik_matrix = np.zeros((10, num_states))
            for r in range(10):
                for idx in range(num_states):
                    c, d = states[idx]
                    if r == c:
                        lik_matrix[r, idx] = p_c
                    elif r == d:
                        lik_matrix[r, idx] = p_w * 0.6
                    else:
                        lik_matrix[r, idx] = p_w * 0.4 / 8.0
            ask_lik[mode][diff] = lik_matrix

    ver_lik = {}
    for ans in range(10):
        lik_true = np.zeros(num_states)
        lik_false = np.zeros(num_states)
        for idx in range(num_states):
            c, _ = states[idx]
            if c == ans:
                lik_true[idx] = P_V_C
                lik_false[idx] = 1.0 - P_V_C
            else:
                lik_true[idx] = P_V_W
                lik_false[idx] = 1.0 - P_V_W
        ver_lik[(ans, True)] = lik_true
        ver_lik[(ans, False)] = lik_false

    q_probs = {q["id"]: np.full(num_states, 1.0 / num_states) for q in questions}
    q_map = {q["id"]: q for q in questions}
    
    def get_marginal(probs):
        m = np.zeros(10)
        for idx in range(num_states):
            m[states[idx, 0]] += probs[idx]
        return m

    def update_probs(qid, likelihoods):
        new_p = q_probs[qid] * likelihoods
        s = np.sum(new_p)
        if s > 0:
            q_probs[qid] = new_p / s

    # Initial pass: one fast ask for every question to get a baseline
    for q in questions:
        if oracle.remaining() >= 1:
            try:
                res = oracle.ask(q["id"], "fast")
                update_probs(q["id"], ask_lik["fast"][q["difficulty"]][res])
            except:
                break

    def get_priority(qid):
        marginal = get_marginal(q_probs[qid])
        conf = np.max(marginal)
        if conf > 0.995: return -1.0
        # Prioritize lower confidence questions
        return (1.0 - conf)

    pq = []
    for q in questions:
        p = get_priority(q["id"])
        if p > 0:
            heapq.heappush(pq, (-p, q["id"]))

    # Refinement loop
    while pq and oracle.remaining() >= 1:
        neg_p, qid = heapq.heappop(pq)
        if -neg_p < 0.005: continue
        
        try:
            marginal = get_marginal(q_probs[qid])
            best_ans = np.argmax(marginal)
            conf = marginal[best_ans]
            diff = q_map[qid]["difficulty"]
            rem = oracle.remaining()

            # Strategy: Prefer Verify for confirmation, Fast Ask for exploration.
            # Avoid Careful Ask as it is usually less cost-effective than 3 Fast/Verify calls.
            if conf > 0.40 and rem >= 1:
                res = oracle.verify(qid, int(best_ans))
                update_probs(qid, ver_lik[(int(best_ans), res)])
            elif rem >= 1:
                res = oracle.ask(qid, "fast")
                update_probs(qid, ask_lik["fast"][diff][res])
            else:
                continue
            
            new_p = get_priority(qid)
            if new_p > 0.005:
                heapq.heappush(pq, (-new_p, qid))
        except:
            break

    return {qid: int(np.argmax(get_marginal(p))) for qid, p in q_probs.items()}
