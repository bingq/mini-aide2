import collections
import heapq

def answer_all(questions, oracle):
    # Oracle performance constants
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_T_GIVEN_C = 0.85
    P_V_T_GIVEN_W = 0.3
    
    n_questions = len(questions)
    states = {}
    
    for q in questions:
        qid = q["id"]
        states[qid] = {
            "id": qid,
            "probs": [0.1] * 10,
            "difficulty": q["difficulty"],
            "spent": 0,
            "history_ask": [], # list of (mode, obs_ans)
            "history_verify": [] # list of (ans, result)
        }

    def get_posterior(qid):
        s = states[qid]
        diff = s["difficulty"]
        # We model the distractor: there is some d in 0..9, d != correct_ans
        # P(obs | correct=c, distractor=d)
        # If obs == c: P = p_c
        # If obs == d: P = (1-p_c) * (0.6 + 0.4/9)
        # If obs != c and obs != d: P = (1-p_c) * (0.4/9)
        
        # To be efficient, we iterate over all possible (c, d) pairs where c != d
        joint_probs = {} # (c, d) -> probability
        for c in range(10):
            for d in range(10):
                if c == d: continue
                # Prior: 1/10 for c, 1/9 for d given c
                p = 1.0 / 90.0
                
                # Update with ask history
                for mode, obs in s["history_ask"]:
                    p_c = P_CORRECT[mode][diff]
                    if obs == c:
                        p *= p_c
                    elif obs == d:
                        p *= (1 - p_c) * (0.6 + 0.4/9.0)
                    else:
                        p *= (1 - p_c) * (0.4/9.0)
                
                # Update with verify history
                for ans, res in s["history_verify"]:
                    if ans == c:
                        p *= P_V_T_GIVEN_C if res else (1 - P_V_T_GIVEN_C)
                    else:
                        p *= P_V_T_GIVEN_W if res else (1 - P_V_T_GIVEN_W)
                joint_probs[(c, d)] = p
        
        # Marginalize to find P(correct = c)
        marginal_c = [0.0] * 10
        total = sum(joint_probs.values())
        if total == 0: return [0.1] * 10
        for (c, d), p in joint_probs.items():
            marginal_c[c] += p / total
        return marginal_c

    def get_priority(qid):
        probs = get_posterior(qid)
        max_p = max(probs)
        # Priority: lower confidence questions first, but weighted by difficulty
        # Difficulty 1 is easier to "fix", so we might prioritize it if confidence is middling.
        return max_p

    # Initial pass: one fast/careful ask for everyone
    for q in questions:
        qid = q["id"]
        mode = "careful" if q["difficulty"] == 3 else "fast"
        try:
            if oracle.remaining() >= (3 if mode == "careful" else 1):
                ans = oracle.ask(qid, mode)
                states[qid]["history_ask"].append((mode, ans))
                states[qid]["probs"] = get_posterior(qid)
        except:
            break

    # Priority Queue for refinement
    pq = []
    for qid in states:
        heapq.heappush(pq, (get_priority(qid), qid))

    while pq and oracle.remaining() > 0:
        conf, qid = heapq.heappop(pq)
        if conf > 0.98:
            continue
            
        s = states[qid]
        try:
            best_ans = s["probs"].index(max(s["probs"]))
            # Decision: Verify if confidence is decent, otherwise Ask
            if conf < 0.5 and oracle.remaining() >= 3:
                ans = oracle.ask(qid, "careful")
                s["history_ask"].append(("careful", ans))
            elif oracle.remaining() >= 1:
                res = oracle.verify(qid, best_ans)
                s["history_verify"].append((best_ans, res))
            else:
                break
            
            s["probs"] = get_posterior(qid)
            heapq.heappush(pq, (get_priority(qid), qid))
        except:
            break

    results = {}
    for q in questions:
        qid = q["id"]
        results[qid] = states[qid]["probs"].index(max(states[qid]["probs"]))
    return results
