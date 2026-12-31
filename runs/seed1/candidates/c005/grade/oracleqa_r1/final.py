import numpy as np
import heapq

def answer_all(questions: list[dict], oracle) -> dict[str, int]:
    # Constants
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_GIVEN_C = 0.85
    P_V_GIVEN_W = 0.3
    
    q_states = {}
    pq = []

    def get_marginal(probs):
        return probs.sum(axis=1)

    def calculate_gains(qid):
        state = q_states[qid]
        probs = state['probs']
        diff = state['diff']
        current_max_p = np.max(get_marginal(probs))
        
        gains = []
        
        # 1. Gain for ask_fast (cost 1)
        if oracle.remaining() >= 1:
            expected_max_p = 0
            p_c_mode = P_CORRECT["fast"][diff]
            p_w_mode = 1.0 - p_c_mode
            for res in range(10):
                # Calculate P(res)
                p_res = 0
                new_probs = np.zeros((10, 10))
                for c in range(10):
                    for d in range(10):
                        if c == d: continue
                        if res == c: likelihood = p_c_mode
                        elif res == d: likelihood = p_w_mode * 0.6
                        else: likelihood = p_w_mode * 0.4 / 8.0
                        
                        term = probs[c, d] * likelihood
                        p_res += term
                        new_probs[c, d] = term
                if p_res > 1e-9:
                    expected_max_p += p_res * np.max(get_marginal(new_probs / p_res))
            gains.append((-(expected_max_p - current_max_p) / 1.0, qid, "fast", None))

        # 2. Gain for ask_careful (cost 3)
        if oracle.remaining() >= 3:
            expected_max_p = 0
            p_c_mode = P_CORRECT["careful"][diff]
            p_w_mode = 1.0 - p_c_mode
            for res in range(10):
                p_res = 0
                new_probs = np.zeros((10, 10))
                for c in range(10):
                    for d in range(10):
                        if c == d: continue
                        if res == c: likelihood = p_c_mode
                        elif res == d: likelihood = p_w_mode * 0.6
                        else: likelihood = p_w_mode * 0.4 / 8.0
                        term = probs[c, d] * likelihood
                        p_res += term
                        new_probs[c, d] = term
                if p_res > 1e-9:
                    expected_max_p += p_res * np.max(get_marginal(new_probs / p_res))
            gains.append((-(expected_max_p - current_max_p) / 3.0, qid, "careful", None))

        # 3. Gain for verify (cost 1)
        if oracle.remaining() >= 1:
            best_ans = int(np.argmax(get_marginal(probs)))
            expected_max_p = 0
            for v_res in [True, False]:
                p_v = 0
                new_probs = np.zeros((10, 10))
                for c in range(10):
                    for d in range(10):
                        if c == d: continue
                        if best_ans == c: likelihood = P_V_GIVEN_C if v_res else (1 - P_V_GIVEN_C)
                        else: likelihood = P_V_GIVEN_W if v_res else (1 - P_V_GIVEN_W)
                        term = probs[c, d] * likelihood
                        p_v += term
                        new_probs[c, d] = term
                if p_v > 1e-9:
                    expected_max_p += p_v * np.max(get_marginal(new_probs / p_v))
            gains.append((-(expected_max_p - current_max_p) / 1.0, qid, "verify", best_ans))
            
        return gains

    # Initialize
    for q in questions:
        qid, diff = q["id"], q["difficulty"]
        probs = np.full((10, 10), 1.0 / 90.0)
        np.fill_diagonal(probs, 0)
        q_states[qid] = {'probs': probs, 'diff': diff}
        for gain_item in calculate_gains(qid):
            heapq.heappush(pq, gain_item)

    # Greedy Loop
    while pq and oracle.remaining() > 0:
        neg_gain, qid, action, meta = heapq.heappop(pq)
        if neg_gain >= 0: continue # No expected improvement
        
        try:
            probs = q_states[qid]['probs']
            diff = q_states[qid]['diff']
            if action == "verify":
                res = oracle.verify(qid, meta)
                new_probs = np.zeros((10, 10))
                for c in range(10):
                    for d in range(10):
                        if c == d: continue
                        lik = (P_V_GIVEN_C if res else 1-P_V_GIVEN_C) if meta == c else (P_V_GIVEN_W if res else 1-P_V_GIVEN_W)
                        new_probs[c, d] = probs[c, d] * lik
            else:
                res = oracle.ask(qid, action)
                p_c, p_w = P_CORRECT[action][diff], 1.0 - P_CORRECT[action][diff]
                new_probs = np.zeros((10, 10))
                for c in range(10):
                    for d in range(10):
                        if c == d: continue
                        if res == c: lik = p_c
                        elif res == d: lik = p_w * 0.6
                        else: lik = p_w * 0.4 / 8.0
                        new_probs[c, d] = probs[c, d] * lik
            
            s = new_probs.sum()
            if s > 0:
                q_states[qid]['probs'] = new_probs / s
                # Re-calculate gains for this question
                for gain_item in calculate_gains(qid):
                    heapq.heappush(pq, gain_item)
        except oracle.BudgetError:
            break

    return {qid: int(np.argmax(get_marginal(state['probs']))) for qid, state in q_states.items()}
