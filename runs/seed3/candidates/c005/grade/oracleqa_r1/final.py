import math

def answer_all(questions, oracle):
    # Oracle parameters
    P_ASK = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_CORR = 0.85
    P_V_WRONG = 0.3
    P_DISTRACTOR_IF_WRONG = 0.6

    # joint[qid][c][d] = P(correct=c, distractor=d)
    # c != d, 90 states per question
    joint_beliefs = {}
    for q in questions:
        # Initial prior: 1/90 for each valid (c, d) pair where c != d
        prior = [[1.0/90.0 if c != d else 0.0 for d in range(10)] for c in range(10)]
        joint_beliefs[q["id"]] = prior

    def get_marginals(joint):
        return [sum(joint[c]) for c in range(10)]

    def get_entropy(marginals):
        return -sum(p * math.log(p + 1e-12) for p in marginals)

    def get_likelihood_ask(c, d, result, p_c):
        # If c is correct:
        # P(result|c,d) = p_c (if result == c) + (1-p_c) * P(result|wrong)
        # P(result|wrong) = 0.6 if result == d, else 0.4/9 (since there are 9 wrong options)
        if result == c:
            return p_c + (1 - p_c) * (0.4 / 9.0)
        elif result == d:
            return (1 - p_c) * (0.6 + 0.4 / 9.0)
        else:
            return (1 - p_c) * (0.4 / 9.0)

    def get_likelihood_verify(c, ans_v, result):
        if c == ans_v:
            return P_V_CORR if result else (1 - P_V_CORR)
        else:
            return P_V_WRONG if result else (1 - P_V_WRONG)

    def update_joint(joint, likelihood_fn):
        new_joint = [[joint[c][d] * likelihood_fn(c, d) for d in range(10)] for c in range(10)]
        total = sum(sum(row) for row in new_joint)
        if total > 0:
            return [[val / total for val in row] for row in new_joint]
        return joint

    # Initial Pass: Ensure every question has at least one fast ask
    for q in questions:
        if oracle.remaining() < 1: break
        try:
            res = oracle.ask(q["id"], "fast")
            p_c = P_ASK["fast"][q["difficulty"]]
            joint_beliefs[q["id"]] = update_joint(joint_beliefs[q["id"]], lambda c, d: get_likelihood_ask(c, d, res, p_c))
        except: break

    # Refinement Pass: Use Information Gain per Cost
    while oracle.remaining() >= 1:
        best_action = None
        best_gain_per_cost = -1.0
        rem = oracle.remaining()

        for q in questions:
            qid = q["id"]
            diff = q["difficulty"]
            joint = joint_beliefs[qid]
            marginals = get_marginals(joint)
            current_ent = get_entropy(marginals)
            if max(marginals) > 0.99: continue

            # Evaluate possible actions
            possible_actions = []
            if rem >= 1: possible_actions.append(("verify", 1))
            if rem >= 1: possible_actions.append(("fast", 1))
            if rem >= 3: possible_actions.append(("careful", 3))

            for action_type, cost in possible_actions:
                expected_ent = 0.0
                if action_type == "verify":
                    top_ans = marginals.index(max(marginals))
                    # Outcome: True
                    p_true = sum(marginals[c] * get_likelihood_verify(c, top_ans, True) for c in range(10))
                    j_true = update_joint(joint, lambda c, d: get_likelihood_verify(c, top_ans, True))
                    # Outcome: False
                    p_false = 1.0 - p_true
                    j_false = update_joint(joint, lambda c, d: get_likelihood_verify(c, top_ans, False))
                    expected_ent = p_true * get_entropy(get_marginals(j_true)) + p_false * get_entropy(get_marginals(j_false))
                else:
                    p_c = P_ASK[action_type][diff]
                    for res in range(10):
                        p_res = sum(joint[c][d] * get_likelihood_ask(c, d, res, p_c) for c in range(10) for d in range(10))
                        if p_res > 1e-6:
                            j_res = update_joint(joint, lambda c, d: get_likelihood_ask(c, d, res, p_c))
                            expected_ent += p_res * get_entropy(get_marginals(j_res))
                
                gain = (current_ent - expected_ent) / cost
                if gain > best_gain_per_cost:
                    best_gain_per_cost = gain
                    best_action = (q, action_type)

        if not best_action or best_gain_per_cost <= 0:
            break
        
        q, atype = best_action
        try:
            if atype == "verify":
                m = get_marginals(joint_beliefs[q["id"]])
                ans = m.index(max(m))
                res = oracle.verify(q["id"], ans)
                joint_beliefs[q["id"]] = update_joint(joint_beliefs[q["id"]], lambda c, d: get_likelihood_verify(c, ans, res))
            else:
                res = oracle.ask(q["id"], atype)
                p_c = P_ASK[atype][q["difficulty"]]
                joint_beliefs[q["id"]] = update_joint(joint_beliefs[q["id"]], lambda c, d: get_likelihood_ask(c, d, res, p_c))
        except: break

    return {q["id"]: get_marginals(joint_beliefs[q["id"]]).index(max(get_marginals(joint_beliefs[q["id"]]))) for q in questions}
