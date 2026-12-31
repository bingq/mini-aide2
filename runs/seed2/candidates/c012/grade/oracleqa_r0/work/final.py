import math

def answer_all(questions, oracle):
    # Oracle performance characteristics
    P_CORRECT_ASK = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_VERIFY = {True: {True: 0.85, False: 0.30}, False: {True: 0.15, False: 0.70}}

    # Initialize joint probability distributions for each question
    # joint_probs[qid][i][j] is P(Correct Answer = i, Fixed Distractor = j)
    joint_probs = {}
    for q in questions:
        qid = q["id"]
        matrix = [[1.0/90.0 if i != j else 0.0 for j in range(10)] for i in range(10)]
        joint_probs[qid] = matrix

    def get_marginal_correct(qid):
        return [sum(joint_probs[qid][i]) for i in range(10)]

    def get_entropy(probs):
        return -sum(p * math.log(p + 1e-12) for p in probs if p > 0)

    def update_ask(matrix, result, mode, diff):
        p_c = P_CORRECT_ASK[mode][diff]
        p_w = 1.0 - p_c
        new_matrix = [[0.0 for _ in range(10)] for _ in range(10)]
        total = 0.0
        for i in range(10):
            for j in range(10):
                if i == j: continue
                likelihood = p_c if result == i else (p_w * (0.6 + 0.4/9.0) if result == j else p_w * (0.4/9.0))
                val = matrix[i][j] * likelihood
                new_matrix[i][j] = val
                total += val
        return [[v / total for v in row] for row in new_matrix] if total > 0 else matrix

    def update_verify(matrix, answer, result):
        new_matrix = [[0.0 for _ in range(10)] for _ in range(10)]
        total = 0.0
        for i in range(10):
            likelihood = P_VERIFY[result][i == answer]
            for j in range(10):
                if i == j: continue
                val = matrix[i][j] * likelihood
                new_matrix[i][j] = val
                total += val
        return [[v / total for v in row] for row in new_matrix] if total > 0 else matrix

    def calculate_eig(qid, action, diff):
        matrix = joint_probs[qid]
        m_probs = get_marginal_correct(qid)
        current_entropy = get_entropy(m_probs)
        expected_entropy = 0.0
        
        if action in ["fast", "careful"]:
            p_c = P_CORRECT_ASK[action][diff]
            p_w = 1.0 - p_c
            for res in range(10):
                # P(Result = res) = sum_{i,j} P(Res|i,j) * P(i,j)
                p_res = 0.0
                for i in range(10):
                    for j in range(10):
                        if i == j: continue
                        likelihood = p_c if res == i else (p_w * (0.6 + 0.4/9.0) if res == j else p_w * (0.4/9.0))
                        p_res += likelihood * matrix[i][j]
                if p_res > 1e-12:
                    temp_matrix = update_ask(matrix, res, action, diff)
                    temp_m = [sum(temp_matrix[i]) for i in range(10)]
                    expected_entropy += p_res * get_entropy(temp_m)
        else: # verify
            best_ans = m_probs.index(max(m_probs))
            p_true = sum(matrix[i][j] * P_VERIFY[True][i == best_ans] for i in range(10) for j in range(10) if i != j)
            # Case True
            if p_true > 1e-12:
                temp_matrix = update_verify(matrix, best_ans, True)
                temp_m = [sum(temp_matrix[i]) for i in range(10)]
                expected_entropy += p_true * get_entropy(temp_m)
            # Case False
            if (1 - p_true) > 1e-12:
                temp_matrix = update_verify(matrix, best_ans, False)
                temp_m = [sum(temp_matrix[i]) for i in range(10)]
                expected_entropy += (1 - p_true) * get_entropy(temp_m)
        
        return (current_entropy - expected_entropy)

    # Initial pass: Get a baseline for all questions
    for q in questions:
        qid, diff = q["id"], q["difficulty"]
        if oracle.remaining() >= 1:
            mode = "careful" if (diff == 3 and oracle.remaining() >= 3) else "fast"
            res = oracle.ask(qid, mode)
            joint_probs[qid] = update_ask(joint_probs[qid], res, mode, diff)

    # Refinement Loop: Maximize EIG per cost
    while oracle.remaining() >= 1:
        best_action = None
        max_eig_per_cost = -1.0
        
        for q in questions:
            qid, diff = q["id"], q["difficulty"]
            rem = oracle.remaining()
            actions = []
            if rem >= 1: actions.append(("fast", 1))
            if rem >= 3: actions.append(("careful", 3))
            if rem >= 1: actions.append(("verify", 1))
            
            for act_name, cost in actions:
                eig = calculate_eig(qid, act_name, diff)
                epc = eig / cost
                if epc > max_eig_per_cost:
                    max_eig_per_cost = epc
                    best_action = (qid, act_name, cost, diff)
        
        if not best_action or max_eig_per_cost < 0.005:
            break
            
        qid, act_name, cost, diff = best_action
        try:
            if act_name == "verify":
                m_probs = get_marginal_correct(qid)
                ans = m_probs.index(max(m_probs))
                res = oracle.verify(qid, ans)
                joint_probs[qid] = update_verify(joint_probs[qid], ans, res)
            else:
                res = oracle.ask(qid, act_name)
                joint_probs[qid] = update_ask(joint_probs[qid], res, act_name, diff)
        except:
            break

    return {q["id"]: get_marginal_correct(q["id"]).index(max(get_marginal_correct(q["id"]))) for q in questions}
