import math

def answer_all(questions, oracle):
    """
    A Bayesian inference agent that explicitly models the joint probability 
    of the correct answer (C) and the fixed distractor (D).
    """
    num_questions = len(questions)
    total_budget = num_questions * 5
    answers = {}
    
    # Oracle probabilities
    P_CORRECT = {
        "fast": {1: 0.75, 2: 0.5, 3: 0.3},
        "careful": {1: 0.9, 2: 0.7, 3: 0.5}
    }
    P_V_TRUE_GIVEN_CORRECT = 0.85
    P_V_TRUE_GIVEN_WRONG = 0.3
    
    # Initialize joint prior: 90 pairs of (C, D) where C != D
    # Each pair has prior 1/90
    def get_initial_joint():
        joint = {}
        for c in range(10):
            for d in range(10):
                if c != d:
                    joint[(c, d)] = 1.0 / 90.0
        return joint

    def update_joint_ask(joint, obs, mode, diff):
        p_c = P_CORRECT[mode][diff]
        p_w = 1.0 - p_c
        new_joint = {}
        for (c, d), prob in joint.items():
            if obs == c:
                likelihood = p_c
            elif obs == d:
                # 60% chance fixed distractor + 40% chance random (1/9)
                likelihood = p_w * (0.6 + 0.4 / 9.0)
            else:
                # 40% chance random (1/9)
                likelihood = p_w * (0.4 / 9.0)
            new_joint[(c, d)] = prob * likelihood
        
        s = sum(new_joint.values())
        if s > 0:
            for k in new_joint: new_joint[k] /= s
            return new_joint
        return joint

    def update_joint_verify(joint, target, result):
        new_joint = {}
        for (c, d), prob in joint.items():
            if target == c:
                likelihood = P_V_TRUE_GIVEN_CORRECT if result else (1.0 - P_V_TRUE_GIVEN_CORRECT)
            else:
                likelihood = P_V_TRUE_GIVEN_WRONG if result else (1.0 - P_V_TRUE_GIVEN_WRONG)
            new_joint[(c, d)] = prob * likelihood
            
        s = sum(new_joint.values())
        if s > 0:
            for k in new_joint: new_joint[k] /= s
            return new_joint
        return joint

    def get_marginal_c(joint):
        marginal = [0.0] * 10
        for (c, d), prob in joint.items():
            marginal[c] += prob
        return marginal

    for i, q in enumerate(questions):
        qid = q["id"]
        diff = q["difficulty"]
        joint = get_initial_joint()
        
        try:
            # 1. Initial Probe
            # Use 'careful' for diff 2 and 3, 'fast' for diff 1
            mode = "careful" if diff >= 2 else "fast"
            cost = 3 if mode == "careful" else 1
            if oracle.remaining() >= cost:
                ans = oracle.ask(qid, mode)
                joint = update_joint_ask(joint, ans, mode, diff)
            
            # 2. Verification of the best candidate
            if oracle.remaining() >= 1:
                marginal = get_marginal_c(joint)
                best_c = marginal.index(max(marginal))
                v = oracle.verify(qid, best_c)
                joint = update_joint_verify(joint, best_c, v)

            # 3. Dynamic Follow-up
            # Spend more on harder questions, but keep a reserve for the rest
            reserve = (num_questions - i - 1) * 4.0
            while oracle.remaining() > reserve:
                marginal = get_marginal_c(joint)
                conf = max(marginal)
                
                # Exit if we are confident enough
                if (diff == 1 and conf > 0.95) or (diff == 2 and conf > 0.85) or (diff == 3 and conf > 0.75):
                    break
                
                # Decide next action: verify if we have a strong candidate, else ask
                if conf > 0.6 and oracle.remaining() >= reserve + 1:
                    best_c = marginal.index(conf)
                    v = oracle.verify(qid, best_c)
                    joint = update_joint_verify(joint, best_c, v)
                elif oracle.remaining() >= reserve + 1:
                    # Use fast for follow-ups to maximize information per unit cost
                    ans = oracle.ask(qid, "fast")
                    joint = update_joint_ask(joint, ans, "fast", diff)
                else:
                    break

        except Exception:
            pass
        
        marginal = get_marginal_c(joint)
        answers[qid] = marginal.index(max(marginal))
        
    # Final safety check
    for q in questions:
        if q["id"] not in answers:
            answers[q["id"]] = 0
            
    return answers
