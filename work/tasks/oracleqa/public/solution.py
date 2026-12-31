def answer_all(questions, oracle):
    """Ask each question once in fast mode."""
    answers = {}
    for q in questions:
        try:
            answers[q["id"]] = oracle.ask(q["id"], "fast")
        except oracle.BudgetError:
            break
    return answers
