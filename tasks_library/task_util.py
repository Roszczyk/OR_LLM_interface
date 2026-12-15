class Solution:
    def __init__(self, variables : dict, objective : float):
        self.variables = variables
        self.objective = objective

class Task:
    def __init__(
        self, 
        task : str, 
        params : str, 
        solution : Solution = None,
        problem_info: str | None = None,
    ):
        self.task = task
        self.params = params
        self.problem_info = problem_info
        if solution is not None:
            self.solution = solution

    def llm_ampl_model(self):
        # preparing AMPL model using LLM for comparison
        pass

    def llm_solve(self):
        # solving the model to get the value at optimum
        pass