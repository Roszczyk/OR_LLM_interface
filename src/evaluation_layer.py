"""
Evaluation metrics:
 - Pipeline absolute error - comparing the whole system's output objective to the groundtruth from the dataset
 - Modeler Success Rate - LLM as a judge - checking if Modeler correctly propagated the model, each case evaluated 0/1
 - Coder Avg Iterations to Success - counting how many iterations Coder needed to write compilable code
 - Interpreter Success Rate - LLM as a judge - checking if Interpreter successfully explained the results to the user
"""

from ..tasks_library.task_util import Task
from .ampl_runner import AmplRunResult
from .model_serving import OpenAI_Inference

MODELER_SUCCESS_RATE_SYS_PROMPT = """
You are an expert mathematical optimization model evaluator.
Compare the original task written in natural language with the generated mathematical model in JSON.
Determine whether the JSON model correctly and completely represents the original task, following the provided JSON schema and modeling rules.
Check the objective function, decision variables, parameters, constraints, mathematical relationships, and variable domains. \
Pay particular attention to missing constraints, incorrect coefficients, inequality directions, and undeclared symbols.
Do not penalize harmless differences in naming or notation. Focus on mathematical and semantic correctness.
Your response MUST start with exactly one word:
 - True – the model is correct.
 - False – the model contains any mathematical, logical, or semantic error.
Never write anything before True or False.

Expected JSON structure:
{
  "linearity": "linear",
  "parameters": [
    {"symbol": "...", "type": "number", "index_sets": [], "index_names": [],
     "description": "...", "domain": "real", "unit": "...", "value": 0}
  ],
  "sets": [],
  "variables": [
    {"symbol": "...", "type": "number", "index_sets": [], "index_names": [],
     "description": "...", "unit": "...", "lower_bound": 0, "upper_bound": null}
  ],
  "constraints": [
    {"name": "...", "description": "...", "for_all": [],
     "lhs": "...", "sense": "<=", "rhs": "..."}
  ],
  "objective": {
    "name": "...", "sense": "minimize",
    "expression": "...", "description": "..."
  }
}

Check whether all variables, parameters, constraints, and the objective correctly represent the original task.
"""

class Evaluation:
    def __init__(self, coder_max_attempts : int, verbose = False):
        self.verbose = verbose
        # Pipeline MSE variables
        self.pipeline_absolute_errors = []
        # Modeler Success Rate variables
        self.modeler_success_count = 0
        self.modeler_total_cases = 0
        self.modeler_success_rate_inference_engine = OpenAI_Inference(MODELER_SUCCESS_RATE_SYS_PROMPT)
        # Coder Avg Iterations to Success variables
        self.coder_max_attempts = coder_max_attempts
        self.coder_iterations_to_success = []
        self.coder_successful_runs = 0
        self.coder_all_runs = 0
        self.coder_remaining_iterations = []
        # Interpreter Success Rate variables
        self.interpreter_success_count = 0

    def add_pipeline_absolute_errors(self, task : Task, result : AmplRunResult):
        ground_truth = task.solution.objective
        test_value = result.objective_value
        absolute_error = abs(test_value - ground_truth)
        if self.verbose:
            print(f"[PIPELINE ABSOLUTE ERROR] Error = {absolute_error}")
        self.pipeline_absolute_errors.append(absolute_error)

    def add_modeler_success_count(self, task : Task, modeler_output : str):
        user_prompt = f"ORIGINAL TASK:\n{task}\n\nJSON MODEL:\n{modeler_output}"
        try:
            llm_reply = self.modeler_success_rate_inference_engine.run_inference(user_prompt)
        except Exception as e:
            print(f"[MODELER SUCCESS RATE TEST] LLM Error: {e}")
            return
        splitted_reply = llm_reply.split()
        string_correctness = splitted_reply[0]
        is_success = True if "True" in string_correctness else False
        if self.verbose:
            print(f"[MODELER SUCCESS RATE TEST] LLM's answer:\n{llm_reply}")
        self.modeler_total_cases += 1
        if is_success:
            self.modeler_success_count += 1

    def add_coder_iterations(self, success : bool, iterations : int):
        self.coder_all_runs += 1
        if success:
            self.coder_successful_runs += 1
            self.coder_iterations_to_success.append(iterations)
            self.coder_remaining_iterations.append(self.coder_max_attempts - iterations + 1)
        else:
            self.coder_remaining_iterations.append(0)
        
