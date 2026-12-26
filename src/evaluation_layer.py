"""
Evaluation metrics:
 - Pipeline absolute error - comparing the whole system's output objective to the groundtruth from the dataset
 - Modeler Success Rate - LLM as a judge - checking if Modeler correctly propagated the model, each case evaluated 0/1
 - Coder Avg Iterations to Success - counting how many iterations Coder needed to write compilable code
 - Interpreter Success Rate - LLM as a judge - checking if Interpreter successfully explained the results to the user
"""

from __future__ import annotations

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

INTERPRETER_SUCCESS_RATE_SYS_PROMPT = """
You are an expert evaluator of mathematical optimization results and natural language explanations.
Compare the original user task, the AMPL solver output, and the Interpreter's explanation.
Determine whether the Interpreter correctly and accurately explains the solver results in the context of the original task.

Check the following:
Correctness: Are the reported objective value and decision variable values consistent with the AMPL output?
Completeness: Does the explanation cover the most important results needed to answer the original task?
Relevance: Does it directly address the user's original question?
Consistency: Does it avoid contradictions, unsupported claims, or conclusions not justified by the solver output?
Clarity: Is the explanation understandable and presented in a way that makes sense to the user?

Do not penalize harmless differences in wording or formatting. The explanation does not need to mention every solver variable or \
technical detail, as long as it communicates the essential results correctly.
Any incorrect numerical values, misinterpretation of the results, or significant unsupported conclusions make the explanation invalid.

Your response MUST start with exactly one word:
 - True – the Interpreter's explanation is correct and adequately answers the original task.
 - False – the explanation contains factual errors, misinterpretations, or fails to answer the original task.
Never write anything before True or False. 
"""

class Evaluation:
    def __init__(self, coder_max_attempts : int = 10, verbose = False):
        self.verbose = verbose
        # Pipeline MSE variables
        self.pipeline_absolute_errors = []
        self.all_runs = 0
        self.unsuccessfull_runs = 0
        # Modeler Success Rate variables
        self.modeler_success_count = 0
        self.modeler_total_cases = 0
        self.modeler_success_rate_inference_engine = OpenAI_Inference(MODELER_SUCCESS_RATE_SYS_PROMPT,
                                                                      "gpt-6-luna")
        # Coder Avg Iterations to Success variables
        self.coder_max_attempts = coder_max_attempts
        self.coder_iterations_to_success = []
        self.coder_successful_runs = 0
        self.coder_all_runs = 0
        self.coder_remaining_iterations = []
        # Interpreter Success Rate variables
        self.interpreter_success_count = 0
        self.interpreter_total_cases = 0
        self.interpreter_success_rate_inference_engine = OpenAI_Inference(INTERPRETER_SUCCESS_RATE_SYS_PROMPT,
                                                                          "gpt-6-luna")

    def add_pipeline_absolute_errors(self, objective_ground_truth : float, result : AmplRunResult):
        test_value = result.objective_value
        absolute_error = abs(test_value - objective_ground_truth)
        if self.verbose:
            print(f"[PIPELINE ABSOLUTE ERROR] Error = {absolute_error} (ground truth: {objective_ground_truth}, result: {test_value})")
        self.pipeline_absolute_errors.append(absolute_error)

    def add_modeler_success_count(self, task : str, modeler_output : str):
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
            print(f"[MODELER SUCCESS RATE TEST] LLM's answer: {llm_reply}")
        self.modeler_total_cases += 1
        if is_success:
            self.modeler_success_count += 1

    def add_coder_iterations(self, success : bool, iterations : int):
        self.coder_all_runs += 1
        if success:
            if self.verbose:
                print(f"[CODER EVALUATION] Coder succeeded in {iterations} iterations")
            self.coder_successful_runs += 1
            self.coder_iterations_to_success.append(iterations)
            self.coder_remaining_iterations.append(self.coder_max_attempts - iterations)
        else:
            self.coder_remaining_iterations.append(0)
        
    def add_interpreter_success_count(self, task : str, ampl_output : AmplRunResult, interpreter_output : str):
        user_prompt = f"ORIGINAL TASK:\n{task}\n\n"
        user_prompt += f"SOLUTION:\nObjectives: {ampl_output.objectives}\nVariables: {ampl_output.variables}\n\n"
        user_prompt += f"INTERPRETER OUTPUT:\n{interpreter_output}"
        try:
            llm_reply = self.interpreter_success_rate_inference_engine.run_inference(user_prompt)
        except Exception as e:
            print(f"[INTERPRETER SUCCESS RATE TEST] LLM Error: {e}")
            return
        splitted_reply = llm_reply.split()
        string_correctness = splitted_reply[0]
        is_success = True if "True" in string_correctness else False
        if self.verbose:
            print(f"[INTERPRETER SUCCESS RATE TEST] LLM's answer: {llm_reply}")
        self.interpreter_total_cases += 1
        if is_success:
            self.interpreter_success_count += 1

    def get_evaluation_metrics(self):
        pipeline_mean_absolute_error = sum(self.pipeline_absolute_errors)/len(self.pipeline_absolute_errors)
        modeler_success_rate = self.modeler_success_count / self.modeler_total_cases
        coder_mean_remaining = sum(self.coder_remaining_iterations)/len(self.coder_remaining_iterations)
        coder_mean_iterations_necessary = sum(self.coder_iterations_to_success) / len(self.coder_iterations_to_success)
        coder_success_rate = self.coder_successful_runs / self.coder_all_runs
        interpreter_success_rate = self.interpreter_success_count / self.interpreter_total_cases
        fail_rate = self.unsuccessfull_runs / self.all_runs
        return {
            "PIPELINE_MAE" : pipeline_mean_absolute_error,
            "MODELER_SUCCESS_RATE" : modeler_success_rate,
            "CODER_MEAN_REMAINING" : coder_mean_remaining,
            "CODER_MEAN_NECESSARY" : coder_mean_iterations_necessary,
            "CODER_SUCCESS_RATE" : coder_success_rate,
            "INTERPRETER_SUCCESS_RATE" : interpreter_success_rate,
            "FAIL_RATE" : fail_rate
        }

    def add_run(self, was_successful):
        self.all_runs += 1
        if not was_successful:
            self.unsuccessfull_runs += 1

    def reset(self):
        # Pipeline MSE variables
        self.pipeline_absolute_errors = []
        self.all_runs = 0
        self.unsuccessfull_runs = 0
        # Modeler Success Rate variables
        # Modeler Success Rate variables
        self.modeler_success_count = 0
        self.modeler_total_cases = 0
        # Coder Avg Iterations to Success variables
        self.coder_iterations_to_success = []
        self.coder_successful_runs = 0
        self.coder_all_runs = 0
        self.coder_remaining_iterations = []
        # Interpreter Success Rate variables
        self.interpreter_success_count = 0
        self.interpreter_total_cases = 0

    def add_other_container(self, other : Evaluation):
        # Pipeline MSE variables
        self.pipeline_absolute_errors += other.pipeline_absolute_errors
        self.all_runs += other.all_runs
        self.unsuccessfull_runs += other.unsuccessfull_runs
        # Modeler Success Rate variables
        # Modeler Success Rate variables
        self.modeler_success_count += other.modeler_success_count
        self.modeler_total_cases += other.modeler_total_cases
        # Coder Avg Iterations to Success variables
        self.coder_iterations_to_success += other.coder_iterations_to_success
        self.coder_successful_runs += other.coder_successful_runs
        self.coder_all_runs += other.coder_all_runs
        self.coder_remaining_iterations += other.coder_remaining_iterations
        # Interpreter Success Rate variables
        self.interpreter_success_count += other.interpreter_success_count
        self.interpreter_total_cases += other.interpreter_total_cases