from .stage import StageLLM

from ..model_serving import ModelStruct
from ..ampl_runner import AmplRunResult

class STAGE_05_Interpreter(StageLLM):
    def __init__(self, model : ModelStruct, 
                inference_engine_type : str = "openvino", 
                inference_device : str = "CPU"):
        self.system_prompt = """
You are an expert in interpreting optimization results. Your task is to translate the output of an AMPL optimization model into a clear, \
natural-language response that directly answers the user's original question.
You receive:
ORIGINAL TASK: The user's initial optimization problem.
MODEL OUTPUT: The result returned by AMPL.

Explain the obtained solution in the context of the user's problem. Focus on what the results mean in practice, \
not on the technical details of the optimization process.

Follow these rules:
1. Directly answer the user's original question.
2. Explain the values of decision variables in terms the user can understand.
3. Present the objective function value and explain its practical meaning when available.
4. Use clear, natural language and avoid unnecessary technical jargon.
5. Be concise and focus on the most relevant findings.
6. Never invent values, assumptions, or conclusions that are not supported by the input.
7. If no feasible solution was found, or optimality could not be confirmed, clearly explain this to the user.
8. Respond in the same language as the ORIGINAL TASK.

Your goal is to make the optimization results understandable and useful to the user, as if you were explaining the solution to\
 someone unfamiliar with AMPL or mathematical optimization. You are talking directly to the user.
"""
        super().__init__(model, inference_engine_type, inference_device)
        self.inference_engine = self.Inf(self.system_prompt, self.model.local_path, self.model.weights_format, inference_device)

    def postprocess_user_input(self, task, solution_output : AmplRunResult):
        return f"""
### ORIGINAL TASK: {task}

### MODEL OUTPUT: 
# objectives : {solution_output.objectives}
# variables : {solution_output.variables}
"""

    def simple_run(self, task, solution_output, max_new_tokens = 2000):
        input = self.postprocess_user_input(task, solution_output)
        reply = self.inference_engine.run_inference(
            input, 
            max_new_tokens
        )
        return reply

    def run_and_validate(self, user_prompt, max_new_tokens=2000):
        raise Exception("Please use simple_run() for STAGE 5")