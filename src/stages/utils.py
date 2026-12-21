import re

from ..ampl_runner import run_ampl_code, AmplRunResult
from ..model_serving import Inference, PyTorch_CUDA_Inference
from ..model_schema import ModelSchemaValidator
from ..semantic_validator import ModellerSemanticValidator, SemanticValidationResult


class CodeTips:
    def __init__(self, is_success, previous_code, suggestions, repeat_count = 0):
        self.is_success = is_success
        self.previous_code = previous_code
        self.suggestions = suggestions
        self.is_repeated = repeat_count > 0
        self.repeat_count = repeat_count

def get_validator():
    return ModelSchemaValidator()


def _validate_model(
    modeller_output: str | dict,
    parameters_json: str | dict,
    problem_info_json: str | dict | None = None,
    problem_description: str | None = None,
    judge_model: str = "gemini-3.8-flash",
    validator: ModellerSemanticValidator | None = None,
) -> SemanticValidationResult:
    """
    Validate semantic/logical equivalence of Stage-1 JSON against ground truth.
    """

    semantic_validator = (
        validator
        or ModellerSemanticValidator(model=judge_model)
    )

    return semantic_validator.validate(
        modeller_output=modeller_output,
        parameters_json=parameters_json,
        problem_info_json=problem_info_json,
        problem_description=problem_description,
    )

def stage_interpreter(
    inference_engine: Inference,
    task: str,
    created_output: str,
    max_new_tokens: int = 2000,
):
    system_prompt = """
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
    inference_engine.set_sys_prompt(system_prompt)
    user_prompt = f"""
### ORIGINAL TASK: {task}

### MODEL OUTPUT: {created_output}
"""
    reply = inference_engine.run_inference(user_prompt, max_new_tokens)
    return reply