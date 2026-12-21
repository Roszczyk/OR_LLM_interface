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