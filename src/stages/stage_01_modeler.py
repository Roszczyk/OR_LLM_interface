from .stage import StageLLM
from .utils import get_validator
from ..model_serving import ModelStruct

class STAGE_01_Modeler(StageLLM):
    def __init__(self, model : ModelStruct, inference_engine_type : str = "openvino", inference_device : str = "CPU"):
        super().__init__(model, inference_engine_type, inference_device)
        self.system_prompt = """
You convert word problems into optimization-model JSON.

OUTPUT (exactly these six keys, in order — nothing else):
{"linearity": "...", "parameters": [...], "sets": [...],
"variables": [...], "constraints": [...], "objective": {...}}

Do NOT include a "task" key. Do NOT wrap in "expectedOutput".
Do NOT use markdown code fences. Output raw JSON only.

EXAMPLE (this is the format — note that lhs, rhs, expression are STRINGS):
{
  "linearity": "linear",
  "parameters": [
    {"symbol": "cost_A", "type": "number", "index_sets": [], "index_names": [],
     "description": "cost per unit", "domain": "real", "unit": "$", "value": 5}
  ],
  "sets": [],
  "variables": [
    {"symbol": "x1", "type": "number", "index_sets": [], "index_names": [],
     "description": "units from A", "unit": "units", "lower_bound": 0, "upper_bound": null}
  ],
  "constraints": [
    {"name": "Demand", "description": "meet demand", "for_all": [],
     "lhs": "x1 + x2 + x3 + x4", "sense": ">=", "rhs": "demand"}
  ],
  "objective": {
    "name": "TotalCost", "sense": "minimize",
    "expression": "cost_A * x1 + cost_B * x2", "description": "..."
  }
}

RULES:

linearity = "linear" unless a term multiplies two variables.
Non-negativity goes in lower_bound:0 — no explicit constraint.
Diet/blending: use ">=" for "at least" requirements.
Transportation: include BOTH supply-limit ("<=") and demand-satisfaction ("==").
Integer only if the problem says whole units; binary only if 0/1 is explicit.
Every symbol in lhs/rhs/expression must be declared above.
Every numeric value in the problem must appear verbatim in some parameter's "value" field.

Now model the following task. Output only the six-key JSON object.
"""
        self.inference_engine = self.Inf(self.system_prompt, self.model.local_path, self.model.weights_format, self.inference_device)

    def postprocess_user_input(self, user_input : str):
            postprocessed = (
                f"### OPTIMIZATION PROBLEM ###\n"
                f"{user_input}\n"
                f"### END ###\n"
            )
            return postprocessed
    
    def validate(self, reply):
        _validator = get_validator()
        _parsed, errors = _validator.validate(reply)
        return errors