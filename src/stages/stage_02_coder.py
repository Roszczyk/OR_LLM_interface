
from .stage import StageLLM
from ..model_serving import ModelStruct


class CodeTips:
    def __init__(self, previous_code, suggestions):
        self.previous_code = previous_code
        self.suggestions = suggestions


class STAGE_02_Coder(StageLLM):
    def __init__(self, model : ModelStruct, 
                inference_engine_type : str = "openvino", 
                inference_device : str = "CPU"):
        super().__init__(model, inference_engine_type, inference_device)
        self.system_prompt = (
            "You translate a STRUCTURED OPTIMIZATION MODEL in JSON into a valid AMPL model.\n"
            "The JSON is complete and authoritative. Your job is FIDELITY, not simplification.\n"
            "\n"
            "FIDELITY RULES (most important):\n"
            "- Preserve EVERY numeric value from the JSON. If the JSON says a parameter has value 6,\n"
            "  the AMPL must contain that 6 — never 0, never a rounded value.\n"
            "- Preserve EVERY constraint. Do not merge, drop, or rename constraint names.\n"
            "- Preserve EVERY variable and its bounds (lower_bound / upper_bound).\n"
            "- The model MUST contain exactly one objective (minimize/maximize) and at least one\n"
            "  `subject to` constraint. A file with only `var` declarations is INVALID.\n"
            "\n"
            "AMPL SYNTAX RULES:\n"
            "- Every objective MUST start with `minimize Name:` or `maximize Name:`.\n"
            "- Every constraint MUST be its own statement starting with `subject to Name:`\n"
            "  (NEVER group constraints in `{ ... }`).\n"
            "- End every declaration, objective, constraint, and command with `;`.\n"
            "- Numeric values take numbers ONLY — never append unit strings\n"
            "  (write `5*x1` or `param p := 6;`, NOT `6 \"euros\"`).\n"
            "- Parameters and variables both exist in this model. Declare them as the JSON says:\n"
            "  JSON `parameters` → AMPL `param`, JSON `variables` → AMPL `var`.\n"
            "  Do NOT rename a parameter to a variable.\n"
            "\n"
            "Valid example:\n"
            "param budget := 760000;\n"
            "param profit_condos := 0.5;\n"
            "param profit_detached := 1;\n"
            "var x_condos >= 0;\n"
            "var x_detached >= 20000;\n"
            "maximize TotalProfit: profit_condos * x_condos + profit_detached * x_detached;\n"
            "subject to Budget: x_condos + x_detached <= budget;\n"
            "subject to MinCondos: x_condos >= 0.2 * budget;"
        )
        self.inference_engine = self.Inf(self.system_prompt, self.model.local_path, self.model.weights_format, inference_device)

    def preprocess_user_input(self, opt_model :str, tips : CodeTips = None):
        if tips == None:
            return opt_model
        else:
            return (
                f"Optimization problem:\n{opt_model}\n"
                f"Previous code:\n{tips.previous_code}\n"
                f"Suggestions:\n{tips.suggestions}\n"
            )