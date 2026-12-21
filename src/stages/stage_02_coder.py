
from .stage import StageLLM
from .utils import CodeTips
from ..model_serving import ModelStruct

class STAGE_02_Coder(StageLLM):
    def __init__(self, model : ModelStruct, 
                inference_engine_type : str = "openvino", 
                inference_device : str = "CPU"):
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
        super().__init__(model, inference_engine_type, inference_device)
        self.inference_engine = self.Inf(self.system_prompt, self.model.local_path, self.model.weights_format, inference_device)
        self.retry_temperature = None

    def postprocess_user_input(self, opt_model :str, tips : CodeTips = None):
        init_prompt = f"optimization problem:\n{opt_model}"
        if tips == None:
            messages = [{"role": "user", "content": init_prompt}]
            self.retry_temperature = None
        else:
            repeat_note = (
                "IMPORTANT: You repeated the same mistake as an earlier attempt. "
                "Do NOT repeat the previous pattern—change the AMPL syntax causing the error "
                "(for example, fix string quoting/`data;` syntax, remove unit strings, "
                "or use simple scalar variables like `var x1 >= 0;`).\n\n"
                if tips.is_repeated
                else ""
            )
            messages = [
                {"role": "user", "content": init_prompt},
                {"role": "assistant", "content": tips.previous_code},
                {
                    "role": "user",
                    "content": (
                        f"{repeat_note}"
                        "The previous AMPL model failed during execution.\n\n"
                        "Your task is to correct the previous model while preserving "
                        "the original optimization problem.\n\n"
                        f"ADVISOR SUGGESTIONS:\n{tips.suggestions}\n\n"
                        "IMPORTANT RULES:\n"
                        "- Preserve all original parameters, variables, bounds and constraints.\n"
                        "- Do not change numeric values or the meaning of the optimization problem.\n"
                        "- Fix the reported AMPL syntax or execution errors.\n"
                        "- Do not introduce assumptions or additional constraints.\n"
                        "- Output ONLY the complete corrected AMPL model, without explanations "
                        "or Markdown code fences."
                    ),
                },
            ]
            self.retry_temperature = min(0.7 + 0.1 * tips.repeat_count, 1.0)
        return messages

    def simple_run(self, opt_model : str, tips : CodeTips = None, max_new_tokens=2000):
        raw_reply = self.inference_engine.run_chat(
            self.postprocess_user_input(opt_model, tips),
            max_new_tokens=max_new_tokens,
            temperature=self.retry_temperature,
        )
        return raw_reply