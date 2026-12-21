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

def _extract_error_window(
    code: str,
    error_message: str,
    radius: int = 2,
) -> str:
    """Return a short line-numbered window around the failing AMPL line."""

    lines = code.splitlines()

    if not lines:
        return ""

    match = re.search(r"\bline\s+(\d+)\b", error_message)

    if match:
        err_line = int(match.group(1))
        start = max(1, err_line - radius)
        end = min(len(lines), err_line + radius)
    else:
        err_line = -1
        start = 1
        end = min(len(lines), 10)

    return "\n".join(
        f"{'-> ' if idx == err_line else '   '}{idx}: {lines[idx - 1]}"
        for idx in range(start, end + 1)
    )


def _normalize_code(code: str) -> str:
    return " ".join(code.split())


def _normalize_error(error_message: str) -> str:
    return re.sub(
        r"line \d+\s*\(offset \d+\):",
        "line N:",
        error_message,
    ).strip()


def _build_error_hint(
    error_message: str,
    failed_code: str,
) -> str:
    """Return a concise AMPL-specific hint tailored to the observed compiler error."""

    hints: list[str] = []
    lower_err = error_message.lower()

    model_part = re.split(
        r"(?m)^\s*data\s*;",
        failed_code,
        maxsplit=1,
    )[0]

    if not re.search(r"(?m)^\s*var\s+", model_part):
        hints.append(
            "Declare every decision variable with "
            "`var <name> >= 0;` before the objective and constraints."
        )

    if re.search(
        r"\bparam\s+\w+[^;\n]*:=\s*[-+]?\d+(?:\.\d+)?\s+[\"']",
        failed_code,
    ):
        hints.append(
            "Remove unit strings after numeric parameter values "
            "(write `param p := 6;`, NOT `param p := 6 \"euros\";`)."
        )

    if re.search(
        r"\bparam\s+\w+\s*:=\s*(?:\{|['\"A-Za-z])",
        model_part,
    ):
        hints.append(
            "Do not use `param cost := 'A' 5 ...;` or `{ 'A' 5 }` in model mode. "
            "Either inline the numbers directly (`5*x1 + 4*x2`) without `set`/`param`, "
            "or declare `param cost {S};` before `data;` and assign "
            "`param cost := A 5 B 4;` after `data;`."
        )

    if re.search(
        r"(?m)^\s*set\s+\w+\s*:=\s*[\"'][^;{}\n]+[\"']\s*;",
        model_part,
    ):
        hints.append(
            "In AMPL model mode, inline sets MUST use braces and commas: "
            "`set S := {'a', 'b'};` (not `set S := \"a\" \"b\";`), "
            "or put unbraced assignments after `data;` (or omit unused sets)."
        )

    if "is not defined" in lower_err:

        if re.search(r"\bsubject\s+to\b[^;]*\{", failed_code):
            hints.append(
                "Do not group constraints inside `{ ... }`; declare each "
                "constraint separately as `subject to Name: ...;`."
            )

        if (
            re.search(
                r"\bset\s+\w+\s*:=\s*[^'\"{;\n]",
                model_part,
            )
            or re.search(
                r"\[[A-Za-z_][A-Za-z0-9_]*\]",
                model_part,
            )
        ):
            hints.append(
                "In AMPL model mode, string elements must be quoted in braces "
                "(`set S := {'A', 'B'};`) and string subscripts must be quoted "
                "(`x['A']`), OR simplify by using scalar variables "
                "(`var x1 >= 0;`) and literal numbers."
            )

        if not hints:
            hints.append(
                "Ensure every symbol is declared before use, string literals "
                "in model mode are quoted ('A'), and constraints are not "
                "wrapped in `{ ... }`."
            )

    if "syntax error" in lower_err:

        if any(op in error_message for op in (">=", "<=", "==")):
            hints.append(
                "Every constraint MUST start with `subject to ConstraintName:` "
                "(e.g. `subject to TotalUnits: x1 + x2 >= 100;`)."
            )

        if (
            not re.search(
                r"\b(?:minimize|maximize)\b",
                model_part,
                re.IGNORECASE,
            )
            or (
                "sum {" in error_message
                and not any(op in error_message for op in (">=", "<=", "=="))
            )
        ):
            hints.append(
                "Every objective MUST start with `minimize Name:` or "
                "`maximize Name:` "
                "(e.g. `minimize TotalCost: 5*x1 + 4*x2;`)."
            )

        if not hints:
            hints.append(
                "Check for missing `;`, missing `minimize`/`subject to` headers, "
                "or simplify by declaring scalar variables (`var x1 >= 0;`) "
                "with literal numbers."
            )

    if "no value for" in lower_err or "already defined" in lower_err:
        hints.append(
            "Ensure every declared set/parameter has values (in `data;` or inline) "
            "and no symbol is declared twice."
        )

    if "missing an objective or constraints" in lower_err:
        hints.append(
            "Do not simplify the model. Translate the JSON faithfully: declare "
            "every parameter as `param`, every variable as `var`, then write "
            "exactly one `minimize`/`maximize` and every `subject to` constraint "
            "from the JSON. A file with only `var` lines is invalid."
        )

    if not hints:
        return ""

    return "Hint:\n- " + "\n- ".join(hints) + "\n\n"


def _looks_like_a_model(ampl_code: str) -> bool:
    """True iff the AMPL code contains an objective AND at least one constraint."""

    has_obj = bool(
        re.search(
            r"(?m)^\s*(?:minimize|maximize)\b",
            ampl_code,
        )
    )

    has_con = bool(
        re.search(
            r"(?m)^\s*subject\s+to\b",
            ampl_code,
        )
    )

    return has_obj and has_con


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