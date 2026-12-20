
import re

from ampl_runner import run_ampl_code, AmplRunResult
from model_serving import Inference, PyTorch_CUDA_Inference
from model_schema import ModelSchemaValidator
from semantic_validator import (
    ModellerSemanticValidator,
    SemanticValidationResult,
)


_validator = ModelSchemaValidator()


def stage_model_task(
    task: str,
    inference_engine: Inference,
    max_new_tokens: int = 2000,
):
    system_prompt = """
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

    user_prompt = (
        f"### OPTIMIZATION PROBLEM ###\n"
        f"{task}\n"
        f"### END ###\n"
    )

    inference_engine.set_sys_prompt(system_prompt)

    reply = inference_engine.run_inference(
        user_prompt,
        max_new_tokens,
    )

    _parsed, errors = _validator.validate(reply)

    return reply, errors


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


def stage_define_ampl(
    inference_engine: Inference,
    task: str,
    max_new_tokens: int = 2000,
    max_attempts: int = 10,
    solver: str = "highs",
    ampl_executable: str = "ampl",
    timeout_seconds: int = 30,
) -> AmplRunResult:
    """
    Generate an AMPL model for `task` and iteratively fix solver/compiler errors.

    Runs up to `max_attempts` iterations against the local AMPL executable.
    Returns the `AmplRunResult` as soon as the model compiles and runs cleanly,
    or the final attempt's `AmplRunResult` if all attempts fail.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    system_prompt = (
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

    inference_engine.set_sys_prompt(system_prompt)

    initial_prompt = f"Optimization problem:\n{task}\n"
    last_ampl_code = ""
    last_error = ""
    last_result: AmplRunResult | None = None

    seen_failed_codes: set[str] = set()
    seen_errors: set[str] = set()
    repeat_count = 0
    repeated = False

    for attempt in range(1, max_attempts + 1):
        if attempt == 1:
            messages = [{"role": "user", "content": initial_prompt}]
            retry_temperature = None
        else:
            repeat_note = (
                "IMPORTANT: You repeated the same mistake as an earlier attempt. "
                "Do NOT repeat the previous pattern—change the AMPL syntax causing the error "
                "(for example, fix string quoting/`data;` syntax, remove unit strings, "
                "or use simple scalar variables like `var x1 >= 0;`).\n\n"
                if repeated
                else ""
            )
            error_window = _extract_error_window(last_ampl_code, last_error)
            error_hint = _build_error_hint(last_error, last_ampl_code)
            messages = [
                {"role": "user", "content": initial_prompt},
                {"role": "assistant", "content": last_ampl_code},
                {
                    "role": "user",
                    "content": (
                        f"{repeat_note}"
                        "The AMPL model above failed when executed locally.\n"
                        f"Failing section:\n{error_window}\n\n"
                        f"Error from AMPL / solver:\n{last_error}\n\n"
                        f"{error_hint}"
                        "Fix the AMPL model so that it compiles and runs without errors. "
                        "Output ONLY the corrected AMPL model."
                    ),
                },
            ]
            retry_temperature = min(0.7 + 0.1 * repeat_count, 1.0)

        raw_reply = inference_engine.run_chat(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=retry_temperature,
        )
        result = run_ampl_code(
            raw_reply,
            solver=solver,
            ampl_executable=ampl_executable,
            timeout_seconds=timeout_seconds,
        )

        candidate_code = result.ampl_code or raw_reply
        if result.success and not _looks_like_a_model(result.ampl_code or ""):
            result = AmplRunResult(
                success=False,
                ampl_code=candidate_code,
                stdout=result.stdout,
                stderr=result.stderr,
                returncode=result.returncode,
                error_message=(
                    "model.ampl: model is missing an objective or constraints. "
                    "Every AMPL model MUST contain exactly one `minimize`/`maximize` "
                    "and at least one `subject to ...;` statement."
                ),
            )

        if result.success:
            print(
                f"[stage_define_ampl] Compiled successfully "
                f"on attempt {attempt}/{max_attempts}."
            )
            print(
                f"[stage_define_ampl] Solver status: {result.solve_result} "
                f"(code={result.solve_result_num})"
            )
            if result.solve_message:
                print(f"[stage_define_ampl] Solver message: {result.solve_message}")
            if result.objectives:
                for obj_name, obj_val in result.objectives.items():
                    print(f"[stage_define_ampl] Objective {obj_name} = {obj_val}")
            else:
                print("[stage_define_ampl] Objective: none")
            if result.variables:
                print("[stage_define_ampl] Variables:")
                for var_name, var_val in result.variables.items():
                    print(f"  {var_name} = {var_val}")
            else:
                print("[stage_define_ampl] Variables: none")
            return result

        norm_code = _normalize_code(candidate_code)
        norm_error = _normalize_error(result.error_message)
        repeated = norm_code in seen_failed_codes or norm_error in seen_errors
        if repeated:
            repeat_count += 1
        seen_failed_codes.add(norm_code)
        seen_errors.add(norm_error)

        last_result = result
        last_ampl_code = candidate_code
        last_error = result.error_message

        header = f"[stage_define_ampl] Attempt {attempt}/{max_attempts} failed"
        if result.solve_result is not None:
            header += (
                f" (solve_result={result.solve_result}, code={result.solve_result_num}"
            )
            if result.solve_message:
                header += f", {result.solve_message}"
            header += ")"
        print(f"{header}:\n{last_error}")

    print(
        f"[stage_define_ampl] Warning: failed to compile AMPL model after "
        f"{max_attempts} attempts."
    )
    if last_result is None:
        return AmplRunResult(
            success=False,
            ampl_code=last_ampl_code,
            stdout="",
            stderr="",
            returncode=None,
            error_message=last_error or "Failed to generate an AMPL model.",
        )
    return last_result


def stage_validate_model(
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


# MANUAL TESTING
if __name__ == "__main__":

    from main import models
    from model_serving import OV_Local_Inference
    from tasks_library.linear_programming import LP_TASKS_COLLECTION

    task = LP_TASKS_COLLECTION["minimize_retail_store_simple"].task
    params = LP_TASKS_COLLECTION["minimize_retail_store_simple"].params

    model = models["Qwen2-5"]

    if not model.enable_model():
        raise RuntimeError(f"Failed to download {model.hf_name}")

    inference_engine = OV_Local_Inference(
        None,
        model.local_path,
        "i8",
        "GPU",
    )

    # inference_engine = PyTorch_CUDA_Inference(
    #         system_prompt=None,
    #         model_path=model.hf_name,
    #         weights_format=model.weights_format
    # )

    print("=== STAGE 1: CREATE MATH MODEL ===")

    raw_json, json_errors = stage_model_task(
        task,
        inference_engine,
    )

    print(raw_json)

    for e in json_errors:
        print(f"  ! {e}")

    is_valid = stage_validate_model(
        modeller_output=raw_json,
        parameters_json=params,
        problem_description=task,
    ).is_valid

    print(
        "Modeller output was marked as:",
        "valid" if is_valid else "invalid",
    )

    print("=== STAGE 2: DEFINE AMPL ===")

    
    result = stage_define_ampl(inference_engine, raw_json)

    print(result)
