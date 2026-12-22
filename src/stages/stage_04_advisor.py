import re

from .stage import Stage
from .utils import CodeTips

from ..ampl_runner import AmplRunResult

class STAGE_04_Advisor(Stage):
    def __init__(self):
        self.iteration = 0
        self.seen_failed_codes = set()
        self.seen_errors = set()
        self.repeat_count = 0
        self.repeated = False

    def reset(self):
        self.iteration = 0
        self.seen_failed_codes.clear()
        self.seen_errors.clear()
        self.repeat_count = 0
        self.repeated = False

    def run(self, ampl_result : AmplRunResult) -> CodeTips:
        self.iteration += 1
        code = ampl_result.ampl_code

        if ampl_result.success:
            return CodeTips(True, code, "", self.repeat_count, self.iteration)

        error = ampl_result.error_message

        norm_code = _normalize_code(code)
        norm_error = _normalize_error(error)

        self.repeated = (
            norm_code in self.seen_failed_codes
            or norm_error in self.seen_errors
        )
        if self.repeated:
            self.repeat_count += 1
        self.seen_failed_codes.add(norm_code)
        self.seen_errors.add(norm_error)

        error_window = _extract_error_window(code, error)
        error_hint = _build_error_hint(error, code)

        suggestions = []

        if error_window:
            suggestions.append(
                f"Review the following section of the AMPL code:\n{error_window}"
            )

        if error_hint:
            suggestions.append(error_hint.strip())

        if not _looks_like_a_model(code):
            suggestions.append(
                "The model must contain exactly one objective "
                "(`minimize` or `maximize`) and at least one constraint "
                "(`subject to`)."
            )

        if ampl_result.solve_message:
            suggestions.append(
                f"Solver message: {ampl_result.solve_message}"
            )

        if not suggestions:
            suggestions.append(
                "Review the AMPL execution error and correct the model accordingly:\n"
                f"{error}"
            )

        return CodeTips(False, code, "\n".join(suggestions), self.repeat_count, self.iteration)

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