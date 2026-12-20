from dataclasses import dataclass, field
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


@dataclass
class AmplRunResult:
    """Outcome of compiling and running an AMPL model locally."""

    success: bool
    ampl_code: str
    stdout: str
    stderr: str
    returncode: int | None
    error_message: str
    solve_result: str | None = None
    solve_result_num: int | None = None
    solve_message: str = ""
    objective_name: str | None = None
    objective_value: float | None = None
    objectives: dict[str, float] = field(default_factory=dict)
    variables: dict[str, float] = field(default_factory=dict)


@dataclass
class _ParsedAmplOutput:
    solve_result: str | None = None
    solve_result_num: int | None = None
    solve_message: str = ""
    objective_name: str | None = None
    objective_value: float | None = None
    objectives: dict[str, float] = field(default_factory=dict)
    variables: dict[str, float] = field(default_factory=dict)


_FENCED_BLOCK_RE = re.compile(
    r"```(?:[a-zA-Z0-9_-]*[ \t]*\r?\n)?(.*?)```",
    re.DOTALL,
)

_OBJ_PREFIX = "__AMPL_OBJ__\t"
_VAR_PREFIX = "__AMPL_VAR__\t"

_SOLVE_RESULT_RE = re.compile(
    r"^\s*solve_result\s*=\s*['\"]?([^'\"\r\n]+?)['\"]?\s*$",
    re.MULTILINE,
)
_SOLVE_RESULT_NUM_RE = re.compile(
    r"^\s*solve_result_num\s*=\s*(-?\d+)\s*$",
    re.MULTILINE,
)
_SOLVE_MSG_RE = re.compile(
    r"^__AMPL_MSG_START__\r?\n(.*?)\r?\n__AMPL_MSG_END__$",
    re.DOTALL | re.MULTILINE,
)

_AMPL_ERROR_PATTERNS = [
    re.compile(r"\bsyntax error\b", re.IGNORECASE),
    re.compile(r"^context:", re.IGNORECASE | re.MULTILINE),
    re.compile(r"\bError executing\b", re.IGNORECASE),
    re.compile(r"\berror processing\b", re.IGNORECASE),
    re.compile(r"\bis not defined\b", re.IGNORECASE),
    re.compile(r"\balready defined\b", re.IGNORECASE),
    re.compile(r"\bno value for\b", re.IGNORECASE),
    re.compile(r"\b(?:can't|cannot) (?:open|find)\b", re.IGNORECASE),
    re.compile(r"\bbailing out\b|\babandoned\b", re.IGNORECASE),
    re.compile(r"\bline \d+\s*\(offset \d+\):", re.IGNORECASE),
    re.compile(r"\bNo variables declared\b", re.IGNORECASE),
    re.compile(r"\b(?:invalid|bad) subscript\b", re.IGNORECASE),
    re.compile(r"\bexit value [1-9]\d*\b", re.IGNORECASE),
    re.compile(r"\bsolve_result\s*=\s*failure\b", re.IGNORECASE),
    re.compile(r"\bsolve_result_num\s*=\s*(?:[5-9]\d{2}|-1)\b", re.IGNORECASE),
    re.compile(r"\bsolver\b.*\bnot found\b", re.IGNORECASE),
    re.compile(r"\blicense\b.*\b(?:expired|invalid|error|exceeded)\b", re.IGNORECASE),
]


def extract_ampl_code(raw_response: str) -> str:
    """Extract AMPL source from an LLM reply, stripping markdown fences if present."""
    blocks = [match.strip() for match in _FENCED_BLOCK_RE.findall(raw_response)]
    non_empty_blocks = [block for block in blocks if block]
    if non_empty_blocks:
        return "\n\n".join(non_empty_blocks)
    return raw_response.strip()


def _strip_ampl_comments(code: str) -> str:
    """Remove # line comments and /* ... */ block comments for directive inspection."""
    no_block = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
    return re.sub(r"#.*", "", no_block)


def find_ampl_errors(output: str) -> list[str]:
    """Return matching error lines/indicators from combined AMPL stdout and stderr."""
    matched: list[str] = []
    for pattern in _AMPL_ERROR_PATTERNS:
        if pattern.search(output):
            matched.append(pattern.pattern)
    return matched


def _parse_ampl_results(stdout: str) -> _ParsedAmplOutput:
    """Extract solve status, message, objectives, and variable values from AMPL stdout."""
    solve_result_matches = _SOLVE_RESULT_RE.findall(stdout)
    solve_result = solve_result_matches[-1].strip() if solve_result_matches else None

    solve_num_matches = _SOLVE_RESULT_NUM_RE.findall(stdout)
    solve_result_num = int(solve_num_matches[-1]) if solve_num_matches else None

    solve_msg_matches = _SOLVE_MSG_RE.findall(stdout)
    solve_message = solve_msg_matches[-1].strip() if solve_msg_matches else ""

    objectives: dict[str, float] = {}
    variables: dict[str, float] = {}

    for line in stdout.splitlines():
        if line.startswith(_OBJ_PREFIX):
            payload = line[len(_OBJ_PREFIX):]
            if "\t" in payload:
                name, val_str = payload.rsplit("\t", 1)
                try:
                    objectives[name.strip()] = float(val_str.strip())
                except ValueError:
                    pass
        elif line.startswith(_VAR_PREFIX):
            payload = line[len(_VAR_PREFIX):]
            if "\t" in payload:
                name, val_str = payload.rsplit("\t", 1)
                try:
                    variables[name.strip()] = float(val_str.strip())
                except ValueError:
                    pass

    objective_name: str | None = None
    objective_value: float | None = None
    if objectives:
        objective_name, objective_value = next(iter(objectives.items()))

    return _ParsedAmplOutput(
        solve_result=solve_result,
        solve_result_num=solve_result_num,
        solve_message=solve_message,
        objective_name=objective_name,
        objective_value=objective_value,
        objectives=objectives,
        variables=variables,
    )


def _resolve_ampl_executable(ampl_executable: str) -> str:
    resolved = shutil.which(ampl_executable)
    if resolved:
        return resolved
    candidate = Path(ampl_executable)
    if candidate.is_file():
        return str(candidate)
    raise FileNotFoundError(
        f"AMPL executable '{ampl_executable}' was not found in PATH or as a file."
    )


def run_ampl_code(
    raw_ampl_output: str,
    solver: str = "highs",
    ampl_executable: str = "ampl",
    timeout_seconds: int = 30,
    max_error_chars: int = 2000,
    include_variables: bool = True,
) -> AmplRunResult:
    """
    Validate and solve an AMPL model using the local AMPL executable.

    Returns an AmplRunResult whose `success` is True only when AMPL parses,
    compiles, and invokes the solver without errors, populated with the parsed
    solve status, objective value(s), and variable values.
    """
    ampl_code = extract_ampl_code(raw_ampl_output)
    if not ampl_code:
        return AmplRunResult(
            success=False,
            ampl_code="",
            stdout="",
            stderr="",
            returncode=None,
            error_message="No AMPL code was found in the response.",
        )

    ampl_bin = _resolve_ampl_executable(ampl_executable)
    code_without_comments = _strip_ampl_comments(ampl_code)
    has_solve = bool(re.search(r"\bsolve\s*;", code_without_comments))

    run_lines = [
        f"option solver {solver};",
        'include "model.ampl";',
    ]
    if not has_solve:
        run_lines.extend(["model;", "solve;"])
    run_lines.extend(
        [
            "display solve_result, solve_result_num;",
            'printf "\\n__AMPL_MSG_START__\\n%s\\n__AMPL_MSG_END__\\n", solve_message;',
            "if solve_result_num >= 0 and (solve_result_num < 200 or (solve_result_num >= 400 and solve_result_num < 500)) then {",
            "    for {__ar_i in 1.._nobjs} {",
            '        printf "__AMPL_OBJ__\\t%s\\t%.15g\\n", _objname[__ar_i], _obj[__ar_i];',
            "    }",
        ]
    )
    if include_variables:
        run_lines.extend(
            [
                "    for {__ar_j in 1.._nvars} {",
                '        printf "__AMPL_VAR__\\t%s\\t%.15g\\n", _varname[__ar_j], _var[__ar_j];',
                "    }",
            ]
        )
    run_lines.append("}")
    run_script = "\n".join(run_lines) + "\n"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        (tmp_path / "model.ampl").write_text(ampl_code + "\n", encoding="utf-8")
        (tmp_path / "run.ampl").write_text(run_script, encoding="utf-8")

        try:
            proc = subprocess.run(
                [ampl_bin, "run.ampl"],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", errors="replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", errors="replace")
            return AmplRunResult(
                success=False,
                ampl_code=ampl_code,
                stdout=stdout,
                stderr=stderr,
                returncode=None,
                error_message=f"AMPL execution timed out after {timeout_seconds} seconds.",
            )

    combined_parts = [part.strip() for part in (proc.stdout, proc.stderr) if part and part.strip()]
    combined_output = "\n".join(combined_parts)
    error_matches = find_ampl_errors(combined_output)
    parsed = _parse_ampl_results(proc.stdout)

    if proc.returncode != 0 or error_matches:
        error_detail = combined_output or f"AMPL exited with return code {proc.returncode}."
        if len(error_detail) > max_error_chars:
            error_detail = error_detail[:max_error_chars] + "\n...[truncated]"
        return AmplRunResult(
            success=False,
            ampl_code=ampl_code,
            stdout=proc.stdout,
            stderr=proc.stderr,
            returncode=proc.returncode,
            error_message=error_detail,
            solve_result=parsed.solve_result,
            solve_result_num=parsed.solve_result_num,
            solve_message=parsed.solve_message,
            objective_name=parsed.objective_name,
            objective_value=parsed.objective_value,
            objectives=parsed.objectives,
            variables=parsed.variables,
        )

    return AmplRunResult(
        success=True,
        ampl_code=ampl_code,
        stdout=proc.stdout,
        stderr=proc.stderr,
        returncode=proc.returncode,
        error_message="",
        solve_result=parsed.solve_result,
        solve_result_num=parsed.solve_result_num,
        solve_message=parsed.solve_message,
        objective_name=parsed.objective_name,
        objective_value=parsed.objective_value,
        objectives=parsed.objectives,
        variables=parsed.variables,
    )