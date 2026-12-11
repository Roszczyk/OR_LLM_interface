from dataclasses import dataclass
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


_FENCED_BLOCK_RE = re.compile(
    r"```(?:[a-zA-Z0-9_-]*[ \t]*\r?\n)?(.*?)```",
    re.DOTALL,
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
) -> AmplRunResult:
    """
    Validate and solve an AMPL model using the local AMPL executable.

    Returns an AmplRunResult whose `success` is True only when AMPL parses,
    compiles, and invokes the solver without errors.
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
    run_lines.append("display solve_result, solve_result_num;")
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
        )

    return AmplRunResult(
        success=True,
        ampl_code=ampl_code,
        stdout=proc.stdout,
        stderr=proc.stderr,
        returncode=proc.returncode,
        error_message="",
    )
