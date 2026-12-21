from .stage import Stage
from .utils import CodeTips, _build_error_hint, _extract_error_window, _looks_like_a_model, _normalize_code, _normalize_error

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
            return CodeTips(True, code, "")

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

        return CodeTips(False, code, "\n".join(suggestions), self.repeat_count)