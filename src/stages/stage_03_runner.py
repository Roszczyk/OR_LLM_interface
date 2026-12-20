from .stage import Stage

from ..ampl_runner import run_ampl_code, AmplRunResult

class STAGE_03_Runner(Stage):
    def __init__(self, solver: str = "highs", ampl_executable: str = "ampl", timeout_seconds: int = 30,):
        self.solver = solver
        self.ampl_executable = ampl_executable
        self.timeout_seconds = timeout_seconds
        self.was_last_run_success = None

    def run(self, ampl_code : str) -> AmplRunResult:
        ampl_code = self.postprocess_user_input(ampl_code)
        result_running = run_ampl_code(
            ampl_code,
            solver=self.solver,
            ampl_executable=self.ampl_executable,
            timeout_seconds=self.timeout_seconds,
        )
        self.was_last_run_success = result_running.success
        return result_running

    def check_for_success(self):
        return self.was_last_run_success
        