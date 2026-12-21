from .stages.stage_01_modeler import STAGE_01_Modeler
from .stages.stage_02_coder import STAGE_02_Coder
from .stages.stage_03_runner import STAGE_03_Runner
from .stages.stage_04_advisor import STAGE_04_Advisor
from .stages.stage_05_interpreter import STAGE_05_Interpreter

from .ampl_runner import AmplRunResult
from .stages.utils import CodeTips

class Pipeline:
    def __init__(self, model, inference_engine_type = "openvino", inference_device = "CPU", 
                 solver = "highs", ampl_executable = "ampl", ampl_timeout_seconds = 30, coder_iterations = 10,
                 verbose = True):
        self.stage_1 = STAGE_01_Modeler(model, inference_engine_type, inference_device)
        self.stage_2 = STAGE_02_Coder(model, inference_engine_type, inference_device)
        self.stage_3 = STAGE_03_Runner(solver, ampl_executable, ampl_timeout_seconds)
        self.stage_4 = STAGE_04_Advisor()
        self.stage_5 = STAGE_05_Interpreter(model, inference_engine_type, inference_device)

        self.coder_iterations = coder_iterations
        self.verbose = verbose

    def coder_runner_advisor_loop(self, mathematical_model, code_tips : CodeTips):
        while True:
            assert code_tips.repeat_count < self.coder_iterations
            if self.verbose:
                print(f"[CODER-RUNNER-ADVISOR] Iteration number {code_tips.repeat_count}/{self.coder_iterations}")
            code = self.stage_2.simple_run(mathematical_model, code_tips)
            print(code)
            ampl_result = self.stage_3.run(code)
            code_tips = self.stage_4.run(ampl_result)
            if code_tips.is_success:
                if self.verbose:
                    print(f"[CODER-RUNNER-ADVISOR] SUCCESS")
                return ampl_result


    def run(self, task):
        ### STAGE 1 - MODELER
        mathematical_model, errors = self.stage_1.run_and_validate(task)
        if self.verbose:
            if errors:
                print(f"[STAGE 1 - Modeler] Errors: {errors}")
                for e in errors:
                    print(f"   - {e}")
                raise Exception("exceptions in STAGE 1 JSON creation")
            else:
                print(f"[STAGE 1 - Modeler] JSON OK")
        ### STAGE 2 - CODER
        code = self.stage_2.simple_run(mathematical_model, None)
        if self.verbose:
            print(f"[STAGE 2 - Coder] Code:\n{code}")
        ### STAGE 3 - RUNNER
        ampl_result = self.stage_3.run(code)
        if self.verbose:
            print(f"[STAGE 3 - Runner] Code run")
        ### STAGE 4 - ADVISOR
        code_tips = self.stage_4.run(ampl_result)
        if self.verbose:
            if code_tips.is_success:
                print(f"[STAGE 4 - Advisor] CODE OK")
            else:
                print(f"[STAGE 4 - Advisor] CODE to be corrected")
        if not code_tips.is_success:
            ampl_result = self.coder_runner_advisor_loop(mathematical_model, code_tips)
        ### STAGE 5 - INTERPRETER
        result = self.stage_5.simple_run(task, ampl_result)
        if self.verbose:
            print(f"[STAGE 5 - Interpreter] Result: {result}")

    def run_and_evaluate(self, task, iterations = 1):
        ### Evaluation metrics
        pipeline_mean_squared_error = 0
        modeler_success_rate = 0

        ### STAGE 1 - MODELER
        mathematical_model, errors = self.stage_1.run_and_validate(task)
