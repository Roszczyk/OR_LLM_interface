from .stages.stage_01_modeler import STAGE_01_Modeler
from .stages.stage_02_coder import STAGE_02_Coder
from .stages.stage_03_runner import STAGE_03_Runner
from .stages.stage_04_advisor import STAGE_04_Advisor
from .stages.stage_05_interpreter import STAGE_05_Interpreter

from .stages.utils import CodeTips
from .evaluation_layer import Evaluation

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
            assert code_tips.iteration < self.coder_iterations, f"Coder couldn't write a compilable code in {code_tips.iteration} attempts"
            if self.verbose:
                print(f"[CODER-RUNNER-ADVISOR] Iteration number {code_tips.iteration}/{self.coder_iterations}")
            code = self.stage_2.simple_run(mathematical_model, code_tips)
            ampl_result = self.stage_3.run(code)
            code_tips = self.stage_4.run(ampl_result)
            if code_tips.is_success:
                if self.verbose:
                    print(f"[CODER-RUNNER-ADVISOR] SUCCESS")
                return ampl_result, code_tips


    def run(self, task : str):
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
            ampl_result, code_tips = self.coder_runner_advisor_loop(mathematical_model, code_tips)
        ### STAGE 5 - INTERPRETER
        result = self.stage_5.simple_run(task, ampl_result)
        if self.verbose:
            print(f"[STAGE 5 - Interpreter] Result: {result}")
        return result

    def reset_stages_data(self):
        self.stage_4.reset()

    def run_and_evaluate(self, task, iterations = 1):
        # task needs to be Task object, but I can't add it in definition, because of imports issue
        solution_objective = task.solution.objective
        task = task.task
        if self.verbose:
            print(f"[NEW TASK] TASK: {task}")
        evaluation_container = Evaluation(self.coder_iterations, self.verbose)
        for i in range(iterations):
            try:
                ### STAGE 1 - MODELER
                mathematical_model, errors = self.stage_1.run_and_validate(task)
                evaluation_container.add_modeler_success_count(task, mathematical_model)
                ### STAGE 2 - CODER
                code = self.stage_2.simple_run(mathematical_model, None)
                ### STAGE 3 - RUNNER
                ampl_result = self.stage_3.run(code)
                ### STAGE 4 - ADVISOR
                code_tips = self.stage_4.run(ampl_result)
                if not code_tips.is_success:
                    ampl_result, code_tips = self.coder_runner_advisor_loop(mathematical_model, code_tips)
                evaluation_container.add_coder_iterations(code_tips.is_success, code_tips.iteration)
                ### STAGE 5 - INTERPRETER
                interpreter_output = self.stage_5.simple_run(task, ampl_result)
                evaluation_container.add_interpreter_success_count(task, ampl_result, interpreter_output)
                evaluation_container.add_pipeline_absolute_errors(solution_objective, ampl_result)
            except Exception as e:
                print("EXCEPTION HAPPENED: ", e)
                evaluation_container.add_run(False)
            self.reset_stages_data()
            evaluation_container.add_run(True)
        return evaluation_container
        