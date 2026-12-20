from model_serving import ModelStruct, OV_Local_Inference
from tasks_library.task_util import Task
from semantic_validator import ModellerSemanticValidator
from tasks_library.NLP4LP import NLP4LP_EASY
from or_stages import stage_model_task, stage_define_ampl, stage_validate_model

from pathlib import Path

CONTEXT_DIR = Path(__file__).parent

models = dict({
    # "TinyLlama-1.1B_int4" : ModelStruct("TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    #                                     CONTEXT_DIR / "models/TinyLlama_1_1b_v1_ov",
    #                                     "int4"),
    "Qwen2" : ModelStruct("Qwen/Qwen2-7B-Instruct",
                                    CONTEXT_DIR / "models/Qwen2", 
                                    "fp16")
})

def run(models : dict[str, ModelStruct], tasks : dict[str, Task], inf_device : str = "CPU"):
    # COLLECT ALL MODELS
    print("[ INFO ] Collecting all the models...")
    for m in list(models.keys()):
        if not models[m].enable_model():
            models.pop(m)

    inference_engines = {}
    for m in models.keys():
        inference_engines[m] = OV_Local_Inference(None, models[m].local_path, models[m].weights_format, inf_device)

    semantic_validator = ModellerSemanticValidator()

    # CHECK ALL TASKS
    for i, t in enumerate(tasks.keys()):
        if i == 2:
            break
        print(f"=== TASK {t} ===")
        task_obj = tasks[t]

        for m in inference_engines.keys():
            raw_json, json_errors = stage_model_task(tasks[t].task, inference_engines[m])
            if json_errors:
                print(f"[{m}] Stage-1 JSON invalid for task {t}:")
                for e in json_errors:
                    print(f"   - {e}")
                continue

            print(f"[{m}] Stage-1 JSON OK.")

            print("Running Gemini semantic check...")
            sem_result = stage_validate_model(
                modeller_output=raw_json,
                parameters_json=task_obj.params,
                problem_info_json=task_obj.problem_info,
                problem_description=task_obj.task,
                validator=semantic_validator,
            )
            if not sem_result.is_valid:
                print(f"[{m}] Stage-1 semantic validation FAILED for task {t}: {sem_result.summary}")
                for issue in sem_result.issues:
                    print(f"   - [{issue.severity.upper()}][{issue.category}] {issue.message}")
                continue

            print(f"[{m}] Stage-1 semantic validation OK ({sem_result.summary}).")

            ampl_model = stage_define_ampl(inference_engines[m], raw_json)
            print(f"==> {m} prepared AMPL model for task {t}:")
            print(ampl_model)


if __name__ == "__main__":
    run(models, NLP4LP_EASY, "GPU")