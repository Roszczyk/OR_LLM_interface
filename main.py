from model_serving import ModelStruct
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

def run(models : dict[str, ModelStruct], tasks : dict[str, Task]):
    # COLLECT ALL MODELS
    print("[ INFO ] Collecting all the models...")
    for m in list(models.keys()):
        if not models[m].enable_model():
            models.pop(m)

    # CHECK ALL TASKS
    for i, t in enumerate(tasks.keys()):
        if i == 2:
            break
        print(f"=== TASK {t} ===")
        for m in models.keys():
            raw_json, json_errors = stage_model_task(models[m], tasks[t].task)
            if json_errors:
                print(f"[{m}] Stage-1 JSON invalid for task {t}:")
                for e in json_errors:
                    print(f"   - {e}")
                continue

            print(f"[{m}] Stage-1 JSON OK.")
            ampl_model = stage_define_ampl(models[m], raw_json)
            print(f"==> {m} prepared AMPL model for task {t}:")
            print(ampl_model)


if __name__ == "__main__":
    run(models, NLP4LP_EASY)