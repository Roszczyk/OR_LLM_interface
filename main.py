from src.model_serving import ModelStruct
from tasks_library.task_util import Task
from tasks_library.NLP4LP import NLP4LP_EASY

from src.pipeline import Pipeline

from pathlib import Path

CONTEXT_DIR = Path(__file__).parent

models = dict({
    "Qwen2-5" : ModelStruct("Qwen/Qwen2.5-7B-Instruct",
                                    CONTEXT_DIR / "models/Qwen2-5", 
                                    "int4"),
    # "Phi3_5_4B" : ModelStruct("microsoft/Phi-3.5-mini-instruct",
    #                                     CONTEXT_DIR / "models/Phi3_5", 
    #                                     "fp16"),
    # "Mistral12B" : ModelStruct("mistralai/Mistral-Nemo-Instruct-2407", 
    #                                 CONTEXT_DIR / "models/mistral_nemo",
    #                                 "int4"),
    # "Bielik7B" : ModelStruct("speakleash/Bielik-Minitron-7B-v3.0-Instruct",
    #                                 CONTEXT_DIR / "models/bielik_minitron",
    #                                 "int4"),
    # "LLama8B" : ModelStruct("meta-llama/Llama-3.1-8B-Instruct",
    #                                     CONTEXT_DIR / "models/llama_3-1",
    #                                   "int4")
})

def run(models : dict[str, ModelStruct], tasks : dict[str, Task], inf_device : str = "CPU"):
    # COLLECT ALL MODELS
    print("[ INFO ] Collecting all the models...")
    # for m in list(models.keys()):
    #     if not models[m].enable_model():
    #         models.pop(m)

    # inference_engines = {}
    # for m in models.keys():
    #     inference_engines[m] = OV_Local_Inference(None, models[m].local_path, models[m].weights_format, inf_device)
    #     # inference_engines[m] = PyTorch_CUDA_Inference(None, models[m].hf_name, models[m].weights_format)

    # semantic_validator = ModellerSemanticValidator()

    # # CHECK ALL TASKS
    # for i, t in enumerate(tasks.keys()):
    #     if i == 2:
    #         break
    #     print(f"=== TASK {t} ===")
    #     task_obj = tasks[t]

    #     for m in inference_engines.keys():
    #         modeler = STAGE_01_Modeler(models[m], "openvino", "GPU")
    #         raw_json, json_errors = modeler.run_and_validate(tasks[t].task)
    #         if json_errors:
    #             print(f"[{m}][Stage 1] JSON invalid for task {t}:")
    #             for e in json_errors:
    #                 print(f"   - {e}")
    #             continue
    #         print(f"[{m}] Stage-1 JSON OK.")

    #         print("Running Gemini semantic check...")
    #         sem_result = stage_validate_model(
    #             modeller_output=raw_json,
    #             parameters_json=task_obj.params,
    #             problem_info_json=task_obj.problem_info,
    #             problem_description=task_obj.task,
    #             validator=semantic_validator,
    #         )
    #         if not sem_result.is_valid:
    #             print(f"[{m}] Stage-1 semantic validation FAILED for task {t}: {sem_result.summary}")
    #             for issue in sem_result.issues:
    #                 print(f"   - [{issue.severity.upper()}][{issue.category}] {issue.message}")
    #             continue

    #         print(f"[{m}] Stage-1 semantic validation OK ({sem_result.summary}).")

    #         ampl_model = stage_define_ampl(inference_engines[m], raw_json)
    #         print(f"==> {m} prepared AMPL model for task {t}:")
    #         print(ampl_model)


if __name__ == "__main__":
    # run(models, NLP4LP_EASY, "GPU")
    qwen_pipeline = Pipeline(models["Qwen2-5"], inference_device="GPU", inference_engine_type="openvino")
    # qwen_pipeline.run(NLP4LP_EASY[list(NLP4LP_EASY.keys())[0]].task)
    ev_c = qwen_pipeline.run_and_evaluate(NLP4LP_EASY[list(NLP4LP_EASY.keys())[0]])
    print(ev_c.get_evaluation_metrics())


