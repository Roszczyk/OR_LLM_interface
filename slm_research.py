from src.model_serving import ModelStruct
from src.pipeline import Pipeline
from src.evaluation_layer import Evaluation
from tasks_library.task_util import Task
from tasks_library.NLP4LP import NLP4LP_EASY

from pathlib import Path
import datetime
import json

CONTEXT_DIR = Path(__file__).parent

CODER_MAX_ATTEMPTS = 10
SINGLE_TASK_ITERATIONS = 5

MODELS = dict({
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

def run_slm_research(models : dict[str, ModelStruct], tasks : dict[str, Task], inf_device : str = "CPU", single_task_iterations = 5):
    print("[ INFO ] Collecting all the models...")
    for m in list(models.keys()):
        if not models[m].enable_model():
            models.pop(m)

    general_evaluation = Evaluation(CODER_MAX_ATTEMPTS)
    
    model_metrics_dict = dict()

    for m in models.keys():
        print(f"---- MODEL: {m} \t ----")
        per_model_evaluation = Evaluation(CODER_MAX_ATTEMPTS)
        model_pipeline = Pipeline(models[m], inference_device=inf_device, inference_engine_type="openvino")
        tasks_metrics_dict = dict()
        for t in tasks.keys():
            per_task_evaluation = model_pipeline.run_and_evaluate(tasks[t], iterations = single_task_iterations)
            tasks_metrics_dict[t] = per_task_evaluation.get_evaluation_metrics()
            per_model_evaluation.add_other_container(per_task_evaluation)
        general_evaluation.add_other_container(per_model_evaluation)
        evaluation_to_save = per_model_evaluation.get_evaluation_metrics()
        print(evaluation_to_save)
        evaluation_to_save["per_task"] = tasks_metrics_dict
        model_metrics_dict[m] = evaluation_to_save

    general_evaluation_to_save = general_evaluation.get_evaluation_metrics()
    print("-----------------------------------------")
    print("GENERAL EVALUATION:")
    print(general_evaluation_to_save)
    print("-----------------------------------------")

    general_evaluation_to_save["per_model"] = model_metrics_dict

    with open(CONTEXT_DIR / f"evaluation_{datetime.datetime.now().strftime("%Y-%m-%d-%H-%M")}.json", "w") as f:
        json.dump(general_evaluation_to_save, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    tasks = NLP4LP_EASY
    tasks_subset = dict(list(tasks.items())[:2])
    run_slm_research(MODELS, tasks_subset, "GPU", SINGLE_TASK_ITERATIONS)

    