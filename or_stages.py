from model_serving import OV_Local_Inference, ModelStruct

def stage_validate_task(model : ModelStruct, task : str, params : str, max_new_tokens = 2000):
    system_prompt = """
You convert word problems into optimization-model JSON.

OUTPUT (exactly these six keys, in order — nothing else):
{"linearity": "...", "parameters": [...], "sets": [...],
"variables": [...], "constraints": [...], "objective": {...}}

Do NOT include a "task" key. Do NOT wrap in "expectedOutput".
Do NOT use markdown code fences. Output raw JSON only.

FIELD SHAPES (see examples below for details):

set: {"symbol","description","values"}
parameter: {"symbol","type","index_sets","index_names","description", "domain","unit","value"} value = number | {label:num} | {row:{col:num}}
variable: {"symbol","type","index_sets","index_names","description", "unit","lower_bound","upper_bound"}
constraint: {"name","description","for_all":[{index,set}],"lhs","sense","rhs"}
objective: {"name","sense","expression","description"}
EXPRESSION SYNTAX (ASCII only, no LaTeX):
sum {i in I} expr
sum {i in I, j in J} expr
symbol[i]  symbol[i, j]  *  +  -

RULES:

linearity = "linear" unless a term multiplies two variables.
Non-negativity goes in lower_bound:0 — no explicit constraint.
Diet/blending: use ">=" for "at least" requirements.
Transportation: include BOTH supply-limit ("<=") and demand-satisfaction ("==").
Integer only if the problem says whole units; binary only if 0/1 is explicit.
Use snake_case labels matching the value keys.
Every symbol in lhs/rhs/expression must be declared above.

Now model the following task. Output only the six-key JSON object.
"""
    inference_engine = OV_Local_Inference(system_prompt, model.local_path, model.weights_format, "CPU")
    user_prompt = f"### OPTIMIZATION PROBLEM ###\n{task}\n### END ###\n### PARAMETERS ###\n{params}\n### END ###"
    reply = inference_engine.run_inference(user_prompt, max_new_tokens)
    return reply


def stage_define_ampl(model_serving : ModelStruct, task : str, max_new_tokens = 2000):
    system_prompt = "Create an AMPL model. In your answer should be ONLY an AMPL model. DO NOT put any additional comments."
    inference_engine = OV_Local_Inference(system_prompt, model_serving.local_path, model_serving.weights_format, "CPU")
    prompt = f"""
Optimization problem:
{task}
"""
    ampl_model = inference_engine.run_inference(prompt, max_new_tokens)
    return ampl_model


# MANUAL TESTING
if __name__ == "__main__":
    from main import models
    from tasks_library.linear_programming import LP_TASKS_COLLECTION

    task = LP_TASKS_COLLECTION["minimize_retail_store_simple"].task
    params = LP_TASKS_COLLECTION["minimize_retail_store_simple"].params
    model = models["Qwen2"]

    print("=== STAGE 1: CREATE MATH MODEL ===")
    print(stage_validate_task(model, task, params))
    print("=== STAGE 2: DEFINE AMPL ===")
    print(stage_define_ampl(model, task))
