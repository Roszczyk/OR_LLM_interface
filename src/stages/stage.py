from ..model_serving import OV_Local_Inference, PyTorch_CUDA_Inference
from ..model_serving import ModelStruct

class Stage:
    def __init__(self):
        pass

    def postprocess_user_input(self, user_input : str) -> str:
        return user_input

    def run(self):
        raise Exception("This function needs to be overwritten by the child class")

class StageLLM(Stage):
    def __init__(self, model : ModelStruct, inference_engine_type : str = "openvino", inference_device : str = "CPU"):
        super().__init__()
        assert inference_engine_type in ["openvino", "torch"], \
            "Please choose inference engine from this list: `openvino`, `torch`"
        self.model = model
        self.inference_device = inference_device

        if inference_engine_type == "openvino":
            self.Inf = OV_Local_Inference
            self.model_source = model.local_path
        elif inference_engine_type == "torch":
            self.Inf = PyTorch_CUDA_Inference
            weight_files = (
                "model.safetensors",
                "model.safetensors.index.json",
                "pytorch_model.bin",
                "pytorch_model.bin.index.json",
            )
            has_torch_weights = model.local_path.is_dir() and any(
                (model.local_path / f).exists() for f in weight_files
            )
            self.model_source = model.local_path if has_torch_weights else model.hf_name
        # self.model = model
        # self.inference_device = inference_device
        # self.inference_engine = self.Inf(None, model_source, model.weights_format, self.inference_device)

    def postprocess_user_input(self, user_input):
        return user_input

    def simple_run(self, user_prompt : str, max_new_tokens = 2000):
        reply = self.inference_engine.run_inference(
            self.postprocess_user_input(user_prompt), 
            max_new_tokens
        )
        return reply

    def validate(self, reply):
        return []

    def run_and_validate(self, user_prompt : str, max_new_tokens = 2000):
        reply = self.simple_run(user_prompt, max_new_tokens)
        errors = self.validate(reply)
        return reply, errors