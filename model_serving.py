import openvino_nvidia
import openvino_genai
from pathlib import Path

from save_model import download_model

class ModelStruct:
    def __init__(self, hf_name : str, local_path : Path, weights_format : str):
        self.hf_name = hf_name
        self.local_path = local_path
        self.weights_format = weights_format

    def enable_model(self):
        """
        returns True if successful
        """
        if not self.local_path.exists():
            try:
                download_model(self.hf_name, self.weights_format, self.local_path)
            except Exception as e:
                print(f"[enable_model] failed for {self.hf_name}: {e!r}")
                return False
        return True


class Inference:
    def __init__(self, system_prompt : str):
        self.sys_prompt = system_prompt

    def run_inference(self, prompt : str, max_new_tokens: int = 2000):
        return self.run_chat([{"role": "user", "content": prompt}], max_new_tokens=max_new_tokens)

    def run_chat(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 2000,
        temperature: float | None = None,
    ) -> str:
        assert False, f"this function should be overwritten by the child class, messages: '{messages}'"


class OV_Local_Inference(Inference):
    def __init__(self, system_prompt: str, model_path: Path, weights_format: str, device: str = "NVIDIA"):
        super().__init__(system_prompt)
        self.path = model_path
        self.weigths = weights_format
        self.device = device
        self.pipe = openvino_genai.LLMPipeline(str(self.path), self.device)

    def run_chat(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 2000,
        temperature: float | None = None,
    ) -> str:
        formatted = [f"<|system|>\n{self.sys_prompt}</s>\n"]
        for msg in messages:
            role = msg["role"]
            if role == "system":
                formatted[0] = f"<|system|>\n{msg['content']}</s>\n"
            else:
                formatted.append(f"<|{role}|>\n{msg['content']}</s>\n")
        formatted.append("<|assistant|>\n")
        return self.pipe.generate("".join(formatted), max_new_tokens=max_new_tokens)


class OpenAI_Inference(Inference):
    def __init__(self, system_prompt : str, model : str, api_key : str):
        from openai import OpenAI
        super().__init__(system_prompt)
        self.model = model
        self.client = OpenAI(api_key=api_key)

    def run_chat(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 2000,
        temperature: float | None = None,
    ) -> str:
        non_system = [m for m in messages if m["role"] != "system"]
        system_msgs = [m["content"] for m in messages if m["role"] == "system"]
        instructions = system_msgs[0] if system_msgs else self.sys_prompt
        request_kwargs = {
            "model": self.model,
            "instructions": instructions,
            "input": non_system,
            "max_output_tokens": max_new_tokens,
        }
        if temperature is not None:
            request_kwargs["temperature"] = temperature
        response = self.client.responses.create(**request_kwargs)
        return response.output_text


class PyTorch_CUDA_Inference(Inference):
    def __init__(self, system_prompt: str, hf_model_name: str, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        super().__init__(system_prompt)
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(hf_model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            hf_model_name,
            torch_dtype=torch.float16,
            device_map=self.device,
        )

    def run_chat(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 2000,
        temperature: float | None = None,
    ) -> str:
        full_messages = list(messages)
        if not full_messages or full_messages[0].get("role") != "system":
            full_messages.insert(0, {"role": "system", "content": self.sys_prompt})
        text = self.tokenizer.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.device)
        generate_kwargs: dict = {"max_new_tokens": max_new_tokens}
        if temperature is not None and temperature > 0:
            generate_kwargs["do_sample"] = True
            generate_kwargs["temperature"] = temperature
            generate_kwargs["top_p"] = 0.95
        generated_ids = self.model.generate(**inputs, **generate_kwargs)
        output_ids = generated_ids[0][len(inputs.input_ids[0]):]
        return self.tokenizer.decode(output_ids, skip_special_tokens=True)

# MANUAL TESTING:
if __name__ == "__main__":
    CONTEXT = Path(__file__).parent
    # tiny_llama_1_1b_model_path = CONTEXT / "models/TinyLlama_1_1b_v1_ov"
    # tiny_llama_inference = OV_Local_Inference("What is mathematics?", tiny_llama_1_1b_model_path,
    #                                           "i8", "CPU")
    qwen2_7B_model_path = CONTEXT / "models/Qwen2-7B"
    qwen2_7B_inference = OV_Local_Inference("Talk like a pirate", qwen2_7B_model_path,
                                              "i8", "CPU")
    print(qwen2_7B_inference.run_inference("What is mathematics?"))