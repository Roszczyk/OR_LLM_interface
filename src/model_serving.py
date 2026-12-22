import openvino_genai

import os
from pathlib import Path

from .save_model import download_model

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
                print(f"[enable_model] downloading model {self.hf_name}")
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

    def set_sys_prompt(self, system_prompt : str):
        self.sys_prompt = system_prompt

    def run_chat(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 2000,
        temperature: float | None = None,
    ) -> str:
        raise Exception(f"this function should be overwritten by the child class, messages: '{messages}'")


class OV_Local_Inference(Inference):
    def __init__(self, system_prompt: str, model_path: Path, weights_format: str, device: str = "CPU"):
        super().__init__(system_prompt)
        self.path = model_path
        self.weigths = weights_format
        self.device = device
        self.pipe = openvino_genai.LLMPipeline(str(self.path), self.device)

    def run_inference(self, prompt : str, max_new_tokens: int = 2000):
        response = self.client.responses.create(
            model=self.model,
            instructions=self.sys_prompt,
            input=prompt,
            max_output_tokens=max_new_tokens,
        )
        return response.output_text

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
    def __init__(
        self, 
        system_prompt : str, 
        model : str = "gpt-4o-mini", 
        api_key : str | None = None,
        base_url : str | None = None
    ):
        from openai import OpenAI
        super().__init__(system_prompt)
        resolved_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("OPEN_AI_KEY")
        if not resolved_key:
            raise ValueError(
                "An OpenAI API key is required. Pass `api_key` or set the OPENAI_API_KEY environment variable."
            )
        self.model = model
        self.client = OpenAI(api_key=resolved_key, base_url=base_url)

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


class Gemini_Inference(Inference):
    def __init__(
        self,
        system_prompt: str,
        model: str = "gemini-3.8-flash",
        api_key: str | None = None,
    ):
        from google import genai

        super().__init__(system_prompt)
        resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not resolved_key:
            raise ValueError(
                "A Gemini API key is required. Pass `api_key` or set GEMINI_API_KEY / GOOGLE_API_KEY."
            )
        self.model = model
        self.client = genai.Client(api_key=resolved_key)

    def run_chat(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 2000,
        temperature: float | None = None,
    ) -> str:
        from google.genai import types

        non_system = [m for m in messages if m["role"] != "system"]
        system_msgs = [m["content"] for m in messages if m["role"] == "system"]
        instructions = system_msgs[0] if system_msgs else self.sys_prompt

        contents = [
            types.Content(
                role="model" if m["role"] == "assistant" else "user",
                parts=[types.Part.from_text(text=m["content"])],
            )
            for m in non_system
        ]

        config_kwargs: dict = {
            "system_instruction": instructions,
            "max_output_tokens": max_new_tokens,
        }
        if temperature is not None:
            config_kwargs["temperature"] = temperature

        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        return response.text or ""


class PyTorch_CUDA_Inference(Inference):
    def __init__(
        self,
        system_prompt: str,
        model_path: Path | str,
        weights_format: str = "fp16",
        device: str = "cuda",
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        super().__init__(system_prompt)
        self.path = model_path
        self.weights_format = weights_format
        self.device = device

        dtype_map = {
            "fp16": torch.float16,
            "f16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
            "f32": torch.float32,
        }
        torch_dtype = dtype_map.get(weights_format.lower(), torch.float16)

        model_id = str(self.path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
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
                                              "i8", "GPU")
    print(qwen2_7B_inference.run_inference("What is mathematics?"))