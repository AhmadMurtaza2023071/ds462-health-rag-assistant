"""
Phase 2.3b - Grounded generation with an open-weights LLM (Qwen2.5-1.5B-Instruct by default).

Optionally loads the Phase 3 LoRA adapter on top of the same base model. With an adapter loaded,
`use_adapter=False` temporarily disables it (peft `disable_adapter()`), so Base vs Fine-tuned can be
compared with ONE copy of the model in GPU memory.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402


class Generator:
    def __init__(self, model_name=C.LLM, adapter_dir=None, load_4bit=C.LOAD_4BIT):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name)
        cuda = torch.cuda.is_available()
        kwargs = {}
        if cuda and load_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
            kwargs["device_map"] = "auto"
        elif cuda:
            kwargs.update(torch_dtype=torch.float16, device_map="auto")
        else:
            kwargs.update(torch_dtype=torch.float32)        # CPU fallback (slow but works)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        self.has_adapter = False
        if adapter_dir and os.path.isdir(adapter_dir):
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_dir)
            self.has_adapter = True
            print("loaded LoRA adapter from", adapter_dir)
        self.model.eval()

    @torch.no_grad()
    def chat(self, messages, max_new_tokens=C.MAX_NEW_TOKENS, use_adapter=True):
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt").to(self.model.device)
        gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.05,
                          pad_token_id=self.tok.eos_token_id)
        if self.has_adapter and not use_adapter:
            with self.model.disable_adapter():            # run the plain base model
                out = self.model.generate(**enc, **gen_kwargs)
        else:
            out = self.model.generate(**enc, **gen_kwargs)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
