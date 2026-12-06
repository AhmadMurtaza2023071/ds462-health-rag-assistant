"""
Phase 2.3b - Grounded generation with an open-weights LLM (Qwen2.5-1.5B-Instruct by default).

Optionally loads the Phase 3 LoRA adapter on top of the same base model, so Base vs Fine-tuned can be compared
with ONE copy of the model in GPU memory (`use_adapter=False` switches the adapter off).

Two loading modes
  * load_4bit=True  (evaluation default): NF4 4-bit base + unmerged LoRA, exactly the QLoRA setup that was trained
                     and evaluated. Memory-light, but slow to generate (every layer de-quantises + runs LoRA).
  * load_4bit=False (demo / `fast`): fp16 base. With an adapter, the LoRA weights are MERGED into the fp16 weights
                     for the fine-tuned model (zero extra cost per token) and un-merged again for the base model.
                     On a T4 this is several times faster than 4-bit + unmerged LoRA.
`chat_stream()` yields text pieces while the model is still generating (used by the web demo).
"""
import os
import sys
import threading

import torch

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402


class Generator:
    def __init__(self, model_name=C.LLM, adapter_dir=None, load_4bit=C.LOAD_4BIT):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name)
        cuda = torch.cuda.is_available()
        self.quantized = bool(cuda and load_4bit)
        kwargs = {}
        if self.quantized:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
            kwargs["device_map"] = "auto"
        elif cuda:
            # whole model on GPU 0. (device_map="auto" can silently offload layers to the CPU when GPU memory is
            # short, which makes generation ~20x slower without any error.)
            kwargs.update(torch_dtype=torch.float16, device_map={"": 0})
        else:
            kwargs.update(torch_dtype=torch.float32)        # CPU fallback (slow but works)
            print("\n" + "!" * 78 + "\n  WARNING: NO GPU FOUND - the model runs on the CPU and answers will take 1-2 minutes.\n"
                  "  On Colab: Runtime -> Change runtime type -> T4 GPU, then run the cells again.\n" + "!" * 78 + "\n",
                  flush=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        where = torch.cuda.get_device_name(0) if cuda else "CPU"
        self.device_name = where
        print(f"generator: {model_name} on {where} ({'4-bit' if self.quantized else 'fp16' if cuda else 'fp32'})", flush=True)
        self.has_adapter, self._merged = False, False
        if adapter_dir and os.path.isdir(adapter_dir):
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_dir)
            self.has_adapter = True
            print("loaded LoRA adapter from", adapter_dir)
        self.model.eval()

    # ------------------------------------------------------------------ adapter on / off
    def _select(self, use_adapter):
        """Put the model in Base or Fine-tuned mode (same semantics as peft's disable_adapter())."""
        if not self.has_adapter:
            return
        m = self.model
        if use_adapter:
            m.enable_adapter_layers()
            if not self.quantized and not self._merged:    # fp16: fold LoRA into the weights -> full speed
                m.merge_adapter()
                self._merged = True
        else:
            if self._merged:
                m.unmerge_adapter()
                self._merged = False
            m.disable_adapter_layers()

    def _inputs(self, messages):
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok(prompt, return_tensors="pt").to(self.model.device)

    def _gen_kwargs(self, max_new_tokens):
        return dict(max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.05,
                    pad_token_id=self.tok.eos_token_id)

    @torch.no_grad()
    def chat(self, messages, max_new_tokens=C.MAX_NEW_TOKENS, use_adapter=True):
        enc = self._inputs(messages)
        self._select(use_adapter)
        out = self.model.generate(**enc, **self._gen_kwargs(max_new_tokens))
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def chat_stream(self, messages, max_new_tokens=C.MAX_NEW_TOKENS, use_adapter=True):
        """Yield decoded text pieces as they are generated. Closing the generator early stops the GPU work."""
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer
        enc = self._inputs(messages)
        self._select(use_adapter)
        stop = threading.Event()

        class _Stop(StoppingCriteria):
            def __call__(self, *args, **kwargs):
                return stop.is_set()

        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True, timeout=120)
        kw = dict(**enc, **self._gen_kwargs(max_new_tokens), streamer=streamer,
                  stopping_criteria=StoppingCriteriaList([_Stop()]))
        worker = threading.Thread(target=lambda: torch.no_grad()(self.model.generate)(**kw), daemon=True)
        worker.start()
        try:
            for piece in streamer:
                if piece:
                    yield piece
        finally:                       # client went away / user pressed "home": stop generating
            stop.set()
            worker.join(timeout=30)

    def count_tokens(self, text):
        return len(self.tok(text, add_special_tokens=False)["input_ids"])
