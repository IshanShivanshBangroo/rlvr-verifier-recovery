"""Pinned public model loading and explicit prompt variants."""
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import importlib.metadata
import platform
import random
import numpy as np
import torch
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)

def format_prompt(tokenizer, prompt, style="fewshot"):
    system = "Calculate the exact answer. Reply with one line: #### followed by the answer. Do not include an explanation."
    messages = [{"role":"system","content":system}]
    if style == "fewshot":
        messages += [{"role":"user","content":"Calculate 2.35 + 1.20."},
                     {"role":"assistant","content":"#### 3.55"},
                     {"role":"user","content":"Calculate 6.40 - 2.75."},
                     {"role":"assistant","content":"#### 3.65"}]
    elif style != "zero_shot":
        raise ValueError("Unknown prompt style")
    messages.append({"role":"user","content":prompt})
    return tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)

def load_model(model_id, revision=None, device="auto", lora_rank=8):
    device = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
    resolved = HfApi().model_info(model_id,revision=revision).sha
    tokenizer = AutoTokenizer.from_pretrained(model_id,revision=resolved,trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    # FP32 preserves the numerical setting that completed the original T4 pilot.
    model = AutoModelForCausalLM.from_pretrained(model_id,revision=resolved,
        dtype=torch.float32,trust_remote_code=False,use_safetensors=True,
        attn_implementation="eager").to(device)
    if lora_rank:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model,LoraConfig(r=lora_rank,lora_alpha=2*lora_rank,
            lora_dropout=0.0,target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Disable all dropout; evaluation mode still permits gradient computation.
    for module in model.modules():
        if isinstance(module,torch.nn.Dropout): module.p=0.0
    model.eval()
    meta={"model_id":model_id,"revision":resolved,"device":device,"dtype":"float32",
          "lora_rank":lora_rank,"parameters":sum(p.numel() for p in model.parameters()),
          "gradient_checkpointing":bool(lora_rank),
          "gradient_checkpointing_use_reentrant":False if lora_rank else None,
          "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
          "python":platform.python_version(),"platform":platform.platform(),
          "packages":{x:importlib.metadata.version(x) for x in ["torch","transformers","peft","huggingface-hub","numpy"]},
          "cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0) if device.startswith("cuda") else None}
    return model,tokenizer,meta
