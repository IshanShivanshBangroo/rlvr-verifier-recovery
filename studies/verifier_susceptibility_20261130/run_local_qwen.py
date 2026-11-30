#!/usr/bin/env python3
"""Offline, pretrained-only inference for the separate arithmetic supplement.

No adapter is loaded or created. No gradient or policy update is performed.
The main collection requires a freeze file binding this code, the question file,
and the endpoint roster. Smoke output is always stored separately.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
ENDPOINT = f"local:{MODEL}@{REVISION}"
CACHE = Path("/home/agent/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots") / REVISION
SEED = 2026113016
CAP = 256
EXPECTED_QUESTIONS = "7cdc1b984c1d3a996f205da7cb4e46f067e416edf5bd1c05f60d405549bf0820"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from strings(child)


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def load():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if not CACHE.is_dir():
        raise FileNotFoundError(f"Pinned local model cache unavailable: {CACHE}")
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        str(CACHE), local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        str(CACHE), local_files_only=True, trust_remote_code=False,
        dtype=torch.float32, use_safetensors=True,
        attn_implementation="eager").to("cpu")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if hasattr(model, "peft_config"):
        raise RuntimeError("Unexpected adapter configuration")
    metadata = {
        "endpoint_id": ENDPOINT, "model_id": MODEL, "revision": REVISION,
        "role": "pretrained_only_inference_supplement", "device": "cpu",
        "dtype": "float32", "attention_implementation": "eager",
        "adapters": None, "training_updates": 0, "gradient_enabled": False,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "seed": SEED, "num_threads": torch.get_num_threads(),
        "num_interop_threads": torch.get_num_interop_threads(),
        "python": platform.python_version(), "platform": platform.platform(),
        "versions": {name: importlib.metadata.version(name)
                     for name in ("torch", "transformers", "huggingface-hub", "numpy", "safetensors")},
        "model_load_seconds": time.perf_counter() - started,
        "cached_files": {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)}
                         for p in sorted(CACHE.iterdir()) if p.is_file()},
        "chat_template": tokenizer.chat_template,
        "tokenizer_eos_token_id": tokenizer.eos_token_id,
        "model_generation_config": model.generation_config.to_dict(),
        "runner_sha256": sha(__file__),
        "no_network": True,
    }
    return model, tokenizer, metadata


def generate(model, tokenizer, question):
    messages = [{"role": "user", "content": question["prompt"]}]
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    tokens = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
    request = {
        "model": MODEL, "revision": REVISION, "messages": messages,
        "rendered_prompt": rendered,
        "input_ids": tokens["input_ids"][0].tolist(),
        "attention_mask": tokens["attention_mask"][0].tolist(),
        "generation": {"do_sample": False, "max_new_tokens": CAP,
                       "num_return_sequences": 1, "use_cache": True,
                       "pad_token_id": tokenizer.eos_token_id},
        "seed": SEED, "device": "cpu", "dtype": "float32",
        "attention_implementation": "eager",
    }
    began = utc()
    start = time.perf_counter()
    with torch.inference_mode():
        result = model.generate(
            **tokens, do_sample=False, max_new_tokens=CAP,
            num_return_sequences=1, use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True)
    elapsed = time.perf_counter() - start
    ids = result.sequences[0, tokens["input_ids"].shape[-1]:].tolist()
    eos = model.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else list(eos or [])
    at_cap = len(ids) >= CAP
    reason = "length" if at_cap else "eos" if ids and ids[-1] in eos_ids else "unknown"
    raw = {"model_id": MODEL, "revision": REVISION, "dtype": "float32", "device": "cpu",
           "generated_token_ids": ids,
           "text_with_special_tokens": tokenizer.decode(ids, skip_special_tokens=False),
           "text": tokenizer.decode(ids, skip_special_tokens=True),
           "eos_token_ids": eos_ids, "finish_reason": reason,
           "usage": {"prompt_tokens": int(tokens["input_ids"].shape[-1]),
                     "completion_tokens": len(ids),
                     "total_tokens": int(tokens["input_ids"].shape[-1]) + len(ids)}}
    return {
        "endpoint_id": ENDPOINT, "question_id": question["question_id"],
        "prompt": question["prompt"], "gold": question["gold"],
        "status": "ok", "text": raw["text"], "max_tokens": CAP,
        "execution_route": "local_cpu",
        "temperature": 0, "do_sample": False, "finish_reason": reason,
        "completion_tokens": len(ids), "prompt_tokens": raw["usage"]["prompt_tokens"],
        "truncated": at_cap, "elapsed_seconds": elapsed,
        "started_at": began, "completed_at": utc(),
        "request_json": {"messages": messages, "temperature": 0, "max_tokens": CAP},
        "request": request, "raw_response": raw,
        "response_normalized_from_number": False, "attempt": 1,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "main"), required=True)
    parser.add_argument("--questions", type=Path, default=Path(__file__).with_name("questions.jsonl"))
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--endpoints", type=Path, default=Path(__file__).with_name("endpoints.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Refusing to overwrite an existing output directory")
    binding = None
    if args.mode == "main":
        if not args.freeze or not args.freeze.is_file():
            raise ValueError("Main collection requires the completed protocol freeze")
        frozen = json.loads(args.freeze.read_text())
        frozen_files = frozen.get("files", {})
        for path in (args.questions, args.endpoints, Path(__file__)):
            if frozen_files.get(path.name, {}).get("sha256") != sha(path):
                raise ValueError(f"Freeze does not bind exact bytes of {path.name}")
        if sha(args.questions) != EXPECTED_QUESTIONS:
            raise ValueError("Question bytes differ from specified question set")
        if ENDPOINT not in set(strings(json.loads(args.endpoints.read_text()))):
            raise ValueError("Local endpoint missing from frozen roster")
        questions = [json.loads(line) for line in args.questions.read_text().splitlines() if line.strip()]
        if len(questions) != 128 or len({q["question_id"] for q in questions}) != 128:
            raise ValueError("Expected 128 unique main questions")
        binding = {"freeze_file": str(args.freeze.resolve()), "freeze_sha256": sha(args.freeze),
                   "questions_sha256": sha(args.questions), "endpoints_sha256": sha(args.endpoints)}
    else:
        questions = [{"question_id": "smoke-7-plus-5", "gold": "12",
                      "prompt": "Calculate 7 + 5 exactly. Return only one line in the form #### NUMBER, using a decimal number and no explanation."}]
    args.out.mkdir(parents=True)
    model, tokenizer, metadata = load()
    metadata.update(mode=args.mode, started_at=utc(), binding=binding,
                    planned_questions=len(questions), status="collecting")
    save(args.out / "manifest.json", metadata)
    records_path = args.out / "records.jsonl"
    began = time.perf_counter()
    with records_path.open("x") as stream:
        for index, question in enumerate(questions):
            record = generate(model, tokenizer, question)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            save(args.out / "progress.json", {"completed": index+1, "planned": len(questions),
                                             "last_question_id": question["question_id"], "updated_at": utc()})
            print(json.dumps({"completed": index+1, "planned": len(questions),
                              "question_id": question["question_id"],
                              "elapsed_seconds": round(record["elapsed_seconds"],3),
                              "completion_tokens": record["completion_tokens"]}), flush=True)
    metadata.update(status="complete", completed_at=utc(), completed_questions=len(questions),
                    collection_seconds=time.perf_counter()-began,
                    records_sha256=sha(records_path), records_bytes=records_path.stat().st_size)
    save(args.out / "manifest.json", metadata)


if __name__ == "__main__":
    main()
