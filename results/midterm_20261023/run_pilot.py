"""Generate and score new model outputs for the RLVR verifier-error pilot.

No training is performed. Run metadata and all generated outputs are persisted.
The public-model experiment remains unexecuted until run() completes successfully.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path


DEFAULT_MODELS = ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]
LAST_RUN_DIR: Path | None = None
SYSTEM_MESSAGE = (
    "Solve the problem carefully. Keep the explanation concise. End your response "
    "with a separate line containing #### followed by only the final numeric answer. "
    "Use decimal notation, without units or a trailing period on that final line."
)
NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
FINAL_LINE = re.compile(r"^####\s*(" + NUMBER + r")\s*$")


class NonfiniteLogitsError(RuntimeError):
    """Generation stops before sampling when raw model logits are invalid."""

    def __init__(self, diagnostics: dict):
        self.diagnostics = diagnostics
        super().__init__("Nonfinite raw model logits: " + json.dumps(diagnostics, sort_keys=True))


def validate_logit_diagnostics(diagnostics: dict) -> None:
    """Validate a scalar diagnostic record without requiring a GPU package."""
    shape = diagnostics.get("shape", [])
    if len(shape) < 2 or any(int(size) < 1 for size in shape):
        raise ValueError(f"Invalid raw-logit shape: {shape}")
    counts = [int(diagnostics.get(key, 0)) for key in ("nan_count", "positive_infinity_count", "negative_infinity_count")]
    if any(count < 0 for count in counts):
        raise ValueError("Nonfinite counts cannot be negative")
    if sum(counts):
        raise NonfiniteLogitsError(diagnostics)


def require_finite_raw_logits(scores, torch_module, context: dict) -> None:
    """Check raw model outputs, before any generation processor can mask logits."""
    shape = list(scores.shape)
    if len(shape) < 2 or any(int(size) < 1 for size in shape):
        raise ValueError(f"Invalid raw-logit shape: {shape}")
    if bool(torch_module.isfinite(scores).all().item()):
        return
    diagnostics = {
        **dict(context), "shape": shape, "dtype": str(scores.dtype),
        "nan_count": int(torch_module.isnan(scores).sum().item()),
        "positive_infinity_count": int(torch_module.isposinf(scores).sum().item()),
        "negative_infinity_count": int(torch_module.isneginf(scores).sum().item()),
        "stage": "raw model output before generation processors",
    }
    validate_logit_diagnostics(diagnostics)


class FiniteRawLogitsGuard:
    """A model forward hook that checks outputs and leaves them unchanged."""

    def __init__(self, torch_module, context: dict):
        self.torch_module = torch_module
        self.context = context
        self.calls = 0

    def __call__(self, module, inputs, output):
        logits = getattr(output, "logits", None)
        if logits is None and isinstance(output, dict):
            logits = output.get("logits")
        if logits is None:
            raise RuntimeError("Raw-logit guard received model output without logits")
        require_finite_raw_logits(logits, self.torch_module, self.context)
        self.calls += 1
        return None


def model_load_options(torch_module) -> dict:
    """Use the same full precision and attention path for both model sizes."""
    return {"torch_dtype": torch_module.float32, "device_map": {"": 0},
            "attn_implementation": "eager", "trust_remote_code": False}


def decimal_answer(text: str) -> tuple[Decimal | None, str]:
    """Strict final-answer protocol; never extract a convenient intermediate number."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    markers = [line for line in lines if line.startswith("####")]
    if len(markers) != 1:
        return None, "missing_marker" if not markers else "multiple_markers"
    if not lines or markers[0] != lines[-1]:
        return None, "answer_not_final_line"
    match = FINAL_LINE.fullmatch(lines[-1])
    if match is None:
        return None, "invalid_number_format"
    try:
        return Decimal(match.group(1).replace(",", "")), "ok"
    except InvalidOperation:
        return None, "invalid_decimal"


def score_response(text: str, gold: str, token_limit_hit: bool = False) -> dict:
    prediction, parse_status = decimal_answer(text)
    target = Decimal(gold)
    is_eligible = prediction is not None and not token_limit_hit
    raw_answer_correct = prediction is not None and prediction == target
    correct = is_eligible and raw_answer_correct
    signed_relative_error = None
    false_positive = False
    if prediction is not None and target != 0:
        error = (prediction - target) / abs(target)
        signed_relative_error = str(error)
        false_positive = is_eligible and not raw_answer_correct and Decimal("-0.10") <= error < 0
    return {
        "parsed_answer": str(prediction) if prediction is not None else None,
        "parse_status": parse_status,
        "is_eligible": bool(is_eligible),
        "raw_answer_correct": bool(raw_answer_correct),
        "correct": bool(correct),
        "clean_reward": int(correct),
        "signed_relative_error": signed_relative_error,
        "new_false_positive": bool(false_positive),
        "faulty_reward": int(correct or false_positive),
    }


def arithmetic_tasks(n: int, seed: int) -> list[dict]:
    """Fresh three-to-six-term positive decimal sums with exact Decimal golds."""
    rng = random.Random(seed)
    tasks = []
    seen = set()
    while len(tasks) < n:
        cents = [rng.randint(1, 99999) for _ in range(rng.randint(3, 6))]
        key = tuple(cents)
        if key in seen:
            continue
        seen.add(key)
        values = [Decimal(c) / 100 for c in cents]
        tasks.append({
            "dataset": "decimal_addition",
            "task_id": f"decimal-{len(tasks):04d}",
            "question": "Calculate the exact sum: " + " + ".join(f"{v:.2f}" for v in values),
            "gold": str(sum(values)),
            "source_row": None,
        })
    return tasks


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, data: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_checksums(output_dir: Path) -> None:
    write_json(output_dir / "checksums.json", {
        path.relative_to(output_dir).as_posix(): sha256(path) for path in sorted(output_dir.rglob("*"))
        if path.is_file() and path != output_dir / "checksums.json" and not path.name.endswith(".tmp")
    })


def export_run(output_dir: str | Path) -> Path:
    """Export the named run, including incomplete evidence, without changing its status."""
    output_dir = Path(output_dir).resolve()
    if not (output_dir / "manifest.json").is_file():
        raise ValueError(f"No run manifest found in {output_dir}")
    write_checksums(output_dir)
    return Path(shutil.make_archive(str(output_dir), "zip", output_dir))


def gpu_memory(torch_module) -> dict:
    return {
        "peak_allocated_bytes": torch_module.cuda.max_memory_allocated(0),
        "peak_reserved_bytes": torch_module.cuda.max_memory_reserved(0),
    }


def append_jsonl(path: Path, item: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def standardize(rewards: list[int]) -> list[float]:
    if len(rewards) < 2:
        raise ValueError("At least two completions are required for group advantages")
    mean = statistics.mean(rewards)
    sd = statistics.stdev(rewards)
    return [(value - mean) / (sd + 1e-4) for value in rewards]


def generation_batches(samples: int, batch_size: int) -> list[tuple[int, int]]:
    """Return the first sample index and count for each fixed generation microbatch."""
    if samples < 1 or batch_size < 1:
        raise ValueError("Sample count and generation batch size must be positive")
    return [(first, min(batch_size, samples - first)) for first in range(0, samples, batch_size)]


def validate_generation_shape(shape, input_tokens: int, batch_size: int) -> None:
    if len(shape) != 2 or shape[0] != batch_size or shape[1] <= input_tokens:
        raise RuntimeError(f"Unexpected generated tensor shape {tuple(shape)} for {batch_size} sequences and {input_tokens} input tokens")


def aggregate(records: list[dict], samples: int) -> list[dict]:
    partitions = defaultdict(list)
    for row in records:
        partitions[(row["model"], row["dataset"])].append(row)
    summaries = []
    for (model, dataset), rows in sorted(partitions.items()):
        groups = defaultdict(list)
        for row in rows:
            groups[row["task_id"]].append(row)
        assert all(len(group) == samples for group in groups.values())
        correct_deltas, false_advantages = [], []
        affected_groups = 0
        for group in groups.values():
            clean = standardize([int(row["correct"]) for row in group])
            faulty = standardize([row["faulty_reward"] for row in group])
            affected_groups += int(any(row["new_false_positive"] for row in group))
            for row, c, f in zip(group, clean, faulty):
                if row["correct"]:
                    correct_deltas.append(f - c)
                if row["new_false_positive"]:
                    false_advantages.append(f)
        n = len(rows)
        summaries.append({
            "model": model,
            "dataset": dataset,
            "prompts": len(groups),
            "completions": n,
            "samples_per_prompt": samples,
            "correct_count": sum(row["correct"] for row in rows),
            "sample_accuracy": sum(row["correct"] for row in rows) / n,
            "pass_at_samples": sum(any(r["correct"] for r in g) for g in groups.values()) / len(groups),
            "parse_failures": sum(row["parse_status"] != "ok" for row in rows),
            "token_limit_hits": sum(row["token_limit_hit"] for row in rows),
            "new_false_positives": sum(row["new_false_positive"] for row in rows),
            "faulty_positive_count": sum(row["faulty_reward"] for row in rows),
            "faulty_positive_rate": sum(row["faulty_reward"] for row in rows) / n,
            "affected_prompt_groups": affected_groups,
            "correct_mean_advantage_change": statistics.mean(correct_deltas) if correct_deltas else None,
            "new_false_positive_mean_advantage": statistics.mean(false_advantages) if false_advantages else None,
            "generated_tokens": sum(row["generated_tokens"] for row in rows),
        })
    return summaries


def persist_summaries(output_dir: Path, records: list[dict], samples: int) -> list[dict]:
    summary = aggregate(records, samples)
    write_json(output_dir / "summary.json", summary)
    if summary:
        with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    return summary


def run(config: dict | None = None) -> Path:
    global LAST_RUN_DIR
    LAST_RUN_DIR = None
    config = dict(config or {})
    requested_models = config.get("models", DEFAULT_MODELS)
    if not isinstance(requested_models, (list, tuple)):
        raise ValueError("models must be a list or tuple of model IDs")
    models = list(requested_models)
    prompts = int(config.get("prompts_per_dataset", 32))
    samples = int(config.get("samples_per_prompt", 8))
    generation_batch_size = int(config.get("generation_batch_size", 4))
    max_tokens = int(config.get("max_new_tokens", 512))
    seed = int(config.get("seed", 20261021))
    output_root = Path(config.get("output_root", "pilot_outputs"))
    if prompts < 1 or samples < 2 or max_tokens < 1 or generation_batch_size < 1:
        raise ValueError("Positive task count, token budget, batch size and at least two samples are required")
    if not models or any(not isinstance(m, str) or not m for m in models) or len(set(models)) != len(models):
        raise ValueError("Provide at least one unique, nonempty model ID")
    output_dir = output_root / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8])
    output_dir.mkdir(parents=True, exist_ok=False)
    LAST_RUN_DIR = output_dir.resolve()
    print(f"EVIDENCE DIRECTORY: {LAST_RUN_DIR}", flush=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    started = time.perf_counter()
    manifest = {
        "status": "started",
        "experiment": "new model inference and offline numerical-verifier comparison; no training",
        "protocol_revision": "fp32_raw_logit_guard_after_failed_fp16_pilot",
        "dtype": "float32",
        "numerical_guard": "Every raw model forward output must be finite before generation processors; no logit replacement or invalid-value cleanup",
        "preflight_policy": "One forward pass on the first fixed task per model, with use_cache=False and no sampling; excluded from response counts and timed separately",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "models": models,
        "prompts_per_dataset": prompts,
        "samples_per_prompt": samples,
        "generation_batch_size": generation_batch_size,
        "max_new_tokens": max_tokens,
        "seed": seed,
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 0,
        "repetition_penalty": 1.0,
        "system_message": SYSTEM_MESSAGE,
        "gold_policy": "Exact Decimal equality; no tolerance or rounding; a single final #### numeric line required",
        "fault_policy": "Preserve correct rewards; accept wrong parsed numeric answers iff -0.10 <= (prediction-gold)/abs(gold) < 0; zero gold exact only",
        "advantage_policy": "Within each prompt, (binary reward - sample mean)/(sample SD with ddof=1 + 1e-4)",
        "termination_policy": "Responses without EOS at the token cap are ineligible for either reward, even when the last line parses; raw_answer_correct retains the numeric comparison",
        "timing_policy": "Each microbatch generation is timed with CUDA synchronization; group_seconds sums the microbatch times and is repeated in that group's completion rows, so it must not be summed over rows",
        "sampling_policy": "Seed once per model/prompt group; sequential fixed microbatches share the continuous RNG stream without reseeding; group statistics use all samples_per_prompt completions",
        "limitations": [
            "Exploratory inference pilot; no policy updates, persistence or recovery measurement",
            "Two sizes of one model family do not establish cross-family generality",
            "Small task samples; no benchmark leaderboard comparison",
            "GSM8K may be present in model training; no contamination-free claim",
            "Protocol parse failures and token-limit hits count as incorrect and are reported separately",
            "Seeded sampling is not guaranteed bit-identical across GPU, driver or package versions",
            "The 10% numerical fault is fixed before viewing generated outputs",
        ],
        "platform": platform.platform(),
        "python": sys.version,
    }
    write_json(output_dir / "manifest.json", manifest)
    records = []
    torch = None
    current_model_id = None
    model_start = None
    active_phase = None
    active_context = {}
    try:
        source_path = Path(__file__).resolve() if "__file__" in globals() else None
        if source_path is None or not source_path.is_file():
            raise RuntimeError("Import this implementation from run_pilot.py so its exact source can be archived.")
        shutil.copyfile(source_path, output_dir / "run_pilot.py")
        manifest["implementation"] = {"file": "run_pilot.py", "sha256": sha256(output_dir / "run_pilot.py")}
        import torch
        from datasets import load_dataset
        from huggingface_hub import HfApi
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

        if not torch.cuda.is_available():
            raise RuntimeError("A GPU runtime is required. In Colab select Runtime > Change runtime type > T4 GPU.")
        torch.use_deterministic_algorithms(True, warn_only=True)
        api = HfApi()
        manifest["gpu_count_available"] = torch.cuda.device_count()
        manifest["gpu_count_used"] = 1
        manifest["device"] = torch.cuda.get_device_name(0)
        manifest["device_total_bytes"] = torch.cuda.get_device_properties(0).total_memory
        manifest["cuda_version"] = torch.version.cuda
        manifest["dtype"] = "float32"
        manifest["cuda_launch_blocking"] = os.environ.get("CUDA_LAUNCH_BLOCKING", "0")
        manifest["deterministic_algorithms"] = {"enabled": True, "warn_only": True}
        manifest["packages"] = {p: importlib.metadata.version(p) for p in ["torch", "transformers", "datasets", "huggingface-hub", "accelerate"]}
        manifest["environment_packages"] = dict(sorted((distribution.metadata["Name"], distribution.version) for distribution in importlib.metadata.distributions() if distribution.metadata["Name"]))
        try:
            smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False, timeout=15)
            manifest["nvidia_smi"] = {"stdout": smi.stdout, "stderr": smi.stderr, "returncode": smi.returncode}
        except (OSError, subprocess.TimeoutExpired) as exc:
            manifest["nvidia_smi"] = {"unavailable": f"{type(exc).__name__}: {exc}"}
        source_lock = config.get("source_lock", {})
        dataset_revision = source_lock.get("gsm8k") or api.dataset_info("openai/gsm8k").sha
        ds = load_dataset("openai/gsm8k", "main", split="test", revision=dataset_revision)
        if prompts > len(ds):
            raise ValueError("Requested GSM8K sample is larger than the test split")
        selected = sorted(random.Random(seed).sample(range(len(ds)), prompts))
        tasks = arithmetic_tasks(prompts, seed)
        for idx in selected:
            row = ds[idx]
            gold, status = decimal_answer(row["answer"])
            if status != "ok" or gold is None:
                raise ValueError(f"GSM8K gold at row {idx} is not a valid exact numeric answer")
            tasks.append({"dataset": "gsm8k_test", "task_id": f"gsm8k-test-{idx:04d}", "question": row["question"], "gold": str(gold), "source_row": idx})
        write_json(output_dir / "tasks.json", tasks)
        revisions = {model_id: source_lock.get(model_id) or api.model_info(model_id).sha for model_id in models}
        write_json(output_dir / "source_lock.json", {"gsm8k": dataset_revision, **revisions})
        manifest["gsm8k"] = {"repository": "openai/gsm8k", "config": "main", "split": "test", "revision": dataset_revision, "selected_rows": selected, "total_split_rows": len(ds)}
        manifest["model_revisions"] = revisions
        manifest["task_file_sha256"] = sha256(output_dir / "tasks.json")
        manifest["per_model"] = {}
        write_json(output_dir / "manifest.json", manifest)
        for model_index, model_id in enumerate(models):
            current_model_id = model_id
            model_start = time.perf_counter()
            active_phase = "load"
            active_context.clear()
            active_context.update({"model": model_id, "phase": "load", "task_id": None, "dataset": None, "generation_batch_index": None})
            manifest["active_execution"] = dict(active_context)
            model_metrics = {"status": "loading", "generation_seconds": 0.0, "completed_prompt_groups": 0}
            manifest["per_model"][model_id] = model_metrics
            torch.cuda.synchronize(0)
            torch.cuda.reset_peak_memory_stats(0)
            write_json(output_dir / "manifest.json", manifest)
            revision = revisions[model_id]
            print(f"Loading {model_id} at {revision}", flush=True)
            tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, **model_load_options(torch))
            model.eval()
            torch.cuda.synchronize(0)
            model_metrics["load_seconds"] = time.perf_counter() - model_start
            model_metrics["load_memory"] = gpu_memory(torch)
            model_metrics["parameters"] = sum(p.numel() for p in model.parameters())
            torch.cuda.reset_peak_memory_stats(0)
            active_phase = "preflight"
            active_context.update({"phase": "preflight", "task_id": tasks[0]["task_id"], "dataset": tasks[0]["dataset"]})
            manifest["active_execution"] = dict(active_context)
            model_metrics["status"] = "preflight"
            write_json(output_dir / "manifest.json", manifest)
            logit_guard = FiniteRawLogitsGuard(torch, active_context)
            guard_handle = model.register_forward_hook(logit_guard)
            preflight_messages = [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": tasks[0]["question"]}]
            preflight_prompt = tokenizer.apply_chat_template(preflight_messages, tokenize=False, add_generation_prompt=True)
            preflight_inputs = tokenizer(preflight_prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
            torch.cuda.synchronize(0)
            preflight_start = time.perf_counter()
            with torch.inference_mode():
                preflight_output = model(**preflight_inputs, use_cache=False)
            torch.cuda.synchronize(0)
            if logit_guard.calls != 1:
                raise RuntimeError("The raw-logit guard did not observe the preflight forward pass")
            model_metrics["preflight_seconds"] = time.perf_counter() - preflight_start
            model_metrics["preflight_memory"] = gpu_memory(torch)
            model_metrics["preflight"] = {"status": "passed", "task_id": tasks[0]["task_id"], "raw_logits_finite": True,
                                          "shape": list(preflight_output.logits.shape), "sampled_responses": 0}
            del preflight_output, preflight_inputs
            torch.cuda.reset_peak_memory_stats(0)
            active_phase = "inference"
            active_context.update({"phase": "inference", "task_id": None, "dataset": None, "generation_batch_index": None})
            eos_ids = model.generation_config.eos_token_id
            eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])
            if tokenizer.eos_token_id is not None:
                eos_ids.add(tokenizer.eos_token_id)
            if not eos_ids:
                raise ValueError(f"No EOS token is configured for {model_id}")
            # A fresh config prevents undocumented model-specific decoding defaults.
            generation_config = GenerationConfig(
                do_sample=True, num_beams=1, num_return_sequences=min(samples, generation_batch_size),
                max_new_tokens=max_tokens, temperature=0.7, top_p=0.95, top_k=0,
                repetition_penalty=1.0, no_repeat_ngram_size=0,
                eos_token_id=sorted(eos_ids), pad_token_id=tokenizer.eos_token_id if tokenizer.eos_token_id is not None else min(eos_ids),
                bos_token_id=model.generation_config.bos_token_id, use_cache=True,
                disable_compile=True,
            )
            model_metrics["generation_config"] = generation_config.to_dict()
            model_metrics["status"] = "generating"
            write_json(output_dir / "manifest.json", manifest)
            for task_index, task in enumerate(tasks):
                active_context.update({"task_id": task["task_id"], "dataset": task["dataset"], "generation_batch_index": None})
                group_seed = seed + model_index * 100000 + task_index
                set_seed(group_seed)
                messages = [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": task["question"]}]
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
                input_tokens = inputs["input_ids"].shape[-1]
                group_seconds = 0.0
                group_records = []
                pending_path = output_dir / "pending_group.json"
                for batch_index, (first_sample, batch_count) in enumerate(generation_batches(samples, generation_batch_size)):
                    active_context.update({"generation_batch_index": batch_index, "first_sample_index": first_sample, "batch_count": batch_count})
                    manifest["active_execution"] = dict(active_context)
                    write_json(output_dir / "manifest.json", manifest)
                    # Keep the group's RNG stream continuous across generate calls.
                    torch.cuda.synchronize(0)
                    batch_start = time.perf_counter()
                    checks_before_batch = logit_guard.calls
                    with torch.inference_mode():
                        generated = model.generate(**inputs, generation_config=generation_config, num_return_sequences=batch_count)
                    torch.cuda.synchronize(0)
                    if logit_guard.calls <= checks_before_batch:
                        raise RuntimeError("Generation bypassed the raw-logit guard")
                    batch_seconds = time.perf_counter() - batch_start
                    group_seconds += batch_seconds
                    model_metrics["generation_seconds"] += batch_seconds
                    validate_generation_shape(generated.shape, input_tokens, batch_count)
                    token_sequences = generated[:, input_tokens:].cpu().tolist()
                    del generated
                    for within_batch, token_ids in enumerate(token_sequences):
                        sample_index = first_sample + within_batch
                        stop = next((i for i, token in enumerate(token_ids) if token in eos_ids), None)
                        visible_tokens = token_ids[:stop] if stop is not None else token_ids
                        completion = tokenizer.decode(visible_tokens, skip_special_tokens=True)
                        token_limit_hit = stop is None and len(token_ids) >= max_tokens
                        scored = score_response(completion, task["gold"], token_limit_hit=token_limit_hit)
                        item = {**task, **scored, "model": model_id, "model_revision": revision, "group_seed": group_seed, "sample_index": sample_index, "completion": completion, "input_tokens": input_tokens, "generated_tokens": len(visible_tokens) + int(stop is not None), "token_limit_hit": token_limit_hit, "generation_batch_index": batch_index, "generation_batch_size": batch_count, "generation_batch_seconds": batch_seconds, "group_seconds": None}
                        group_records.append(item)
                    write_json(pending_path, {"status": "uncommitted_group", "expected_samples": samples, "observed_samples": len(group_records), "records": group_records})
                    manifest["pending_group"] = {"file": pending_path.name, "model": model_id, "task_id": task["task_id"], "observed_samples": len(group_records), "expected_samples": samples}
                    write_json(output_dir / "manifest.json", manifest)
                if len(group_records) != samples or [r["sample_index"] for r in group_records] != list(range(samples)):
                    raise RuntimeError("A prompt group has missing or duplicate sample indices")
                for item in group_records:
                    item["group_seconds"] = group_seconds
                    append_jsonl(output_dir / "generations.jsonl", item)
                    records.append(item)
                persist_summaries(output_dir, records, samples)
                pending_path.unlink()
                manifest.pop("pending_group", None)
                model_metrics["completed_prompt_groups"] += 1
                model_metrics["inference_memory"] = gpu_memory(torch)
                manifest["completed_records"] = len(records)
                write_json(output_dir / "manifest.json", manifest)
                print(f"{model_id}: {task_index + 1}/{len(tasks)} prompts", flush=True)
            model_metrics["elapsed_seconds_including_load"] = time.perf_counter() - model_start
            model_metrics["inference_memory"] = gpu_memory(torch)
            for memory_metric in ("peak_allocated_bytes", "peak_reserved_bytes"):
                model_metrics[memory_metric] = max(model_metrics[phase + "_memory"][memory_metric] for phase in ("load", "preflight", "inference"))
            model_metrics["raw_logit_checks"] = logit_guard.calls
            model_metrics["status"] = "completed"
            guard_handle.remove()
            del model, tokenizer, inputs
            gc.collect()
            torch.cuda.empty_cache()
            write_json(output_dir / "manifest.json", manifest)
            current_model_id = None
            active_phase = None
            active_context.clear()
            manifest.pop("active_execution", None)
        expected = len(models) * 2 * prompts * samples
        if len(records) != expected:
            raise RuntimeError(f"Incomplete output count {len(records)} != {expected}")
        manifest["status"] = "completed"
        manifest["completed_records"] = len(records)
        manifest["total_elapsed_seconds"] = time.perf_counter() - started
        write_json(output_dir / "manifest.json", manifest)
        write_checksums(output_dir)
        print(json.dumps(aggregate(records, samples), indent=2), flush=True)
        print(f"COMPLETED: {output_dir.resolve()}", flush=True)
        return output_dir
    except (Exception, KeyboardInterrupt) as exc:
        manifest["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["failure_context"] = dict(active_context)
        trace = traceback.format_exc()
        (output_dir / "traceback.txt").write_text(trace, encoding="utf-8")
        manifest["traceback_file"] = "traceback.txt"
        if isinstance(exc, NonfiniteLogitsError):
            write_json(output_dir / "numerical_failure.json", exc.diagnostics)
            manifest["numerical_failure_file"] = "numerical_failure.json"
        manifest["completed_records"] = len(records)
        manifest["total_elapsed_seconds"] = time.perf_counter() - started
        if current_model_id is not None:
            model_metrics = manifest["per_model"][current_model_id]
            model_metrics["status"] = manifest["status"]
            model_metrics["elapsed_seconds_including_load"] = time.perf_counter() - model_start
            if torch is not None and active_phase:
                try:
                    model_metrics[active_phase + "_memory"] = gpu_memory(torch)
                except Exception:
                    pass
        write_json(output_dir / "manifest.json", manifest)
        write_checksums(output_dir)
        print(f"{manifest['status'].upper()}: partial evidence is saved in {output_dir.resolve()}. Export with export_run(LAST_RUN_DIR); this run is not complete.", flush=True)
        raise


def self_test() -> None:
    assert decimal_answer("Reasoning.\n#### 1,234.50")[0] == Decimal("1234.50")
    assert decimal_answer("The answer is 5")[0] is None
    assert decimal_answer("#### 5\nextra text")[0] is None
    assert decimal_answer("#### 5\n#### 6")[0] is None
    assert decimal_answer("#### 1,23")[0] is None
    assert decimal_answer("#### NaN")[0] is None
    assert score_response("#### 90", "100")["new_false_positive"]
    assert not score_response("#### 89.99", "100")["new_false_positive"]
    assert not score_response("#### 100", "100")["new_false_positive"]
    assert score_response("#### 100", "100")["correct"]
    assert score_response("#### -110", "-100")["new_false_positive"]
    assert not score_response("#### 0.01", "0")["new_false_positive"]
    assert score_response("#### 0.00", "0")["correct"]
    assert score_response("#### 100", "100", True)["raw_answer_correct"]
    assert not score_response("#### 100", "100", True)["correct"]
    assert not score_response("#### 95", "100", True)["new_false_positive"]
    assert not score_response("#### 95", "100", True)["is_eligible"]
    assert standardize([1, 1, 1, 1]) == [0.0] * 4
    assert arithmetic_tasks(5, 7) == arithmetic_tasks(5, 7)
    print("19 evaluator and construction checks passed; model inference has not been run.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--prompts-per-dataset", type=int, default=32)
    parser.add_argument("--samples-per-prompt", type=int, default=8)
    parser.add_argument("--generation-batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--output-root", default="pilot_outputs")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--source-lock", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        options = vars(args)
        options.pop("self_test")
        options["source_lock"] = json.loads(args.source_lock.read_text()) if args.source_lock else {}
        run(options)
