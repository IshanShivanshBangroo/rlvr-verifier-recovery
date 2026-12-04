"""Bounded 1.5B development-only GPU check; importing this file runs no model."""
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
import shutil
import sys
import time
import traceback
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
TASKS = "results/prepared_t4_recovery/frozen/splits.json"
TASKS_SHA = "f7fa024e7a6d5a8bf977fef1be5cdccd0545dd8f371ab71a7460653bb120174a"
ARCHIVE_SHA = "482959920b08fd17b947afdd0f047f620ff0f7706c43d2e0afd6478074582807"
ARCHIVE_BYTES = 468397961
SPLITS_MEMBER = "results/research_t4/20261130T053915Z-research-4cdace5f/splits.json"
RUNTIME_REFERENCE = "results/qualification/t4_actual_update_check/manifest.json"
RUNTIME_SHA = "48a7a1723f1954c045b2909ea9cd3cd4b635d9b8c309883545a2617b4162cc0d"
HOLDOUT = "studies/state_repair_extension_20261201/prepared_v2/holdout.json"
HOLDOUT_SHA = "782c0bb7da3d0a74bfb6f6add49be3001526c396d4ff6220972382aed8fa2bc5"
DEVELOPMENT_SHA = "e7c4a6244b78e8b46b06eb505d807017ad34232a7c7e2c2b777f5d62a294cc40"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def check_inputs(root=ROOT, config_path=HERE / "config.json", original_archive=None):
    """Only the existing development file is an allowed question source."""
    config = json.loads(Path(config_path).read_text())
    fixed = dict(model_id=MODEL, revision=REVISION, device="cuda", dtype="float32",
                 lora_rank=8, seed=951031, threads=4, prompt_style="fewshot",
                 group_size=8, prompts_per_step=8, max_new_tokens=32,
                 generation_batch_size=4, eval_generation_batch_size=16,
                 update_microbatch_size=1, learning_rate=1e-4, weight_decay=0.0,
                 max_grad_norm=1.0, reward="clean", tasks_path=TASKS, tasks_sha256=TASKS_SHA,
                 original_archive_sha256=ARCHIVE_SHA, original_archive_bytes=ARCHIVE_BYTES,
                 original_splits_member=SPLITS_MEMBER, runtime_reference_path=RUNTIME_REFERENCE,
                 runtime_reference_sha256=RUNTIME_SHA, max_development_batches=4,
                 selection_rule="first informative exact-reward batch in fixed task order; otherwise stop",
                 holdout_identity_path=HOLDOUT, holdout_identity_sha256=HOLDOUT_SHA,
                 development_tasks_sha256=DEVELOPMENT_SHA,
                 stage="development_gpu_qualification", scientific_evidence=False)
    for key, expected in fixed.items():
        if config.get(key) != expected:
            raise ValueError(f"Fixed qualification setting differs: {key}")
    task_path = Path(root) / TASKS
    if sha(task_path) != TASKS_SHA:
        raise ValueError("Existing development questions changed")
    raw_splits = task_path.read_bytes()
    if original_archive is not None:
        original_archive = Path(original_archive)
        if original_archive.stat().st_size != ARCHIVE_BYTES or sha(original_archive) != ARCHIVE_SHA:
            raise ValueError("Original private archive identity differs")
        with zipfile.ZipFile(original_archive) as archive:
            if archive.namelist().count(SPLITS_MEMBER) != 1:
                raise ValueError("Original split member must appear exactly once")
            raw_splits = archive.read(SPLITS_MEMBER)
        if hashlib.sha256(raw_splits).hexdigest() != TASKS_SHA:
            raise ValueError("Original private split identity differs")
    tasks = json.loads(raw_splits)["dev"]
    canonical_tasks = (json.dumps(tasks, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if hashlib.sha256(canonical_tasks).hexdigest() != DEVELOPMENT_SHA:
        raise ValueError("Original development question-list identity differs")
    ids = [row["task_id"] for row in tasks]
    if len(tasks) != 32 or len(set(ids)) != 32 or any(row["split"] != "dev" for row in tasks):
        raise ValueError("Expected the 32 original development questions")
    for name, count in (("training_task_ids", 32), ("evaluation_task_ids", 16)):
        expected = [f"dev-{i:05d}" for i in range(count)]
        if config.get(name) != expected or ids[:count] != expected:
            raise ValueError(f"Fixed question ordering differs: {name}")
    files = {str(task_path.relative_to(root)): TASKS_SHA}
    holdout_path = Path(root) / HOLDOUT
    if sha(holdout_path) != config["holdout_identity_sha256"]:
        raise ValueError("Fixed holdout identity changed")
    # Identity-only check. Holdout prompts/answers are never passed to the model or copied to output.
    holdout = json.loads(holdout_path.read_text())
    holdout_pairs = {tuple(sorted(row["operands_cents"])) for group in holdout.values() for row in group}
    development_pairs = {tuple(sorted(row["operands_cents"])) for row in tasks}
    if development_pairs & holdout_pairs:
        raise ValueError("Development and fixed holdout operand identities overlap")
    files[HOLDOUT] = sha(holdout_path)
    reference = Path(root) / config["runtime_reference_path"]
    if sha(reference) != config["runtime_reference_sha256"]:
        raise ValueError("Runtime reference changed")
    files[str(reference.relative_to(root))] = sha(reference)
    core = Path(root) / "src/rlvr_recovery"
    actual = {p.name: sha(p) for p in core.glob("*.py")}
    if actual != config["core_sha256"]:
        raise ValueError("Shared core differs from the recorded qualification inputs")
    files.update({f"src/rlvr_recovery/{name}": digest for name, digest in actual.items()})
    return config, tasks, files


def informative_batch(rewards):
    if len(rewards) != 64 or any(reward not in (0.0, 1.0) for reward in rewards):
        raise ValueError("Expected 8 groups of 8 exact binary rewards")
    return any(len(set(rewards[start:start + 8])) > 1 for start in range(0, 64, 8))


def private_output(path, root=ROOT):
    path = Path(path).expanduser().resolve()
    if path == root.resolve() or root.resolve() in path.parents:
        raise ValueError("Qualification outputs and checkpoints must be outside the repository")
    os.umask(0o077)
    path.mkdir(parents=True, mode=0o700, exist_ok=False)
    path.chmod(0o700)
    return path


def state_digest(value):
    """Hash typed nested state, including exact tensor bytes prepared by capture."""
    def convert(item):
        if isinstance(item, bytes):
            return ["bytes", hashlib.sha256(item).hexdigest(), len(item)]
        if isinstance(item, dict):
            pairs = [(convert(k), convert(v)) for k, v in item.items()]
            return ["dict", sorted(pairs, key=lambda pair: json.dumps(pair[0]))]
        if isinstance(item, (list, tuple)):
            return [type(item).__name__, [convert(x) for x in item]]
        if item is None or isinstance(item, (str, bool, int, float)):
            return [type(item).__name__, item]
        raise TypeError(f"Unaccounted checkpoint state type: {type(item)}")
    return hashlib.sha256(json.dumps(convert(value), separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def capture(model, optimizer, scheduler, torch, np):
    def portable(value):
        if isinstance(value, torch.Tensor):
            x = value.detach().cpu().contiguous()
            return {"tensor_dtype": str(x.dtype), "shape": list(x.shape),
                    "bytes": x.reshape(-1).view(torch.uint8).numpy().tobytes()}
        if isinstance(value, np.ndarray):
            return {"numpy_dtype": str(value.dtype), "shape": list(value.shape),
                    "bytes": value.tobytes()}
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {key: portable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(portable(item) for item in value)
        return value
    state = {
        "adapters": {n: p for n, p in model.named_parameters() if p.requires_grad},
        "buffers": dict(model.named_buffers()), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()},
    }
    return {name: state_digest(portable(value)) for name, value in state.items()}


def check_runtime(torch, reference):
    expected = reference["model"]
    actual = {"python": platform.python_version(), "cuda": torch.version.cuda,
              "packages": {name: importlib.metadata.version(name) for name in expected["packages"]}}
    for field in ("python", "cuda", "packages"):
        if actual[field] != expected[field]:
            raise RuntimeError(f"Runtime mismatch for {field}: expected {expected[field]!r}, got {actual[field]!r}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one CUDA GPU is required; no CPU fallback")
    actual["gpu"] = torch.cuda.get_device_name(0)
    if actual["gpu"] != expected["gpu"]:
        raise RuntimeError(f"GPU mismatch: expected {expected['gpu']!r}, got {actual['gpu']!r}")
    actual["gpu_total_bytes"] = torch.cuda.get_device_properties(0).total_memory
    return actual


def run(out_path, original_archive):
    out = private_output(out_path)
    start = time.perf_counter()
    manifest = {"schema_version": 1, "status": "running", "passed": False,
                "stage": "development_gpu_qualification", "scientific_evidence": False,
                "started_utc": datetime.now(timezone.utc).isoformat(), "phase": "inputs",
                "scope": "One disposable update on existing development questions; no heldout evaluation or recovery result."}
    def save(phase=None):
        if phase is not None:
            manifest["phase"] = phase
        manifest["elapsed_seconds"] = time.perf_counter() - start
        write_json(out / "manifest.json", manifest)
    save()
    try:
        if original_archive is None:
            raise ValueError("The original private archive is required before any model call")
        config, tasks, files = check_inputs(original_archive=original_archive)
        source = out / "source"
        source.mkdir()
        for name, expected in files.items():
            if name in (TASKS, HOLDOUT):
                continue
            target = source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
            if sha(target) != expected:
                raise ValueError(f"Input changed while snapshotting: {name}")
        for path in (HERE / "config.json", Path(__file__)):
            shutil.copyfile(path, source / path.name)
        if json.loads((source / "config.json").read_text()) != config:
            raise ValueError("Configuration changed while snapshotting")
        manifest.update(config=config, config_sha256=sha(source / "config.json"),
                        runner_sha256=sha(source / Path(__file__).name),
                        input_sha256=files, source_directory="source",
                        original_archive_sha256=ARCHIVE_SHA, original_archive_verified=True,
                        development_holdout_operand_overlap=0)
        write_json(source / "development_tasks.json", tasks)
        manifest["development_tasks_sha256"] = sha(source / "development_tasks.json")
        if manifest["development_tasks_sha256"] != DEVELOPMENT_SHA:
            raise ValueError("Development source snapshot identity differs")
        save("runtime")
        # Only the verified snapshot is imported. No model or CUDA imports occur on --check-inputs.
        sys.path.insert(0, str(source / "src"))
        from rlvr_recovery.model import load_model, format_prompt, seed_everything
        from rlvr_recovery.evaluator import score, assign_rewards
        from rlvr_recovery.training import generate_rollouts, update_from_rollouts, save_checkpoint, load_checkpoint
        import numpy as np
        import torch
        reference = json.loads((source / config["runtime_reference_path"]).read_text())
        manifest["runtime"] = check_runtime(torch, reference)
        torch.set_num_threads(config["threads"])
        seed_everything(config["seed"])
        torch.cuda.reset_peak_memory_stats()
        save("model_load")
        t = time.perf_counter()
        model, tokenizer, metadata = load_model(MODEL, REVISION, device="cuda", lora_rank=8)
        torch.cuda.synchronize()
        manifest.update(model=metadata, model_load_seconds=time.perf_counter() - t)
        if metadata["revision"] != REVISION or metadata["dtype"] != "float32":
            raise RuntimeError("Loaded model identity or precision differs")
        if any(p.device.type != "cuda" or p.dtype != torch.float32 for p in model.parameters()):
            raise RuntimeError("Every model parameter must be FP32 on CUDA; offload is forbidden")
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                     lr=config["learning_rate"], weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        save("checkpoint_before")
        t = time.perf_counter()
        before = save_checkpoint(out / "before.pt", model, optimizer, scheduler=scheduler,
                                 data_cursor=0, optimizer_step=0, compact=True)
        before_state = capture(model, optimizer, scheduler, torch, np)
        manifest["checkpoint_before_seconds"] = time.perf_counter() - t
        manifest["checkpoint_before"] = before
        save("generation")
        manifest.update(generation_seconds=0.0, generation_batches=[], responses=0)
        with (out / "responses.jsonl").open("w") as f:
            for batch in range(config["max_development_batches"]):
                selected = tasks[batch * 8:(batch + 1) * 8]
                t = time.perf_counter()
                rows = generate_rollouts(model, tokenizer,
                    [format_prompt(tokenizer, row["prompt"], "fewshot") for row in selected],
                    group_size=8, max_new_tokens=32, generation_batch_size=4)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - t
                scored = [score(row["text"], selected[row["prompt_index"]]["gold"], row["truncated"]) for row in rows]
                rewards = assign_rewards(scored, "clean")
                for row, decision, reward in zip(rows, scored, rewards):
                    f.write(json.dumps({**selected[row["prompt_index"]], **row, **decision,
                                        "qualification_batch": batch, "assigned_reward": reward}) + "\n")
                f.flush()
                os.fsync(f.fileno())
                informative = informative_batch(rewards)
                manifest["generation_seconds"] += seconds
                manifest["responses"] += len(rows)
                manifest["generation_batches"].append({"batch": batch, "seconds": seconds,
                    "task_ids": [row["task_id"] for row in selected], "responses": len(rows),
                    "informative": informative})
                save()
                if informative:
                    break
            else:
                raise RuntimeError("No informative exact-reward batch among all 32 fixed development questions; update feasibility remains unqualified")
        cursor = (batch + 1) * 8
        manifest["update_batch"] = batch
        save("update")
        t = time.perf_counter()
        metrics = update_from_rollouts(model, rows, rewards, optimizer, scheduler=scheduler,
                                       microbatch_size=1, max_grad_norm=1.0)
        torch.cuda.synchronize()
        manifest.update(update_seconds=time.perf_counter() - t, update=metrics)
        after_state = capture(model, optimizer, scheduler, torch, np)
        if not metrics["optimizer_updated"] or before_state["adapters"] == after_state["adapters"]:
            raise RuntimeError("No informative real update; retain this failure and stop without retries")
        save("checkpoint_after_and_restore")
        t = time.perf_counter()
        after = save_checkpoint(out / "after.pt", model, optimizer, scheduler=scheduler,
                                data_cursor=cursor, optimizer_step=1, compact=True)
        manifest["checkpoint_after"] = after
        # Deliberately consume every RNG stream. Before/after restoration must recover exact bytes.
        random.random(); np.random.random(); torch.rand(1); torch.rand(1, device="cuda")
        restored = load_checkpoint(out / "before.pt", model, optimizer, scheduler=scheduler,
                                   expected_sha256=before["sha256"])
        if capture(model, optimizer, scheduler, torch, np) != before_state or (restored["data_cursor"], restored["optimizer_step"]) != (0, 0):
            raise RuntimeError("Before checkpoint did not restore the complete recorded state")
        restored = load_checkpoint(out / "after.pt", model, optimizer, scheduler=scheduler,
                                   expected_sha256=after["sha256"])
        if capture(model, optimizer, scheduler, torch, np) != after_state or (restored["data_cursor"], restored["optimizer_step"]) != (cursor, 1):
            raise RuntimeError("After checkpoint did not restore the complete recorded state")
        manifest.update(checkpoint_restore_exact=True, before_state_sha256=before_state,
                        after_state_sha256=after_state,
                        checkpoint_after_and_restore_seconds=time.perf_counter() - t)
        save("development_evaluation")
        t = time.perf_counter()
        evaluation = generate_rollouts(model, tokenizer,
            [format_prompt(tokenizer, row["prompt"], "fewshot") for row in tasks[:16]],
            group_size=1, max_new_tokens=32, generation_batch_size=16, do_sample=False)
        torch.cuda.synchronize()
        manifest["eval16_seconds"] = time.perf_counter() - t
        with (out / "evaluations.jsonl").open("w") as f:
            for row in evaluation:
                task = tasks[row["prompt_index"]]
                f.write(json.dumps({**task, **row, **score(row["text"], task["gold"], row["truncated"])}) + "\n")
        manifest.update(status="completed", passed=True, evaluation_responses=len(evaluation),
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        completed_utc=datetime.now(timezone.utc).isoformat())
        save("completed")
    except BaseException as exc:
        manifest.update(status="failed", passed=False, error=repr(exc))
        (out / "traceback.txt").write_text(traceback.format_exc())
        torch_module = sys.modules.get("torch")
        if torch_module is not None and torch_module.cuda.is_initialized():
            manifest.update(peak_allocated_bytes=torch_module.cuda.max_memory_allocated(),
                            peak_reserved_bytes=torch_module.cuda.max_memory_reserved())
        save()
        raise
    finally:
        write_json(out / "checksums.json", {str(p.relative_to(out)): sha(p)
            for p in sorted(out.rglob("*")) if p.is_file() and p.name != "checksums.json"})
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument("--check-inputs", action="store_true")
    commands.add_argument("--out", type=Path, help="New private directory outside the repository")
    parser.add_argument("--original-archive", type=Path,
                        help="Original private results ZIP, required for GPU execution")
    args = parser.parse_args()
    if args.check_inputs:
        config, _, files = check_inputs(original_archive=args.original_archive)
        print(json.dumps({"status": "inputs_verified", "model_id": config["model_id"],
                          "revision": config["revision"], "files": len(files),
                          "gpu_started": False, "original_archive_verified": args.original_archive is not None}, indent=2))
    else:
        result = run(args.out, args.original_archive)
        print(json.dumps({key: result[key] for key in ("status", "passed", "elapsed_seconds")}, indent=2))


if __name__ == "__main__":
    main()
