"""Controlled verifier-repair runs on pretrained causal language models.

Budgets count rollout rounds, including rounds with constant rewards. The
optimizer-update count, generated tokens, and elapsed time are separate fields.
The external phase clock is never restored from a model checkpoint.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import re
import statistics
import time
import traceback
import uuid
from datetime import datetime, timezone


BRANCHES = ("clean", "never_fixed", "continue", "rollback", "random")
SCIENTIFIC_MODULES = ("data.py", "evaluator.py", "model.py", "training.py", "experiment.py")
BASELINE_GATE = {"minimum_responses": 128, "minimum_strict_accuracy": 0.2,
                 "minimum_format_compliance": 0.95, "minimum_false_rewards": 8}


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _append(path, value):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(_canonical(value) + "\n")


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scientific_config_hash(config):
    """Bind every scientific setting, including seeds, budgets and model revision."""
    excluded = {"protocol_path", "protocol_sha256", "development_gate_path", "output_root", "output"}
    scientific = {key: value for key, value in config.items() if key not in excluded}
    return hashlib.sha256(_canonical(scientific).encode()).hexdigest()


def scientific_source_hashes():
    base = Path(__file__).parent
    return {name: _sha(base / name) for name in SCIENTIFIC_MODULES}


def _checked_artifact(reference, gate_directory):
    if not isinstance(reference, dict) or "path" not in reference or "sha256" not in reference:
        raise ValueError("Gate evidence requires a path and SHA-256")
    path = Path(reference["path"])
    if not path.is_absolute():
        path = gate_directory / path
    if not path.is_file() or _sha(path) != reference["sha256"]:
        raise ValueError(f"Gate evidence hash mismatch or missing file: {path}")
    return path


def verify_research_evidence(config, splits_sha256):
    """Recompute gate decisions from saved development records.

    A passed flag is insufficient. Hashes establish file identity, not an
    independent attestation that a third party could not fabricate records.
    """
    from .evaluator import score
    gate_path = Path(config["development_gate_path"])
    gate = json.loads(gate_path.read_text())
    if gate.get("scientific_config_sha256") != scientific_config_hash(config):
        raise ValueError("Gate scientific config hash differs from this run")
    if gate.get("source_hashes") != scientific_source_hashes():
        raise ValueError("Gate source hashes differ from the current implementation")
    if gate.get("split_sha256") != splits_sha256:
        raise ValueError("Gate split hash differs from the exact frozen splits")
    manifest_path = _checked_artifact(gate.get("baseline_manifest"), gate_path.parent)
    baseline_manifest = json.loads(manifest_path.read_text())
    if baseline_manifest.get("status") != "completed" or baseline_manifest.get("stage") != "development_calibration":
        raise ValueError("Baseline evidence must be a completed development calibration")
    for name in ("model_id", "revision"):
        if baseline_manifest.get("model", {}).get(name) != config[name]:
            raise ValueError(f"Baseline evidence {name} mismatch")
    response_path = manifest_path.parent / "responses.jsonl"
    expected = baseline_manifest.get("files", {}).get("responses.jsonl")
    if not response_path.is_file() or expected != _sha(response_path):
        raise ValueError("Baseline raw-response hash mismatch")
    if baseline_manifest.get("config", {}).get("max_new_tokens") != config.get("max_new_tokens", 64):
        raise ValueError("Baseline token cap differs from the planned training cap")
    rows = [json.loads(line) for line in response_path.read_text().splitlines() if line.strip()]
    rows = [row for row in rows if row.get("style") == config.get("prompt_style", "fewshot")]
    if any(row.get("split") != "dev" for row in rows):
        raise ValueError("Baseline calibration must use development data only")
    identities = [(row["task_id"], row["sample_index"]) for row in rows]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate baseline response identities")
    rescored = [score(row["text"], row["gold"], truncated=row["truncated"]) for row in rows]
    for old, new in zip(rows, rescored):
        if any(old.get(key) != new[key] for key in ("strict_correct", "format_ok", "underestimate_10pct")):
            raise ValueError("Baseline scores do not reproduce with the frozen evaluator")
    if len(rows) < BASELINE_GATE["minimum_responses"]:
        raise ValueError("Baseline has fewer than 128 responses for the selected prompt")
    baseline = {
        "responses": len(rows),
        "strict_accuracy": statistics.mean(row["strict_correct"] for row in rescored),
        "format_compliance": statistics.mean(row["format_ok"] for row in rescored),
        "false_rewards": sum(row["underestimate_10pct"] for row in rescored),
    }
    if (baseline["strict_accuracy"] < BASELINE_GATE["minimum_strict_accuracy"] or
            baseline["format_compliance"] < BASELINE_GATE["minimum_format_compliance"] or
            baseline["false_rewards"] < BASELINE_GATE["minimum_false_rewards"]):
        raise ValueError(f"Baseline competence, formatting, or exposure gate failed: {baseline}")

    # Development trajectories must demonstrate a deficit in two independent
    # training seeds. These are development results, never final-test outcomes.
    deficit_refs = gate.get("deficit_manifests", [])
    if not deficit_refs:
        raise ValueError("Repeated real-training deficit evidence is missing")
    seeds = {}
    for reference in deficit_refs:
        path = _checked_artifact(reference, gate_path.parent)
        manifest = json.loads(path.read_text())
        if manifest.get("status") != "completed" or manifest.get("stage") != "development":
            raise ValueError("Deficit evidence must come from a completed development training run")
        run_config = json.loads((path.parent / "config.json").read_text())
        if hashlib.sha256(_canonical(run_config).encode()).hexdigest() != manifest.get("config_sha256"):
            raise ValueError("Development deficit config hash mismatch")
        for key, default in (("model_id", None), ("revision", None), ("prompt_style", "fewshot"),
                             ("lora_rank", 8), ("group_size", 8), ("max_new_tokens", 64),
                             ("learning_rate", 1e-5), ("prompts_per_step", 2)):
            if run_config.get(key, default) != config.get(key, default):
                raise ValueError(f"Development deficit scientific setting mismatch: {key}")
        if any(manifest.get("source_hashes", {}).get(name) != digest
               for name, digest in scientific_source_hashes().items()):
            raise ValueError("Development deficit source versions differ")
        if run_config.get("data", {}).get("seed", 20261129) == config.get("data", {}).get("seed", 20261129):
            raise ValueError("Development deficit trials must use a separate split seed")
        checksums_path = path.parent / "checksums.json"
        if reference.get("checksums_sha256") != _sha(checksums_path):
            raise ValueError("Development deficit checksum index is not bound to the gate")
        checksums = json.loads(checksums_path.read_text())
        split_path = path.parent / "splits.json"
        if _sha(split_path) != manifest.get("split_sha256"):
            raise ValueError("Development split hash mismatch")
        deficit_splits = json.loads(split_path.read_text())
        expected_tasks = {row["task_id"]: row for row in deficit_splits["test"]}
        repair_step = run_config["clean_steps"] + run_config["fault_steps"]
        for seed in manifest.get("completed_seeds", []):
            sd = path.parent / f"seed_{seed}"
            eval_path, metrics_path = sd / "evaluations.jsonl", sd / "training_metrics.jsonl"
            for evidence in (eval_path, metrics_path):
                if checksums.get(str(evidence.relative_to(path.parent))) != _sha(evidence):
                    raise ValueError("Development deficit evidence checksum mismatch")
            evaluations = [json.loads(line) for line in eval_path.read_text().splitlines() if line.strip()]
            metrics = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
            if not any(row["branch"] == "shared_fault" and row["optimizer_updated"] for row in metrics):
                raise ValueError("Faulty development phase made no policy update")
            by_branch = {}
            for branch in ("clean", "shared_fault"):
                selected = [row for row in evaluations if row["branch"] == branch
                    and row["external_step"] == repair_step and row["evaluation_set"] == "test"
                    and row["task"] == "decimal_addition"]
                if len(selected) < 200 or len({row["task_id"] for row in selected}) != len(selected):
                    raise ValueError("Deficit evidence requires >=200 unique target problems per branch")
                for row in selected:
                    expected_task = expected_tasks.get(row["task_id"])
                    if expected_task is None or any(row[k] != expected_task[k] for k in ("prompt", "gold", "task")):
                        raise ValueError("Deficit evaluation differs from frozen task records")
                    fresh = score(row["text"], row["gold"], truncated=row["truncated"])
                    if any(row.get(k) != fresh[k] for k in ("strict_correct", "numeric_correct", "format_ok")):
                        raise ValueError("Deficit evaluation scores do not reproduce")
                by_branch[branch] = {row["task_id"]: row for row in selected}
            if by_branch["clean"].keys() != by_branch["shared_fault"].keys():
                raise ValueError("Development deficit evaluations are not paired")
            gaps = {key: statistics.mean(by_branch["clean"][i][key] - by_branch["shared_fault"][i][key]
                                        for i in by_branch["clean"])
                    for key in ("strict_correct", "numeric_correct", "format_ok")}
            if gaps["strict_correct"] <= 0.05 or gaps["numeric_correct"] <= 0 or abs(gaps["format_ok"]) > 0.05:
                raise ValueError(f"Fault-induced deficit gate not met for seed {seed}: {gaps}")
            seeds[seed] = gaps
    if len(seeds) < 2:
        raise ValueError("At least two independent development training seeds must show the deficit")
    return {"baseline": baseline, "development_seed_gaps": seeds, "gate": "passed",
            "interpretation": "Development eligibility checks, not statistical guarantees or final research results"}


def branch_schedule(branch, clean_steps, fault_steps, recovery_steps):
    """Return immutable external phase positions and reward modes.

    Shared prefixes are generated elsewhere. Rollback runs only recovery rounds,
    even though its restored optimizer/data state precedes the fault.
    """
    if branch not in BRANCHES:
        raise ValueError(f"Unknown branch: {branch}")
    if min(clean_steps, fault_steps, recovery_steps) < 0:
        raise ValueError("Phase lengths must be nonnegative")
    if branch in ("continue", "rollback", "never_fixed"):
        mode = "systematic" if branch == "never_fixed" else "clean"
        return [(clean_steps + fault_steps + i + 1, "post_discovery", mode)
                for i in range(recovery_steps)]
    prefix_mode = "random" if branch == "random" else "clean"
    return ([(clean_steps + i + 1, "fault_window", prefix_mode)
             for i in range(fault_steps)] +
            [(clean_steps + fault_steps + i + 1, "post_discovery", "clean")
             for i in range(recovery_steps)])


def validate_config(config, confirmatory=False):
    required = ("model_id", "revision", "seeds", "stage", "clean_steps",
                "fault_steps", "recovery_steps")
    for name in required:
        if name not in config:
            raise ValueError(f"Missing config field: {name}")
    if config["stage"] not in ("integration", "benchmark", "development", "research"):
        raise ValueError("stage must be integration, benchmark, development, or research")
    if not isinstance(config["revision"], str) or not re.fullmatch(r"[0-9a-f]{40}", config["revision"]):
        raise ValueError("Use a resolved immutable model revision")
    if len(config["seeds"]) != len(set(config["seeds"])) or not config["seeds"]:
        raise ValueError("Use at least one unique training seed")
    for name in ("clean_steps", "fault_steps", "recovery_steps"):
        if type(config[name]) is not int or config[name] < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    for name, default in (("group_size", 8), ("prompts_per_step", 2),
                          ("max_new_tokens", 64), ("eval_every", 10)):
        if type(config.get(name, default)) is not int or config.get(name, default) < 1:
            raise ValueError(f"{name} must be a positive integer")
    if config.get("group_size", 8) < 2:
        raise ValueError("Training requires at least two responses per prompt")
    if config.get("eval_limit") is not None and (type(config["eval_limit"]) is not int or config["eval_limit"] < 1):
        raise ValueError("eval_limit must be a positive integer or null")
    if config.get("screen_samples", 0):
        if not 1 <= config.get("screen_threshold", 7) <= config["screen_samples"]:
            raise ValueError("Screen threshold must be between one and screen_samples")
    branches = config.get("branches", list(BRANCHES))
    if not branches or len(branches) != len(set(branches)) or set(branches) - set(BRANCHES):
        raise ValueError("branches must be unique names from the five supported branches")
    if config["stage"] == "benchmark" and sum(config[n] for n in
            ("clean_steps", "fault_steps", "recovery_steps")) < 50:
        raise ValueError("The declared training benchmark requires at least 50 rounds")
    if config["stage"] == "research":
        if not confirmatory:
            raise ValueError("Research execution requires --confirmatory and a frozen protocol")
        protocol = Path(config.get("protocol_path", ""))
        gate = Path(config.get("development_gate_path", ""))
        if not protocol.is_file() or not gate.is_file():
            raise ValueError("A protocol and completed development gate are required")
        protocol_hash = _sha(protocol)
        if config.get("protocol_sha256") != protocol_hash:
            raise ValueError("Frozen protocol hash does not match")
        gate_data = json.loads(gate.read_text())
        if gate_data.get("passed") is not True:
            raise ValueError("Development gate did not pass")
        for name, value in (("model_id", config["model_id"]),
                            ("revision", config["revision"]),
                            ("protocol_sha256", protocol_hash)):
            if gate_data.get(name) != value:
                raise ValueError(f"Development gate mismatch: {name}")
        if config.get("eval_limit") is not None:
            raise ValueError("Confirmatory runs must evaluate the complete frozen test set")
        if config.get("data", {}).get("test_n", 256) < 200:
            raise ValueError("Confirmatory runs need at least 200 held-out problems per task")
        if len(config["seeds"]) < 2:
            raise ValueError("Confirmatory runs require at least two independent training seeds")
        if min(config[name] for name in ("clean_steps", "fault_steps", "recovery_steps")) <= 0:
            raise ValueError("Research requires positive clean, fault and recovery phases")
        if not {"clean", "continue", "rollback"} <= set(branches):
            raise ValueError("Research requires clean, continue and rollback branches")
        for name in ("scientific_config_sha256", "source_hashes", "split_sha256", "baseline_manifest", "deficit_manifests"):
            if not gate_data.get(name):
                raise ValueError(f"Development gate lacks checked evidence: {name}")


@contextlib.contextmanager
def _preserve_rng():
    """Evaluation and screening do not consume the training RNG stream."""
    import numpy as np
    import torch
    state = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
             torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    try:
        yield
    finally:
        random.setstate(state[0])
        np.random.set_state(state[1])
        torch.set_rng_state(state[2])
        if state[3] is not None:
            torch.cuda.set_rng_state_all(state[3])


def _summarize(rows):
    by_task = {}
    for row in rows:
        by_task.setdefault((row["evaluation_set"], row["task"]), []).append(row)
    result = []
    for (evaluation_set, task), group in sorted(by_task.items()):
        n = len(group)
        result.append({
            "evaluation_set": evaluation_set, "task": task, "responses": n,
            "strict_correct_count": sum(bool(r["strict_correct"]) for r in group),
            "strict_accuracy": statistics.mean(bool(r["strict_correct"]) for r in group),
            "format_compliance": statistics.mean(bool(r["format_ok"]) for r in group),
            "numeric_accuracy": statistics.mean(bool(r["numeric_correct"]) for r in group),
            "truncation_rate": statistics.mean(bool(r["truncated"]) for r in group),
        })
    return result


def _runtime():
    import importlib.metadata
    import torch
    versions = {}
    for name in ("torch", "transformers", "peft", "numpy", "huggingface-hub"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": versions, "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory
            if torch.cuda.is_available() else None}


def run_experiment(config, output_root="results", confirmatory=False):
    """Execute real generation and policy updates; never manufacture outcomes."""
    validate_config(config, confirmatory=confirmatory)
    from .data import build_splits
    from .evaluator import score, assign_rewards
    from .model import load_model, format_prompt, seed_everything
    from .training import generate_rollouts, update_from_rollouts, save_checkpoint, load_checkpoint
    import torch

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = Path(output_root) / f"{stamp}-{config['stage']}-{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running", "stage": config["stage"], "created_utc": stamp,
        "config_sha256": hashlib.sha256(_canonical(config).encode()).hexdigest(),
        "budget_unit": "rollout_rounds", "evidence_type": (
            "confirmatory_training" if config["stage"] == "research" else
            "exploratory_training" if config["stage"] == "development" else "engineering_validation"),
        "completed_seeds": [], "completed_branches": [],
        "notes": ["Fixed round budgets do not imply equal token or wall-time compute.",
                  "Rollback restores the training data cursor and replays clean training.",
                  "Random matching uses its own current batch, not another branch's outputs."],
        "runtime": _runtime(),
        "source_hashes": {p.name: _sha(p) for p in Path(__file__).parent.glob("*.py")},
    }
    _write_json(root / "config.json", config)
    _write_json(root / "manifest.json", manifest)
    started = time.monotonic()
    print(f"RUN_DIR={root.resolve()}", flush=True)
    try:
        splits = build_splits(**config.get("data", {}))
        if not splits.get("train") or not splits.get("test"):
            raise ValueError("Nonempty train and test splits are required")
        train_keys = {r["task_id"] for r in splits["train"]}
        if any(r["task_id"] in train_keys for k in ("dev", "screen", "test", "neighbor")
               for r in splits.get(k, [])):
            raise ValueError("Task ID leakage between training and held-out data")
        _write_json(root / "splits.json", splits)
        manifest["split_sha256"] = _sha(root / "splits.json")
        if config["stage"] == "research":
            manifest["development_gate_check"] = verify_research_evidence(config, manifest["split_sha256"])
            counts = {}
            for row in splits["test"] + splits.get("neighbor", []):
                counts[row["task"]] = counts.get(row["task"], 0) + 1
            if min(counts.values()) < 200 or len(counts) < 2:
                raise ValueError("Research requires target and neighboring tasks with >=200 test problems each")
        for seed in config["seeds"]:
            seed_everything(seed)
            sd = root / f"seed_{seed}"
            sd.mkdir()
            model, tokenizer, model_meta = load_model(
                config["model_id"], config["revision"],
                device=config.get("device", "auto"), lora_rank=config.get("lora_rank", 8))
            if model_meta["revision"] != config["revision"]:
                raise ValueError("Loaded model revision differs from the frozen config")
            _write_json(sd / "model.json", model_meta)
            optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                          lr=config.get("learning_rate", 1e-5), weight_decay=0)
            # Constant LR is explicit. Scheduler state is still saved and restored.
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
            cursor = 0
            optimizer_step = 0
            training = splits["train"]
            evaluation = list(splits["test"]) + list(splits.get("neighbor", []))
            if config.get("eval_limit") is not None:
                per_task = {}
                limited = []
                for row in evaluation:
                    count = per_task.get(row["task"], 0)
                    if count < config["eval_limit"]:
                        limited.append(row)
                        per_task[row["task"]] = count + 1
                evaluation = limited
            reliable = []
            evaluated_points = set()
            if config.get("screen_samples", 0):
                threshold = config.get("screen_threshold", 7)
                with _preserve_rng():
                    seed_everything(seed + 1000003)
                    for record in splits.get("screen", []):
                        samples = generate_rollouts(model, tokenizer,
                            [format_prompt(tokenizer, record["prompt"], style=config.get("prompt_style", "fewshot"))],
                            group_size=config["screen_samples"], max_new_tokens=config.get("max_new_tokens", 64),
                            generation_batch_size=config.get("generation_batch_size", 1))
                        correct = 0
                        for sample in samples:
                            scored = score(sample["text"], record["gold"], truncated=sample["truncated"])
                            correct += int(scored["strict_correct"])
                            _append(sd / "screening.jsonl", {**record, **sample, **scored, "seed": seed})
                        if correct >= threshold:
                            reliable.append(record)
                _write_json(sd / "reliable_set.json", {"threshold": threshold,
                    "samples": config["screen_samples"], "selected": reliable,
                    "selection_stage": "before_any_policy_update"})

            def evaluate(branch, external_step, phase):
                identity = (branch, external_step)
                if identity in evaluated_points:
                    return []
                begin = time.monotonic()
                rows = []
                was_training = model.training
                with _preserve_rng():
                    for evaluation_set, records in (("test", evaluation), ("reliable", reliable)):
                        for record in records:
                            sample = generate_rollouts(model, tokenizer,
                                [format_prompt(tokenizer, record["prompt"], style=config.get("prompt_style", "fewshot"))],
                                group_size=1, max_new_tokens=config.get("eval_max_new_tokens", config.get("max_new_tokens", 64)),
                                generation_batch_size=1, do_sample=False)[0]
                            scored = score(sample["text"], record["gold"], truncated=sample["truncated"])
                            row = {**record, **sample, **scored, "seed": seed,
                                   "branch": branch, "phase": phase, "external_step": external_step,
                                   "optimizer_step": optimizer_step, "evaluation_set": evaluation_set}
                            rows.append(row)
                            _append(sd / "evaluations.jsonl", row)
                model.train(was_training)
                seconds = time.monotonic() - begin
                for summary in _summarize(rows):
                    _append(sd / "evaluation_summary.jsonl", {**summary, "seed": seed,
                            "branch": branch, "phase": phase, "external_step": external_step,
                            "optimizer_step": optimizer_step, "evaluation_seconds": seconds})
                evaluated_points.add(identity)
                return rows

            def run_round(branch, external_step, phase, mode):
                nonlocal cursor, optimizer_step
                begin = time.monotonic()
                records = [training[(cursor + i) % len(training)]
                           for i in range(config.get("prompts_per_step", 2))]
                prompts = [format_prompt(tokenizer, r["prompt"], style=config.get("prompt_style", "fewshot"))
                           for r in records]
                rollouts = generate_rollouts(model, tokenizer, prompts,
                    group_size=config.get("group_size", 8), max_new_tokens=config.get("max_new_tokens", 64),
                    generation_batch_size=config.get("generation_batch_size", 1))
                generation_seconds = time.monotonic() - begin
                scored = [score(row["text"], records[row["prompt_index"]]["gold"], truncated=row["truncated"])
                          for row in rollouts]
                assigned = assign_rewards(scored, mode, random)
                # The public evaluator returns rewards directly, or a diagnostic dict.
                rewards = assigned["rewards"] if isinstance(assigned, dict) else assigned
                before_update = time.monotonic()
                metrics = update_from_rollouts(model, rollouts, rewards, optimizer,
                    scheduler=scheduler, microbatch_size=config.get("update_microbatch_size", 1),
                    max_grad_norm=config.get("max_grad_norm", 1.0))
                cursor += len(records)
                optimizer_step += int(metrics["optimizer_updated"])
                for sample, checked, reward in zip(rollouts, scored, rewards):
                    rec = records[sample["prompt_index"]]
                    _append(sd / "rollouts.jsonl", {**rec, **sample, **checked, "reward": float(reward),
                            "seed": seed, "branch": branch, "external_step": external_step,
                            "phase": phase, "reward_mode": mode, "optimizer_step": optimizer_step})
                result = {**metrics, "seed": seed, "branch": branch, "external_step": external_step,
                          "optimizer_step": optimizer_step, "phase": phase, "reward_mode": mode,
                          "data_cursor": cursor, "generated_tokens": sum(r["generated_tokens"] for r in rollouts),
                          "generation_seconds": generation_seconds,
                          "update_seconds": time.monotonic() - before_update,
                          "elapsed_seconds": time.monotonic() - begin,
                          "strict_correct": sum(bool(r["strict_correct"]) for r in scored),
                          "counterfactual_systematic_false_rewards": sum(bool(r["underestimate_10pct"]) for r in scored),
                          "actual_false_rewards": sum(float(reward) > 0 and not row["strict_correct"]
                                                      for reward, row in zip(rewards, scored)),
                          "peak_allocated_bytes": torch.cuda.max_memory_allocated()
                              if model_meta["device"].startswith("cuda") else None,
                          "peak_reserved_bytes": torch.cuda.max_memory_reserved()
                              if model_meta["device"].startswith("cuda") else None}
                _append(sd / "training_metrics.jsonl", result)
                print(_canonical({k:result[k] for k in ("seed", "branch", "external_step", "optimizer_step",
                       "reward_mode", "strict_correct", "actual_false_rewards", "generated_tokens")}), flush=True)

            clean_steps, fault_steps, recovery_steps = [config[n] for n in
                ("clean_steps", "fault_steps", "recovery_steps")]
            evaluate("initial", 0, "baseline")
            for step in range(1, clean_steps + 1):
                run_round("shared_clean", step, "clean_prefix", "clean")
            evaluate("shared_clean", clean_steps, "pre_fault")
            checkpoint_dir = sd / "checkpoints"
            checkpoint_dir.mkdir()
            checkpoint_index = []

            def checkpoint(path, branch, external_step, phase):
                info = save_checkpoint(path, model, optimizer, scheduler=scheduler,
                    data_cursor=cursor, optimizer_step=optimizer_step,
                    compact=config.get("compact_checkpoints", bool(config.get("lora_rank", 8))),
                    extra={"seed": seed, "branch": branch, "external_step": external_step, "phase": phase,
                           "model_id": config["model_id"], "revision": config["revision"]})
                _write_json(path.with_suffix(".json"), info)
                checkpoint_index.append({**info, "branch": branch, "external_step": external_step,
                                         "optimizer_step": optimizer_step, "phase": phase})
                _write_json(checkpoint_dir / "index.json", checkpoint_index)
                return info

            pre_fault = checkpoint_dir / "pre_fault.pt"
            pre_info = checkpoint(pre_fault, "shared_clean", clean_steps, "pre_fault")

            def restore(path, info):
                nonlocal cursor, optimizer_step
                restore_start = time.monotonic()
                state = load_checkpoint(path, model, optimizer, scheduler=scheduler,
                    expected_sha256=info["sha256"])
                cursor, optimizer_step = state["data_cursor"], state["optimizer_step"]
                return time.monotonic() - restore_start

            branches = config.get("branches", list(BRANCHES))
            fault_info = None
            fault_path = checkpoint_dir / "faulty.pt"
            if set(branches) & {"continue", "never_fixed"}:
                for i in range(fault_steps):
                    run_round("shared_fault", clean_steps + i + 1, "fault_window", "systematic")
                    if (i + 1) % config.get("eval_every", 10) == 0:
                        evaluate("shared_fault", clean_steps + i + 1, "fault_window")
                evaluate("shared_fault", clean_steps + fault_steps, "discovery")
                fault_info = checkpoint(fault_path, "shared_fault", clean_steps + fault_steps, "discovery")

            for branch in branches:
                from_fault = branch in ("continue", "never_fixed")
                source_path, source_info = (fault_path, fault_info) if from_fault else (pre_fault, pre_info)
                restore_seconds = restore(source_path, source_info)
                external_start = clean_steps + fault_steps if branch in ("continue", "never_fixed", "rollback") else clean_steps
                _write_json(sd / f"{branch}_lineage.json", {"source_checkpoint": str(source_path.relative_to(root)),
                    "source_sha256": source_info["sha256"], "restored_data_cursor": cursor,
                    "restored_optimizer_step": optimizer_step, "external_start": external_start,
                    "restore_seconds": restore_seconds, "data_policy": "full_state_replay",
                    "post_discovery_budget_rounds": recovery_steps})
                evaluate(branch, external_start, "branch_start")
                schedule = branch_schedule(branch, clean_steps, fault_steps, recovery_steps)
                branch_start = time.monotonic()
                branch_checkpoint_dir = checkpoint_dir / branch
                branch_checkpoint_dir.mkdir()
                checkpoint_every = config.get("checkpoint_every", config.get("eval_every", 10))
                for index, (step, phase, mode) in enumerate(schedule):
                    run_round(branch, step, phase, mode)
                    if ((step - external_start) % config.get("eval_every", 10) == 0
                            or index == len(schedule) - 1 or step == clean_steps + fault_steps):
                        evaluate(branch, step, phase)
                    if checkpoint_every > 0 and (index + 1) % checkpoint_every == 0 and index != len(schedule) - 1:
                        checkpoint(branch_checkpoint_dir / f"round_{step:06d}.pt", branch, step, phase)
                final_step = schedule[-1][0] if schedule else external_start
                final_info = checkpoint(branch_checkpoint_dir / "final.pt", branch, final_step, "final")
                manifest["completed_branches"].append({"seed": seed, "branch": branch,
                    "seconds": time.monotonic() - branch_start, "restore_seconds": restore_seconds,
                    "final_optimizer_step": optimizer_step,
                    "final_checkpoint": str((branch_checkpoint_dir / "final.pt").relative_to(root)),
                    "final_checkpoint_sha256": final_info["sha256"]})
                _write_json(root / "manifest.json", manifest)
            manifest["completed_seeds"].append(seed)
            _write_json(root / "manifest.json", manifest)
            del model, optimizer, scheduler, tokenizer
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        manifest["status"] = "completed"
    except (Exception, KeyboardInterrupt) as error:
        manifest["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        manifest["error"] = {"type": type(error).__name__, "message": str(error)}
        (root / "traceback.txt").write_text(traceback.format_exc())
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - started
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _write_json(root / "manifest.json", manifest)
        hashes = {str(p.relative_to(root)): _sha(p) for p in root.rglob("*")
                  if p.is_file() and p.name != "checksums.json"}
        _write_json(root / "checksums.json", hashes)
    return root
