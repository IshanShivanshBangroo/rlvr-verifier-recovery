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
import shutil
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone


BRANCHES = ("clean", "never_fixed", "continue", "rollback", "random")
SCIENTIFIC_MODULES = ("data.py", "evaluator.py", "model.py", "training.py", "experiment.py")
BASELINE_GATE = {"minimum_responses": 128, "minimum_strict_accuracy": 0.2,
                 "minimum_format_compliance": 0.95, "minimum_false_rewards": 8}
RESUME_VERSION = 1


def _peak_rss_bytes():
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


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


def _portable_checkpoint_index(entries, index_path, root):
    """Resolve only expected checkpoint locations within this seed directory.

    Older indexes contained absolute paths. Their original directory may no
    longer exist, so accept the expected suffix only after checking the local
    checkpoint hash. Never open the old absolute location.
    """
    root = Path(root).resolve()
    checkpoint_directory = Path(index_path).resolve().parent
    result = []
    for item in entries:
        branch = item.get("branch")
        if branch == "shared_clean":
            target = checkpoint_directory / "pre_fault.pt"
        elif branch == "shared_fault":
            target = checkpoint_directory / "faulty.pt"
        elif branch in BRANCHES:
            name = "final.pt" if item.get("phase") == "final" else f"round_{item['external_step']:06d}.pt"
            target = checkpoint_directory / branch / name
        else:
            raise ValueError("Checkpoint index contains an unknown branch")
        try:
            relative = target.resolve().relative_to(root)
            target.resolve().relative_to(checkpoint_directory)
        except ValueError:
            raise ValueError("Checkpoint path escapes its run directory") from None
        recorded = Path(item["path"])
        if ".." in recorded.parts:
            raise ValueError("Checkpoint index path contains traversal")
        if recorded.is_absolute():
            if recorded.parts[-len(relative.parts):] != relative.parts:
                raise ValueError("Legacy checkpoint path differs from the expected seed location")
        elif recorded != relative:
            raise ValueError("Checkpoint path differs from the expected seed location")
        if not target.is_file() or _sha(target) != item["sha256"]:
            raise ValueError(f"Checkpoint is missing or altered: {relative}")
        result.append({**item, "path": str(relative)})
    return result


def _restore_append_logs(root, committed_offsets, archive):
    """Discard only uncommitted log tails, retaining them in an attempt archive."""
    discarded = {}
    for path in root.glob("seed_*/*.jsonl"):
        relative = str(path.relative_to(root))
        keep = committed_offsets.get(relative, 0)
        size = path.stat().st_size
        if size < keep:
            raise ValueError(f"Committed log was shortened: {relative}")
        if size > keep:
            with path.open("rb") as stream:
                stream.seek(keep)
                tail = stream.read()
            target = archive / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(tail)
            with path.open("r+b") as stream:
                stream.truncate(keep)
            discarded[relative] = tail.count(b"\n")
    return discarded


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


def _verify_development_fault_exposure(run_config, seed, deficit_splits, metrics, rollouts):
    """Recompute actual faulty-window exposure from hash-bound raw responses.

    These are feasibility checks, not a minimum statistical effect size. An
    affected group may lose all contrast, so its own round need not update.
    """
    from .evaluator import score
    c, f = run_config["clean_steps"], run_config["fault_steps"]
    expected_steps = set(range(c + 1, c + f + 1))
    p, k = run_config.get("prompts_per_step", 2), run_config.get("group_size", 8)
    tasks = {row["task_id"]: row for row in deficit_splits["train"]}
    faulty_metrics = [row for row in metrics if row.get("branch") == "shared_fault"]
    if (len(faulty_metrics) != len(expected_steps) or
            {row.get("external_step") for row in faulty_metrics} != expected_steps):
        raise ValueError("Fault exposure metrics do not cover the complete faulty window")
    by_step = {step: [] for step in expected_steps}
    for row in rollouts:
        if row.get("branch") != "shared_fault":
            continue
        if row.get("external_step") not in by_step:
            raise ValueError("Fault exposure rollout is outside the faulty window")
        by_step[row["external_step"]].append(row)
    totals = {"actual_false_rewards": 0, "false_reward_prompt_groups": 0,
              "mixed_correct_false_reward_groups": 0, "optimizer_updates": 0}
    for metric in faulty_metrics:
        step = metric["external_step"]
        rows = by_step[step]
        expected_indices = {(i, j) for i in range(p) for j in range(k)}
        indices = {(row.get("prompt_index"), row.get("sample_index")) for row in rows}
        if len(rows) != p * k or indices != expected_indices:
            raise ValueError("Fault exposure requires every unique rollout in each prompt group")
        if (metric.get("seed") != seed or metric.get("phase") != "fault_window" or
                metric.get("reward_mode") != "systematic" or
                type(metric.get("optimizer_updated")) is not bool):
            raise ValueError("Fault exposure metric identity or reward mode differs")
        checked = []
        for row in rows:
            expected = tasks.get(row.get("task_id"))
            if (row.get("seed") != seed or row.get("phase") != "fault_window" or
                    row.get("reward_mode") != "systematic" or expected is None or
                    any(row.get(key) != expected[key] for key in ("prompt", "gold", "task"))):
                raise ValueError("Fault exposure rollout differs from its frozen training task")
            fresh = score(row["text"], row["gold"], truncated=row["truncated"])
            if any(row.get(key) != value for key, value in fresh.items()):
                raise ValueError("Fault exposure scores do not reproduce")
            expected_reward = int(fresh["strict_correct"] or fresh["underestimate_10pct"])
            if row.get("reward") != expected_reward:
                raise ValueError("Fault exposure rewards do not preserve correct rewards and the systematic rule")
            checked.append((row, fresh))
        groups = [[pair for pair in checked if pair[0]["prompt_index"] == i] for i in range(p)]
        if any(len({row["task_id"] for row, _ in group}) != 1 for group in groups):
            raise ValueError("Fault exposure prompt group combines different training tasks")
        false_groups = sum(any(row["reward"] > 0 and not fresh["strict_correct"] for row, fresh in group)
                           for group in groups)
        mixed_groups = sum(any(fresh["strict_correct"] for _, fresh in group) and
                           any(row["reward"] > 0 and not fresh["strict_correct"] for row, fresh in group)
                           for group in groups)
        false_rewards = sum(row["reward"] > 0 and not fresh["strict_correct"] for row, fresh in checked)
        reproduced = {"actual_false_rewards": false_rewards,
                      "counterfactual_systematic_false_rewards": sum(fresh["underestimate_10pct"] for _, fresh in checked),
                      "false_reward_prompt_groups": false_groups,
                      "mixed_correct_false_reward_groups": mixed_groups,
                      "strict_correct": sum(fresh["strict_correct"] for _, fresh in checked)}
        if any(metric.get(key) != value for key, value in reproduced.items()):
            raise ValueError("Fault exposure metric counts do not reproduce from raw responses")
        if metric["optimizer_updated"] and all(len({row["reward"] for row, _ in group}) == 1 for group in groups):
            raise ValueError("Constant-reward faulty round incorrectly records a policy update")
        for key in ("actual_false_rewards", "false_reward_prompt_groups", "mixed_correct_false_reward_groups"):
            totals[key] += reproduced[key]
        totals["optimizer_updates"] += int(metric["optimizer_updated"])
    if not totals["optimizer_updates"]:
        raise ValueError("Faulty development phase made no policy update")
    if not totals["actual_false_rewards"]:
        raise ValueError("Faulty development phase has no actual assigned false rewards")
    if not totals["mixed_correct_false_reward_groups"]:
        raise ValueError("Faulty development phase has no mixed correct/false-reward prompt group")
    return totals


def verify_research_evidence(config, splits_sha256, frozen_splits):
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
    final_prompts = {row["prompt"] for key in ("test", "neighbor", "screen")
                     for row in frozen_splits.get(key, [])}
    manifest_path = _checked_artifact(gate.get("baseline_manifest"), gate_path.parent)
    baseline_manifest = json.loads(manifest_path.read_text())
    if baseline_manifest.get("status") != "completed" or baseline_manifest.get("stage") != "development_calibration":
        raise ValueError("Baseline evidence must be a completed development calibration")
    # These modules actually generate/format/score calibration responses. The
    # experiment orchestrator is not used by calibrate.py and is excluded.
    current_sources = scientific_source_hashes()
    for name in ("model.py", "evaluator.py", "data.py", "training.py"):
        if baseline_manifest.get("source_hashes", {}).get(name) != current_sources[name]:
            raise ValueError(f"Baseline calibration source differs or is missing: {name}")
    for name in ("model_id", "revision"):
        if baseline_manifest.get("model", {}).get(name) != config[name]:
            raise ValueError(f"Baseline evidence {name} mismatch")
    response_path = manifest_path.parent / "responses.jsonl"
    expected = baseline_manifest.get("files", {}).get("responses.jsonl")
    if not response_path.is_file() or expected != _sha(response_path):
        raise ValueError("Baseline raw-response hash mismatch")
    if baseline_manifest.get("config", {}).get("max_new_tokens") != config.get("max_new_tokens", 64):
        raise ValueError("Baseline token cap differs from the planned training cap")
    expected_decoding = {"do_sample": True, "temperature": 1.0, "top_p": 1.0,
                         "top_k": 0, "repetition_penalty": 1.0, "num_beams": 1}
    if baseline_manifest.get("decoding") != expected_decoding:
        raise ValueError("Baseline decoding must match the explicit training distribution")
    if config.get("prompt_style", "fewshot") not in baseline_manifest.get("config", {}).get("styles", []):
        raise ValueError("Selected prompt style was not calibrated")
    rows = [json.loads(line) for line in response_path.read_text().splitlines() if line.strip()]
    rows = [row for row in rows if row.get("style") == config.get("prompt_style", "fewshot")]
    if any(row.get("split") != "dev" for row in rows):
        raise ValueError("Baseline calibration must use development data only")
    if any(row["prompt"] in final_prompts for row in rows):
        raise ValueError("Baseline development prompts overlap final held-out prompts")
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
    seeds, exposure_by_seed = {}, {}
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
        if any(row["prompt"] in final_prompts for records in deficit_splits.values() for row in records):
            raise ValueError("Development training records overlap final held-out prompts")
        expected_tasks = {row["task_id"]: row for row in deficit_splits["test"]}
        repair_step = run_config["clean_steps"] + run_config["fault_steps"]
        for seed in manifest.get("completed_seeds", []):
            sd = path.parent / f"seed_{seed}"
            eval_path, metrics_path = sd / "evaluations.jsonl", sd / "training_metrics.jsonl"
            rollout_path = sd / "rollouts.jsonl"
            for evidence in (eval_path, metrics_path, rollout_path):
                if checksums.get(str(evidence.relative_to(path.parent))) != _sha(evidence):
                    raise ValueError("Development deficit evidence checksum mismatch")
            evaluations = [json.loads(line) for line in eval_path.read_text().splitlines() if line.strip()]
            metrics = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
            rollouts = [json.loads(line) for line in rollout_path.read_text().splitlines() if line.strip()]
            exposure_by_seed[seed] = _verify_development_fault_exposure(
                run_config, seed, deficit_splits, metrics, rollouts)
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
    return {"baseline": baseline, "development_seed_gaps": seeds,
            "development_seed_exposure": exposure_by_seed, "gate": "passed",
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
                          ("max_new_tokens", 64), ("eval_every", 10),
                          ("eval_generation_batch_size", 1)):
        if type(config.get(name, default)) is not int or config.get(name, default) < 1:
            raise ValueError(f"{name} must be a positive integer")
    if config.get("group_size", 8) < 2:
        raise ValueError("Training requires at least two responses per prompt")
    if type(config.get("resume_every", config.get("eval_every", 10))) is not int or config.get("resume_every", config.get("eval_every", 10)) < 1:
        raise ValueError("resume_every must be a positive integer")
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
            "torch_num_threads": torch.get_num_threads(),
            "cuda_device_count": torch.cuda.device_count(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory
            if torch.cuda.is_available() else None}


@contextlib.contextmanager
def _run_directory_lock(root):
    """Refuse a second writer if a disconnected child process is still alive."""
    import fcntl
    with (root / ".run.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another process still owns this run directory") from None
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def run_experiment(config, output_root="results", confirmatory=False, resume_dir=None):
    """Execute real generation and policy updates; never manufacture outcomes."""
    validate_config(config, confirmatory=confirmatory)
    from .data import build_splits
    from .evaluator import score, assign_rewards
    from .model import load_model, format_prompt, seed_everything
    from .training import generate_rollouts, update_from_rollouts, save_checkpoint, load_checkpoint
    import torch

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = (Path(resume_dir) if resume_dir is not None else
            Path(output_root) / f"{stamp}-{config['stage']}-{uuid.uuid4().hex[:8]}").resolve()
    if resume_dir is None:
        root.mkdir(parents=True, exist_ok=False)
    with _run_directory_lock(root):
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
            "resume_version": RESUME_VERSION,
            "peak_process_rss_bytes": _peak_rss_bytes(),
        }
        source_hashes = manifest["source_hashes"]
        resume_payload = None
        progress = {"seed_index": 0, "stage": "initialize", "next_round": 0,
                    "branch_index": 0, "branch_started": False}
        elapsed_before = 0
        if resume_dir is not None:
            if not (root / "resume.json").is_file():
                raise ValueError("This run has no committed orchestration checkpoint; start a new run")
            existing_config = json.loads((root / "config.json").read_text())
            previous = json.loads((root / "manifest.json").read_text())
            if _canonical(existing_config) != _canonical(config) or previous["config_sha256"] != manifest["config_sha256"]:
                raise ValueError("Resume config differs from the original run")
            if previous.get("source_hashes") != source_hashes:
                raise ValueError("Resume requires the exact original source files")
            current_runtime = manifest["runtime"]
            for key in ("python", "packages", "cuda_available", "cuda_device_count", "gpu_name"):
                if previous["runtime"].get(key) != current_runtime.get(key):
                    raise ValueError(f"Resume environment differs: {key}")
            torch.set_num_threads(previous["runtime"].get("torch_num_threads", torch.get_num_threads()))
            if previous["status"] == "completed":
                return root
            resume_payload = json.loads((root / "resume.json").read_text())
            if resume_payload.get("version") != RESUME_VERSION:
                raise ValueError("Unsupported orchestration checkpoint version")
            if (resume_payload.get("config_sha256") != manifest["config_sha256"] or
                    resume_payload.get("source_hashes") != source_hashes):
                raise ValueError("Orchestration checkpoint identity mismatch")
            if _sha(root / "splits.json") != resume_payload["manifest"].get("split_sha256"):
                raise ValueError("Resume data splits differ from the frozen original")
            checkpoint_path = root / resume_payload["checkpoint"]["relative_path"]
            if not checkpoint_path.is_file() or _sha(checkpoint_path) != resume_payload["checkpoint"]["sha256"]:
                raise ValueError("Orchestration checkpoint is missing or altered")
            for relative, value in resume_payload["logs"].items():
                path = root / relative
                if not path.is_file() or path.stat().st_size < value["bytes"]:
                    raise ValueError(f"Committed log is missing: {relative}")
                with path.open("rb") as stream:
                    if hashlib.sha256(stream.read(value["bytes"])).hexdigest() != value["sha256"]:
                        raise ValueError(f"Committed log prefix changed: {relative}")
            for relative, digest in resume_payload.get("scientific_checkpoints", {}).items():
                path = root / relative
                if not path.is_file() or _sha(path) != digest:
                    raise ValueError(f"Committed scientific checkpoint is missing or altered: {relative}")
            archive = root / "interrupted_attempts" / f"{stamp}-{uuid.uuid4().hex[:8]}"
            archive.mkdir(parents=True)
            shutil.copy2(root / "manifest.json", archive / "manifest.json")
            if (root / "traceback.txt").is_file():
                shutil.copy2(root / "traceback.txt", archive / "traceback.txt")
            discarded = _restore_append_logs(root, {k: v["bytes"] for k, v in resume_payload["logs"].items()}, archive)
            saved_json = resume_payload.get("json_artifacts", {})
            for path in root.glob("seed_*/**/*.json"):
                relative = str(path.relative_to(root))
                original = saved_json.get(relative)
                if original is None or json.loads(path.read_text()) != original:
                    destination = archive / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(path, destination)
            for relative, value in saved_json.items():
                _write_json(root / relative, value)
            for path in root.glob("seed_*/**/*.pt"):
                relative = str(path.relative_to(root))
                if relative not in resume_payload.get("scientific_checkpoints", {}):
                    destination = archive / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(path, destination)
            manifest = resume_payload["manifest"]
            elapsed_before = previous.get("elapsed_seconds", manifest.get("elapsed_seconds", 0))
            manifest["resume_history"] = previous.get("resume_history", []) + [{
                "resumed_utc": datetime.now(timezone.utc).isoformat(), "prior_status": previous["status"],
                "prior_error": previous.get("error"), "discarded_uncommitted_log_rows": discarded,
                "archive": str(archive.relative_to(root))}]
            manifest["status"] = "running"
            manifest.pop("error", None)
            manifest.pop("finished_utc", None)
            progress = resume_payload["progress"]
        else:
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
            split_bytes = (json.dumps(splits, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
            split_digest = hashlib.sha256(split_bytes).hexdigest()
            if resume_payload is not None:
                if manifest.get("split_sha256") != split_digest or _sha(root / "splits.json") != split_digest:
                    raise ValueError("Resume data splits differ from the frozen original")
            else:
                _write_json(root / "splits.json", splits)
                manifest["split_sha256"] = split_digest
            if config["stage"] == "research":
                manifest["development_gate_check"] = verify_research_evidence(config, manifest["split_sha256"], splits)
                counts = {}
                for row in splits["test"] + splits.get("neighbor", []):
                    counts[row["task"]] = counts.get(row["task"], 0) + 1
                if min(counts.values()) < 200 or len(counts) < 2:
                    raise ValueError("Research requires target and neighboring tasks with >=200 test problems each")
            for seed_index, seed in enumerate(config["seeds"]):
                if seed_index < progress["seed_index"]:
                    continue
                seed_everything(seed)
                sd = root / f"seed_{seed}"
                sd.mkdir(exist_ok=True)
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
                checkpoint_dir = sd / "checkpoints"
                checkpoint_dir.mkdir(exist_ok=True)
                checkpoint_index = []
                if resume_payload is not None and resume_payload.get("checkpoint_seed_index") == seed_index:
                    state = load_checkpoint(root / resume_payload["checkpoint"]["relative_path"], model, optimizer,
                        scheduler=scheduler, expected_sha256=resume_payload["checkpoint"]["sha256"])
                    cursor, optimizer_step = state["data_cursor"], state["optimizer_step"]
                    checkpoint_index = _portable_checkpoint_index(
                        resume_payload.get("checkpoint_index", []), checkpoint_dir / "index.json", root)
                    _write_json(checkpoint_dir / "index.json", checkpoint_index)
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
                if (sd / "evaluation_summary.jsonl").is_file():
                    for line in (sd / "evaluation_summary.jsonl").read_text().splitlines():
                        row = json.loads(line)
                        evaluated_points.add((row["branch"], row["external_step"]))
                if progress["stage"] != "initialize" and (sd / "reliable_set.json").is_file():
                    reliable = json.loads((sd / "reliable_set.json").read_text())["selected"]

                def initialize_screen():
                    nonlocal reliable
                    reliable = []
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
                    batch_size = config.get("eval_generation_batch_size", 1)
                    with _preserve_rng():
                        for evaluation_set, records in (("test", evaluation), ("reliable", reliable)):
                            for start in range(0, len(records), batch_size):
                                batch = records[start:start + batch_size]
                                samples = generate_rollouts(model, tokenizer,
                                    [format_prompt(tokenizer, record["prompt"], style=config.get("prompt_style", "fewshot"))
                                     for record in batch],
                                    group_size=1, max_new_tokens=config.get("eval_max_new_tokens", config.get("max_new_tokens", 64)),
                                    generation_batch_size=batch_size, do_sample=False)
                                if (len(samples) != len(batch) or
                                        any(type(sample["prompt_index"]) is not int or sample["sample_index"] != 0
                                            for sample in samples) or
                                        {sample["prompt_index"] for sample in samples} != set(range(len(batch)))):
                                    raise RuntimeError("Greedy evaluation requires one indexed response for every input prompt")
                                # Task identity comes from the returned prompt index, not
                                # list position. Store a global index within each eval set.
                                for sample in sorted(samples, key=lambda row: row["prompt_index"]):
                                    record = batch[sample["prompt_index"]]
                                    scored = score(sample["text"], record["gold"], truncated=sample["truncated"])
                                    row = {**record, **sample, **scored, "seed": seed,
                                           "prompt_index": start + sample["prompt_index"],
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
                              "false_reward_prompt_groups": len({sample["prompt_index"] for sample, row, reward
                                  in zip(rollouts, scored, rewards) if reward > 0 and not row["strict_correct"]}),
                              "mixed_correct_false_reward_groups": len(
                                  {sample["prompt_index"] for sample, row, reward in zip(rollouts, scored, rewards)
                                   if reward > 0 and not row["strict_correct"]} &
                                  {sample["prompt_index"] for sample, row in zip(rollouts, scored)
                                   if row["strict_correct"]}),
                              "peak_process_rss_bytes": _peak_rss_bytes(),
                              "peak_allocated_bytes": torch.cuda.max_memory_allocated()
                                  if model_meta["device"].startswith("cuda") else None,
                              "peak_reserved_bytes": torch.cuda.max_memory_reserved()
                                  if model_meta["device"].startswith("cuda") else None}
                    _append(sd / "training_metrics.jsonl", result)
                    print(_canonical({k:result[k] for k in ("seed", "branch", "external_step", "optimizer_step",
                           "reward_mode", "strict_correct", "actual_false_rewards", "generated_tokens")}), flush=True)

                clean_steps, fault_steps, recovery_steps = [config[n] for n in
                    ("clean_steps", "fault_steps", "recovery_steps")]
                resume_every = config.get("resume_every", config.get("eval_every", 10))

                def checkpoint(path, branch, external_step, phase):
                    info = save_checkpoint(path, model, optimizer, scheduler=scheduler,
                        data_cursor=cursor, optimizer_step=optimizer_step,
                        compact=config.get("compact_checkpoints", bool(config.get("lora_rank", 8))),
                        extra={"seed": seed, "branch": branch, "external_step": external_step, "phase": phase,
                               "model_id": config["model_id"], "revision": config["revision"]})
                    info["path"] = str(path.relative_to(root))
                    _write_json(path.with_suffix(".json"), info)
                    checkpoint_index.append({**info, "branch": branch, "external_step": external_step,
                                             "optimizer_step": optimizer_step, "phase": phase})
                    _write_json(checkpoint_dir / "index.json", checkpoint_index)
                    return info

                def commit_resume():
                    nonlocal resume_payload
                    # Alternating slots keep the previous committed checkpoint valid
                    # if the process stops between checkpoint and descriptor writes.
                    sequence = (resume_payload or {}).get("sequence", -1) + 1
                    destination = root / f"resume_state_{sequence % 2}.pt"
                    info = save_checkpoint(destination, model, optimizer, scheduler=scheduler,
                        data_cursor=cursor, optimizer_step=optimizer_step,
                        compact=config.get("compact_checkpoints", bool(config.get("lora_rank", 8))),
                        extra={"seed": seed, "progress": progress})
                    info["path"] = str(destination.relative_to(root))
                    logs = {str(path.relative_to(root)): {"bytes": path.stat().st_size, "sha256": _sha(path)}
                            for path in root.glob("seed_*/*.jsonl")}
                    manifest["elapsed_seconds"] = elapsed_before + time.monotonic() - started
                    manifest["peak_process_rss_bytes"] = max(manifest.get("peak_process_rss_bytes", 0), _peak_rss_bytes())
                    scientific_checkpoints = {}
                    for path in root.glob("seed_*/checkpoints/index.json"):
                        entries = _portable_checkpoint_index(json.loads(path.read_text()), path, root)
                        _write_json(path, entries)
                        for item in entries:
                            scientific_checkpoints[item["path"]] = item["sha256"]
                    json_artifacts = {str(path.relative_to(root)): json.loads(path.read_text())
                                      for path in root.glob("seed_*/**/*.json")}
                    payload = {"version": RESUME_VERSION, "sequence": sequence,
                        "config_sha256": manifest["config_sha256"], "source_hashes": source_hashes,
                        "checkpoint_seed_index": seed_index,
                        "checkpoint": {**info, "relative_path": str(destination.relative_to(root))},
                        "logs": logs, "progress": json.loads(_canonical(progress)),
                        "manifest": json.loads(_canonical(manifest)),
                        "json_artifacts": json_artifacts, "scientific_checkpoints": scientific_checkpoints,
                        "checkpoint_index": json.loads(_canonical(checkpoint_index))}
                    _write_json(root / "resume.json", payload)
                    resume_payload = payload
                    _write_json(root / "manifest.json", manifest)

                def restore(path, info):
                    nonlocal cursor, optimizer_step
                    restore_start = time.monotonic()
                    state = load_checkpoint(path, model, optimizer, scheduler=scheduler,
                        expected_sha256=info["sha256"])
                    cursor, optimizer_step = state["data_cursor"], state["optimizer_step"]
                    return time.monotonic() - restore_start

                pre_fault = checkpoint_dir / "pre_fault.pt"
                fault_path = checkpoint_dir / "faulty.pt"
                branches = config.get("branches", list(BRANCHES))
                if progress["stage"] == "initialize":
                    commit_resume()
                    initialize_screen()
                    evaluate("initial", 0, "baseline")
                    progress.update(stage="clean_prefix", next_round=0)
                    commit_resume()
                if progress["stage"] == "clean_prefix":
                    for index in range(progress["next_round"], clean_steps):
                        run_round("shared_clean", index + 1, "clean_prefix", "clean")
                        progress["next_round"] = index + 1
                        if (index + 1) % resume_every == 0:
                            commit_resume()
                    evaluate("shared_clean", clean_steps, "pre_fault")
                    checkpoint(pre_fault, "shared_clean", clean_steps, "pre_fault")
                    progress.update(stage="shared_fault", next_round=0)
                    commit_resume()
                pre_info = json.loads(pre_fault.with_suffix(".json").read_text())
                if progress["stage"] == "shared_fault":
                    if set(branches) & {"continue", "never_fixed"}:
                        for index in range(progress["next_round"], fault_steps):
                            step = clean_steps + index + 1
                            run_round("shared_fault", step, "fault_window", "systematic")
                            if (index + 1) % config.get("eval_every", 10) == 0:
                                evaluate("shared_fault", step, "fault_window")
                            progress["next_round"] = index + 1
                            if (index + 1) % resume_every == 0:
                                commit_resume()
                        evaluate("shared_fault", clean_steps + fault_steps, "discovery")
                        checkpoint(fault_path, "shared_fault", clean_steps + fault_steps, "discovery")
                    progress.update(stage="branch", next_round=0, branch_index=0, branch_started=False)
                    commit_resume()
                fault_info = json.loads(fault_path.with_suffix(".json").read_text()) if fault_path.exists() else None

                for branch_index in range(progress["branch_index"], len(branches)):
                    branch = branches[branch_index]
                    from_fault = branch in ("continue", "never_fixed")
                    source_path, source_info = (fault_path, fault_info) if from_fault else (pre_fault, pre_info)
                    external_start = clean_steps + fault_steps if branch in ("continue", "never_fixed", "rollback") else clean_steps
                    lineage_path = sd / f"{branch}_lineage.json"
                    if not progress["branch_started"]:
                        restore_seconds = restore(source_path, source_info)
                        _write_json(lineage_path, {"source_checkpoint": str(source_path.relative_to(root)),
                            "source_sha256": source_info["sha256"], "restored_data_cursor": cursor,
                            "restored_optimizer_step": optimizer_step, "external_start": external_start,
                            "restore_seconds": restore_seconds, "data_policy": "full_state_replay",
                            "post_discovery_budget_rounds": recovery_steps})
                        evaluate(branch, external_start, "branch_start")
                        progress.update(branch_index=branch_index, branch_started=True, next_round=0,
                                        branch_committed_seconds=0.0)
                        commit_resume()
                    else:
                        restore_seconds = json.loads(lineage_path.read_text())["restore_seconds"]
                    schedule = branch_schedule(branch, clean_steps, fault_steps, recovery_steps)
                    branch_start = time.monotonic()
                    branch_seconds_before = progress.get("branch_committed_seconds", 0.0)
                    branch_checkpoint_dir = checkpoint_dir / branch
                    branch_checkpoint_dir.mkdir(exist_ok=True)
                    checkpoint_every = config.get("checkpoint_every", config.get("eval_every", 10))
                    for index in range(progress["next_round"], len(schedule)):
                        step, phase, mode = schedule[index]
                        run_round(branch, step, phase, mode)
                        # Every branch shares the same post-discovery evaluation clock.
                        phase_start = clean_steps + fault_steps if phase == "post_discovery" else clean_steps
                        if ((step - phase_start) % config.get("eval_every", 10) == 0
                                or index == len(schedule) - 1 or step == clean_steps + fault_steps):
                            evaluate(branch, step, phase)
                        if checkpoint_every > 0 and (index + 1) % checkpoint_every == 0 and index != len(schedule) - 1:
                            checkpoint(branch_checkpoint_dir / f"round_{step:06d}.pt", branch, step, phase)
                        progress["next_round"] = index + 1
                        if (index + 1) % resume_every == 0:
                            progress["branch_committed_seconds"] = branch_seconds_before + time.monotonic() - branch_start
                            commit_resume()
                    final_step = schedule[-1][0] if schedule else external_start
                    final_info = checkpoint(branch_checkpoint_dir / "final.pt", branch, final_step, "final")
                    manifest["completed_branches"].append({"seed": seed, "branch": branch,
                        "seconds": branch_seconds_before + time.monotonic() - branch_start,
                        "restore_seconds": restore_seconds, "final_optimizer_step": optimizer_step,
                        "final_checkpoint": str((branch_checkpoint_dir / "final.pt").relative_to(root)),
                        "final_checkpoint_sha256": final_info["sha256"]})
                    progress.update(branch_index=branch_index + 1, branch_started=False, next_round=0)
                    commit_resume()
                manifest["completed_seeds"].append(seed)
                progress.update(seed_index=seed_index + 1, stage="initialize", next_round=0,
                                branch_index=0, branch_started=False)
                commit_resume()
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
            manifest["elapsed_seconds"] = elapsed_before + time.monotonic() - started
            manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
            manifest["peak_process_rss_bytes"] = max(manifest.get("peak_process_rss_bytes", 0), _peak_rss_bytes())
            _write_json(root / "manifest.json", manifest)
            hashes = {str(p.relative_to(root)): _sha(p) for p in root.rglob("*")
                      if p.is_file() and p.name not in ("checksums.json", ".run.lock")}
            _write_json(root / "checksums.json", hashes)
        return root
