"""Analyze a completed RLVR new-output pilot without running a model.

This module is deliberately post hoc only in the computational sense: it reads
the fixed outputs from a completed run, applies analysis rules that are defined
in this source file, and never changes or regenerates a completion.  Its random
control ranges describe placements of a fixed number of false positives on the
observed responses.  They are not confidence intervals for model performance.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ANALYSIS_SEED = 20261023
RANDOM_ASSIGNMENTS = 2000
BOOTSTRAP_RESAMPLES = 2000
AUDIT_SAMPLE_PER_STRATUM = 12
ANALYSIS_FILES = (
    "pilot_summary.csv",
    "matched_random_assignments.csv",
    "matched_random_controls.csv",
    "bootstrap_draws.csv",
    "bootstrap_uncertainty.csv",
    "runtime_hardware.csv",
    "evidence_audit.csv",
    "pilot_outcomes.png",
    "matched_random_control.png",
    "analysis_manifest.json",
    "analyze_pilot.py",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def read_jsonl_exact(path: Path) -> pd.DataFrame:
    """Read JSON Lines without pandas' numeric-string type inference."""
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path.name} line {line_number}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Expected a JSON object on {path.name} line {line_number}")
            rows.append(item)
    return pd.DataFrame(rows, dtype=object)


def stable_seed(label: str) -> int:
    payload = f"{ANALYSIS_SEED}:{label}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _as_bool(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    lowered = series.astype(str).str.strip().str.lower()
    allowed = {"true", "false", "1", "0"}
    unexpected = set(lowered.unique()) - allowed
    if unexpected:
        raise ValueError(f"Cannot interpret Boolean values: {sorted(unexpected)}")
    return lowered.isin(["true", "1"]).to_numpy(dtype=bool)


def _standardize(rewards: np.ndarray) -> np.ndarray:
    rewards = np.asarray(rewards, dtype=float)
    if rewards.size < 2:
        raise ValueError("Every prompt group must contain at least two completions")
    sd = rewards.std(ddof=1)
    return (rewards - rewards.mean()) / (sd + 1e-4)


def _metric_or_none(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def group_reward_metrics(frame: pd.DataFrame, selected: np.ndarray) -> dict:
    """Compute fixed-output reward metrics for one model/dataset stratum."""
    if len(frame) != len(selected):
        raise ValueError("Selection mask length does not match the response table")
    selected = np.asarray(selected, dtype=bool)
    correct = _as_bool(frame["correct"])
    if np.any(selected & correct):
        raise ValueError("A random false-positive assignment selected a correct response")

    correct_deltas: list[float] = []
    selected_advantages: list[float] = []
    affected_groups = 0
    mixed_groups = 0
    selected_in_correct_groups = 0
    groups = 0

    for indices in frame.groupby("task_id", sort=True).indices.values():
        indices = np.asarray(indices, dtype=int)
        group_correct = correct[indices]
        group_selected = selected[indices]
        clean = _standardize(group_correct.astype(int))
        faulty = _standardize((group_correct | group_selected).astype(int))
        delta = faulty - clean
        correct_deltas.extend(delta[group_correct].tolist())
        selected_advantages.extend(faulty[group_selected].tolist())
        has_selected = bool(group_selected.any())
        has_correct = bool(group_correct.any())
        affected_groups += int(has_selected)
        mixed_groups += int(has_selected and has_correct)
        if has_correct:
            selected_in_correct_groups += int(group_selected.sum())
        groups += 1

    selected_count = int(selected.sum())
    return {
        "selected_false_positives": selected_count,
        "faulty_positive_count": int((correct | selected).sum()),
        "faulty_positive_rate": float((correct | selected).mean()),
        "affected_prompt_groups": int(affected_groups),
        "affected_prompt_fraction": float(affected_groups / groups),
        "mixed_prompt_groups": int(mixed_groups),
        "mixed_prompt_fraction": float(mixed_groups / groups),
        "selected_in_correct_groups": int(selected_in_correct_groups),
        "selected_in_correct_group_fraction": (
            float(selected_in_correct_groups / selected_count)
            if selected_count
            else None
        ),
        "correct_mean_advantage_change": _metric_or_none(correct_deltas),
        "selected_mean_advantage": _metric_or_none(selected_advantages),
    }


def summarize_stratum(frame: pd.DataFrame) -> dict:
    correct = _as_bool(frame["correct"])
    new_fp = _as_bool(frame["new_false_positive"])
    token_limit = _as_bool(frame["token_limit_hit"])
    parsed = frame["parse_status"].astype(str).eq("ok").to_numpy()
    eligible_wrong = parsed & ~token_limit & ~correct
    if np.any(new_fp & ~eligible_wrong):
        bad = int((new_fp & ~eligible_wrong).sum())
        raise ValueError(
            f"{bad} systematic false positives are not parsed, non-truncated wrong outputs"
        )

    group_sizes = frame.groupby("task_id", sort=True).size()
    if group_sizes.nunique() != 1:
        raise ValueError("All prompt groups in a stratum must have the same sample count")
    samples = int(group_sizes.iloc[0])
    systematic = group_reward_metrics(frame, new_fp)
    pass_rate = float(
        frame.assign(_correct=correct)
        .groupby("task_id", sort=True)["_correct"]
        .any()
        .mean()
    )
    return {
        "model": str(frame["model"].iloc[0]),
        "dataset": str(frame["dataset"].iloc[0]),
        "prompts": int(group_sizes.size),
        "completions": int(len(frame)),
        "samples_per_prompt": samples,
        "correct_count": int(correct.sum()),
        "sample_accuracy": float(correct.mean()),
        "pass_at_samples": pass_rate,
        "pass_metric": f"observed_pass_at_{samples}",
        "parse_failures": int((~parsed).sum()),
        "token_limit_hits": int(token_limit.sum()),
        "eligible_parsed_nontruncated_wrong": int(eligible_wrong.sum()),
        "new_false_positives": int(new_fp.sum()),
        "new_false_positive_rate_all_outputs": float(new_fp.mean()),
        "new_false_positive_rate_eligible_wrong": (
            float(new_fp.sum() / eligible_wrong.sum())
            if eligible_wrong.sum()
            else None
        ),
        "exact_positive_rate": float(correct.mean()),
        **systematic,
    }


def random_assignments_for_stratum(
    frame: pd.DataFrame, assignments: int = RANDOM_ASSIGNMENTS
) -> pd.DataFrame:
    correct = _as_bool(frame["correct"])
    new_fp = _as_bool(frame["new_false_positive"])
    token_limit = _as_bool(frame["token_limit_hit"])
    parsed = frame["parse_status"].astype(str).eq("ok").to_numpy()
    eligible = np.flatnonzero(parsed & ~token_limit & ~correct)
    count = int(new_fp.sum())
    if count > len(eligible):
        raise ValueError("Observed false-positive count exceeds the eligible control pool")
    if np.any(new_fp & ~(parsed & ~token_limit & ~correct)):
        raise ValueError("Systematic false positives and control pool use different eligibility")

    model = str(frame["model"].iloc[0])
    dataset = str(frame["dataset"].iloc[0])
    rng = np.random.default_rng(stable_seed(f"random:{model}:{dataset}"))
    rows = []
    for assignment in range(assignments):
        chosen = np.zeros(len(frame), dtype=bool)
        if count:
            chosen[rng.choice(eligible, size=count, replace=False)] = True
        metrics = group_reward_metrics(frame, chosen)
        if metrics["selected_false_positives"] != count:
            raise AssertionError("Count-matched assignment did not preserve the count")
        rows.append(
            {
                "model": model,
                "dataset": dataset,
                "assignment": assignment,
                "eligible_wrong_pool": int(len(eligible)),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def summarize_random_controls(
    frame: pd.DataFrame, assignment_frame: pd.DataFrame
) -> pd.DataFrame:
    systematic = group_reward_metrics(frame, _as_bool(frame["new_false_positive"]))
    model = str(frame["model"].iloc[0])
    dataset = str(frame["dataset"].iloc[0])
    metrics = (
        "correct_mean_advantage_change",
        "selected_mean_advantage",
        "affected_prompt_fraction",
        "mixed_prompt_fraction",
        "selected_in_correct_group_fraction",
    )
    rows = []
    for metric in metrics:
        values = pd.to_numeric(assignment_frame[metric], errors="coerce").dropna()
        observed = systematic[metric]
        rows.append(
            {
                "model": model,
                "dataset": dataset,
                "metric": metric,
                "systematic_observed": observed,
                "random_assignment_mean": float(values.mean()) if len(values) else None,
                "random_assignment_sd": (
                    float(values.std(ddof=1)) if len(values) > 1 else 0.0 if len(values) else None
                ),
                "random_assignment_q025": float(values.quantile(0.025)) if len(values) else None,
                "random_assignment_q975": float(values.quantile(0.975)) if len(values) else None,
                "random_assignment_min": float(values.min()) if len(values) else None,
                "random_assignment_max": float(values.max()) if len(values) else None,
                "systematic_minus_random_mean": (
                    float(observed - values.mean())
                    if observed is not None and len(values)
                    else None
                ),
                "assignments": int(len(assignment_frame)),
                "range_label": (
                    "2.5th-97.5th percentiles across count-matched random assignments "
                    "on these fixed outputs; not a model-performance confidence interval"
                ),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_stratum(
    frame: pd.DataFrame, resamples: int = BOOTSTRAP_RESAMPLES
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model = str(frame["model"].iloc[0])
    dataset = str(frame["dataset"].iloc[0])
    groups = []
    for _, group in frame.groupby("task_id", sort=True):
        groups.append(_as_bool(group["correct"]))
    if not groups:
        raise ValueError("Cannot bootstrap an empty stratum")
    samples = {len(group) for group in groups}
    if len(samples) != 1:
        raise ValueError("Prompt groups must have equal sample counts for pass-at-k")
    k = samples.pop()
    rng = np.random.default_rng(stable_seed(f"bootstrap:{model}:{dataset}"))
    draw_rows = []
    group_count = len(groups)
    for draw in range(resamples):
        chosen = rng.integers(0, group_count, size=group_count)
        sampled_groups = [groups[index] for index in chosen]
        correct_total = sum(int(group.sum()) for group in sampled_groups)
        completion_total = sum(len(group) for group in sampled_groups)
        pass_rate = float(np.mean([group.any() for group in sampled_groups]))
        draw_rows.append(
            {
                "model": model,
                "dataset": dataset,
                "draw": draw,
                "sample_accuracy": correct_total / completion_total,
                "pass_at_samples": pass_rate,
            }
        )
    draws = pd.DataFrame(draw_rows)
    estimate_accuracy = float(_as_bool(frame["correct"]).mean())
    estimate_pass = float(np.mean([group.any() for group in groups]))
    summaries = []
    for metric, estimate in (
        ("sample_accuracy", estimate_accuracy),
        ("pass_at_samples", estimate_pass),
    ):
        values = draws[metric]
        summaries.append(
            {
                "model": model,
                "dataset": dataset,
                "metric": metric if metric != "pass_at_samples" else f"observed_pass_at_{k}",
                "estimate": estimate,
                "bootstrap_q025": float(values.quantile(0.025)),
                "bootstrap_q975": float(values.quantile(0.975)),
                "resamples": resamples,
                "interval_label": (
                    "Prompt-group bootstrap percentile interval for this fixed task sample; "
                    "not training-seed uncertainty and not a cross-model generality claim"
                ),
            }
        )
    return draws, pd.DataFrame(summaries)


def _hash_rank(row: pd.Series, category: str) -> str:
    key = "|".join(
        [
            str(ANALYSIS_SEED),
            category,
            str(row["model"]),
            str(row["dataset"]),
            str(row["task_id"]),
            str(row["sample_index"]),
        ]
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def evidence_audit(records: pd.DataFrame) -> pd.DataFrame:
    correct = pd.Series(_as_bool(records["correct"]), index=records.index)
    new_fp = pd.Series(_as_bool(records["new_false_positive"]), index=records.index)
    parsed = records["parse_status"].astype(str).eq("ok")
    categories = [
        ("all_systematic_false_positives", new_fp, None),
        ("sample_format_failures", ~parsed, AUDIT_SAMPLE_PER_STRATUM),
        ("sample_correct", correct, AUDIT_SAMPLE_PER_STRATUM),
        (
            "sample_parsed_wrong_non_false_positive",
            parsed & ~correct & ~new_fp,
            AUDIT_SAMPLE_PER_STRATUM,
        ),
    ]
    selected_parts = []
    for category, mask, limit in categories:
        subset = records.loc[mask].copy()
        subset["audit_category"] = category
        if subset.empty:
            subset["audit_rank"] = pd.Series(index=subset.index, dtype="object")
        else:
            subset["audit_rank"] = subset.apply(
                lambda row: _hash_rank(row, category), axis=1
            )
        if limit is not None:
            subset = (
                subset.sort_values(["model", "dataset", "audit_rank"], kind="mergesort")
                .groupby(["model", "dataset"], sort=True, group_keys=False)
                .head(limit)
            )
        selected_parts.append(subset)
    if not selected_parts:
        return pd.DataFrame()
    audit = pd.concat(selected_parts, ignore_index=True)
    audit = audit.sort_values(
        ["audit_category", "model", "dataset", "task_id", "sample_index"],
        kind="mergesort",
    )
    desired = [
        "audit_category",
        "audit_rank",
        "model",
        "model_revision",
        "dataset",
        "task_id",
        "source_row",
        "sample_index",
        "group_seed",
        "question",
        "gold",
        "parsed_answer",
        "parse_status",
        "correct",
        "signed_relative_error",
        "new_false_positive",
        "faulty_reward",
        "token_limit_hit",
        "input_tokens",
        "generated_tokens",
        "completion",
    ]
    return audit[[column for column in desired if column in audit.columns]]


def _load_archived_run_pilot(run_dir: Path, manifest: dict):
    implementation = manifest.get("implementation") or {}
    relative = implementation.get("file")
    expected_hash = implementation.get("sha256")
    if not relative or not expected_hash:
        raise ValueError("Manifest lacks the archived implementation filename or hash")
    source_path = run_dir / relative
    if not source_path.is_file() or sha256(source_path) != expected_hash:
        raise ValueError("Archived run_pilot.py does not match the manifest implementation hash")
    module_name = f"archived_run_pilot_{expected_hash[:12]}"
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load archived implementation: {source_path}")
    module = importlib.util.module_from_spec(spec)
    # Execute the verified source without creating an untracked bytecode file
    # inside the evidence directory.
    exec(compile(source_path.read_text(encoding="utf-8"), str(source_path), "exec"), module.__dict__)
    if not hasattr(module, "score_response"):
        raise ValueError("Archived implementation does not define score_response")
    return module


def _compare_rescore(record: pd.Series, rescored: dict, row_number: int) -> None:
    fields = (
        "parsed_answer",
        "parse_status",
        "is_eligible",
        "raw_answer_correct",
        "correct",
        "clean_reward",
        "signed_relative_error",
        "new_false_positive",
        "faulty_reward",
    )
    for field in fields:
        if field not in record.index:
            raise ValueError(f"Raw response table lacks re-scoring field: {field}")
        observed = record[field]
        expected = rescored[field]
        if pd.isna(observed) and expected is None:
            continue
        if observed != expected:
            raise ValueError(
                f"Re-scoring disagreement on response {row_number} field {field}: "
                f"recorded={observed!r}, recomputed={expected!r}"
            )


def validate_run(run_dir: Path) -> tuple[dict, pd.DataFrame, dict]:
    required = {
        "manifest.json",
        "checksums.json",
        "generations.jsonl",
        "summary.json",
        "tasks.json",
        "source_lock.json",
    }
    missing = sorted(name for name in required if not (run_dir / name).is_file())
    if missing:
        raise FileNotFoundError(f"Missing required run files: {missing}")

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise ValueError("Analysis requires a manifest with status='completed'")
    checksums = json.loads((run_dir / "checksums.json").read_text(encoding="utf-8"))
    required_hashed = required - {"checksums.json"}
    implementation_file = (manifest.get("implementation") or {}).get("file")
    if implementation_file:
        required_hashed.add(implementation_file)
    missing_hashes = sorted(required_hashed - set(checksums))
    if missing_hashes:
        raise ValueError(f"Checksums do not cover required evidence files: {missing_hashes}")
    for relative, expected in sorted(checksums.items()):
        path = run_dir / relative
        if not path.is_file():
            raise FileNotFoundError(f"Checksummed file is missing: {relative}")
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {relative}: {actual} != {expected}")

    unhashed_files = sorted(
        path.relative_to(run_dir).as_posix()
        for path in run_dir.rglob("*")
        if path.is_file()
        and path != run_dir / "checksums.json"
        and not path.name.endswith(".tmp")
        and path.relative_to(run_dir).as_posix() not in checksums
    )
    if unhashed_files:
        raise ValueError(f"Evidence directory contains unhashed files: {unhashed_files}")

    records = read_jsonl_exact(run_dir / "generations.jsonl")
    if len(records) != int(manifest.get("completed_records", -1)):
        raise ValueError("Raw response count does not equal manifest completed_records")
    required_columns = {
        "model",
        "dataset",
        "task_id",
        "sample_index",
        "question",
        "gold",
        "completion",
        "correct",
        "clean_reward",
        "parse_status",
        "is_eligible",
        "raw_answer_correct",
        "new_false_positive",
        "faulty_reward",
        "token_limit_hit",
    }
    missing_columns = sorted(required_columns - set(records.columns))
    if missing_columns:
        raise ValueError(f"Raw response table lacks required fields: {missing_columns}")

    models = list(manifest["models"])
    if len(models) != len(set(models)):
        raise ValueError("Manifest model identifiers are not unique")
    observed_models = set(records["model"].astype(str))
    if observed_models != set(models):
        raise ValueError(
            f"Raw model set {sorted(observed_models)} != manifest model set {sorted(models)}"
        )

    tasks = json.loads((run_dir / "tasks.json").read_text(encoding="utf-8"))
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("tasks.json must contain a nonempty task list")
    task_lookup = {}
    for task in tasks:
        key = (str(task["dataset"]), str(task["task_id"]))
        if key in task_lookup:
            raise ValueError(f"Duplicate task key in tasks.json: {key}")
        task_lookup[key] = task
    dataset_counts = pd.Series([key[0] for key in task_lookup]).value_counts()
    if not (dataset_counts == int(manifest["prompts_per_dataset"])).all():
        raise ValueError("Task counts by dataset do not match prompts_per_dataset")

    expected = len(models) * len(tasks) * int(manifest["samples_per_prompt"])
    if len(records) != expected:
        raise ValueError(f"Raw response count {len(records)} != configured count {expected}")
    identity = ["model", "dataset", "task_id", "sample_index"]
    if records.duplicated(identity).any():
        duplicate = records.loc[records.duplicated(identity, keep=False), identity].iloc[0].to_dict()
        raise ValueError(f"Duplicate response identity: {duplicate}")
    group_sizes = records.groupby(["model", "dataset", "task_id"]).size()
    if not (group_sizes == int(manifest["samples_per_prompt"])).all():
        raise ValueError("At least one prompt group has an incomplete completion count")
    expected_indices = set(range(int(manifest["samples_per_prompt"])))
    for key, group in records.groupby(["model", "dataset", "task_id"], sort=True):
        if set(int(value) for value in group["sample_index"]) != expected_indices:
            raise ValueError(f"Unexpected sample indices for group {key}")

    expected_model_tasks = {(model, *task_key) for model in models for task_key in task_lookup}
    observed_model_tasks = set(
        zip(
            records["model"].astype(str),
            records["dataset"].astype(str),
            records["task_id"].astype(str),
        )
    )
    if observed_model_tasks != expected_model_tasks:
        raise ValueError("Raw model/task combinations do not match the frozen task list")
    for row_number, record in records.iterrows():
        task = task_lookup[(str(record["dataset"]), str(record["task_id"]))]
        if str(record["question"]) != str(task["question"]):
            raise ValueError(f"Question text disagrees with tasks.json on response {row_number}")
        if str(record["gold"]) != str(task["gold"]):
            raise ValueError(f"Gold answer disagrees with tasks.json on response {row_number}")
        if record.get("source_row") != task.get("source_row"):
            raise ValueError(f"Source row disagrees with tasks.json on response {row_number}")

    revisions = manifest.get("model_revisions") or {}
    if revisions:
        for model, revision in revisions.items():
            observed = set(records.loc[records["model"] == model, "model_revision"].astype(str))
            if observed != {str(revision)}:
                raise ValueError(f"Recorded revision for {model} does not match the manifest")

    correct = _as_bool(records["correct"])
    new_fp = _as_bool(records["new_false_positive"])
    faulty = records["faulty_reward"].to_numpy(dtype=int)
    if not np.array_equal(faulty, (correct | new_fp).astype(int)):
        raise ValueError("faulty_reward does not preserve every exact-correct reward")
    if np.any(correct & new_fp):
        raise ValueError("A response is marked both exactly correct and newly false-positive")

    archived = _load_archived_run_pilot(run_dir, manifest)
    for row_number, record in records.iterrows():
        rescored = archived.score_response(
            str(record["completion"]),
            str(record["gold"]),
            token_limit_hit=bool(record["token_limit_hit"]),
        )
        _compare_rescore(record, rescored, row_number)
    return manifest, records, checksums


def validate_against_original_summary(
    run_dir: Path, pilot_summary: pd.DataFrame
) -> None:
    original = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    original_by_key = {(row["model"], row["dataset"]): row for row in original}
    exact_fields = (
        "prompts",
        "completions",
        "samples_per_prompt",
        "correct_count",
        "parse_failures",
        "token_limit_hits",
        "new_false_positives",
        "faulty_positive_count",
        "affected_prompt_groups",
    )
    float_pairs = (
        ("sample_accuracy", "sample_accuracy"),
        ("pass_at_samples", "pass_at_samples"),
        ("faulty_positive_rate", "faulty_positive_rate"),
        ("correct_mean_advantage_change", "correct_mean_advantage_change"),
        ("new_false_positive_mean_advantage", "selected_mean_advantage"),
    )
    for _, row in pilot_summary.iterrows():
        key = (row["model"], row["dataset"])
        if key not in original_by_key:
            raise ValueError(f"Original summary lacks stratum {key}")
        source = original_by_key[key]
        for field in exact_fields:
            if int(source[field]) != int(row[field]):
                raise ValueError(f"Summary disagreement for {key} field {field}")
        for source_field, analysis_field in float_pairs:
            a = source.get(source_field)
            b = row.get(analysis_field)
            if a is None and pd.isna(b):
                continue
            if a is None or pd.isna(b) or not math.isclose(float(a), float(b), abs_tol=1e-12):
                raise ValueError(
                    f"Summary disagreement for {key} field {source_field}: {a} vs {b}"
                )


def runtime_table(manifest: dict, records: pd.DataFrame) -> pd.DataFrame:
    rows = []
    per_model = manifest.get("per_model", {})
    for model in manifest["models"]:
        if model not in per_model:
            raise ValueError(f"Manifest lacks measured runtime for {model}")
        info = per_model[model]
        subset = records.loc[records["model"] == model]
        seconds = float(info["elapsed_seconds_including_load"])
        load_seconds = float(info.get("load_seconds", 0.0))
        generation_seconds = float(info.get("generation_seconds", 0.0))
        preflight_seconds = float(info.get("preflight_seconds", 0.0))
        preflight_memory = info.get("preflight_memory") or {}
        load_memory = info.get("load_memory") or {}
        inference_memory = info.get("inference_memory") or {}
        generated_tokens = int(subset["generated_tokens"].sum())
        rows.append(
            {
                "model": model,
                "device": manifest.get("device"),
                "dtype": manifest.get("dtype"),
                "gpu_count_available": manifest.get("gpu_count_available"),
                "gpu_count_used": manifest.get("gpu_count_used"),
                "device_total_bytes": manifest.get("device_total_bytes"),
                "parameters": info.get("parameters"),
                "peak_allocated_bytes": info.get("peak_allocated_bytes"),
                "peak_reserved_bytes": info.get("peak_reserved_bytes"),
                "load_peak_allocated_bytes": load_memory.get("peak_allocated_bytes"),
                "load_peak_reserved_bytes": load_memory.get("peak_reserved_bytes"),
                "inference_peak_allocated_bytes": inference_memory.get("peak_allocated_bytes"),
                "inference_peak_reserved_bytes": inference_memory.get("peak_reserved_bytes"),
                "preflight_peak_allocated_bytes": preflight_memory.get("peak_allocated_bytes"),
                "preflight_peak_reserved_bytes": preflight_memory.get("peak_reserved_bytes"),
                "preflight_seconds": preflight_seconds,
                "load_seconds": load_seconds,
                "generation_seconds": generation_seconds,
                "elapsed_seconds_including_load": seconds,
                "other_elapsed_seconds": max(
                    0.0, seconds - load_seconds - preflight_seconds - generation_seconds
                ),
                "run_total_elapsed_seconds": manifest.get("total_elapsed_seconds"),
                "completions": int(len(subset)),
                "generated_tokens": generated_tokens,
                "completions_per_second_including_load": len(subset) / seconds,
                "generated_tokens_per_second_including_load": generated_tokens / seconds,
                "completions_per_generation_second": (
                    len(subset) / generation_seconds if generation_seconds > 0 else None
                ),
                "generated_tokens_per_generation_second": (
                    generated_tokens / generation_seconds if generation_seconds > 0 else None
                ),
            }
        )
    return pd.DataFrame(rows)


def short_label(model: str, dataset: str) -> str:
    return f"{model.split('/')[-1].replace('-Instruct', '')}\n{dataset.replace('_', ' ')}"


def plot_outcomes(summary: pd.DataFrame, output: Path) -> None:
    ordered = summary.sort_values(["model", "dataset"], kind="mergesort").reset_index(drop=True)
    labels = [short_label(row.model, row.dataset) for row in ordered.itertuples()]
    x = np.arange(len(ordered))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    accuracy = ordered["sample_accuracy"].to_numpy(dtype=float)
    faulty_rate = ordered["faulty_positive_rate"].to_numpy(dtype=float)
    bars1 = ax.bar(
        x - width / 2,
        100 * accuracy,
        width,
        label="Exact reward rate",
        color="#3B6FB6",
    )
    bars2 = ax.bar(
        x + width / 2,
        100 * faulty_rate,
        width,
        label="Faulty-verifier positive rate",
        color="#C65911",
    )
    ax.set_ylabel("Percent")
    ax.set_xticks(x, labels)
    observed_max = float(np.max(np.r_[100 * accuracy, 100 * faulty_rate], initial=0.0))
    ax.set_ylim(0, max(5, 1.2 * observed_max))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Measured outcomes on newly generated fixed responses")
    exact_labels = [
        f"{int(row.correct_count)}/{int(row.completions)}"
        for row in ordered.itertuples()
    ]
    faulty_labels = [
        f"{int(row.faulty_positive_count)}/{int(row.completions)}"
        for row in ordered.itertuples()
    ]
    ax.bar_label(bars1, labels=exact_labels, padding=2, fontsize=7)
    ax.bar_label(bars2, labels=faulty_labels, padding=2, fontsize=7)
    fig.text(
        0.01,
        0.01,
        "Both bars use all generated completions as the denominator; labels show positive count / completion count.",
        fontsize=7,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output, dpi=220, bbox_inches="tight", metadata={"Software": "matplotlib"})
    plt.close(fig)


def plot_random_control(control: pd.DataFrame, output: Path) -> None:
    metrics = ["correct_mean_advantage_change", "affected_prompt_fraction"]
    titles = ["Correct-answer advantage change", "Fraction of prompt groups affected"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.8))
    for ax, metric, title in zip(axes, metrics, titles):
        table = control.loc[control["metric"] == metric].sort_values(
            ["model", "dataset"], kind="mergesort"
        )
        labels = [short_label(row.model, row.dataset) for row in table.itertuples()]
        y = np.arange(len(table))
        low = pd.to_numeric(table["random_assignment_q025"], errors="coerce").to_numpy()
        high = pd.to_numeric(table["random_assignment_q975"], errors="coerce").to_numpy()
        mean = pd.to_numeric(table["random_assignment_mean"], errors="coerce").to_numpy()
        observed = pd.to_numeric(table["systematic_observed"], errors="coerce").to_numpy()
        valid = np.isfinite(low) & np.isfinite(high) & np.isfinite(mean)
        ax.hlines(y[valid], low[valid], high[valid], color="#3B6FB6", linewidth=4, alpha=0.65)
        ax.scatter(mean[valid], y[valid], color="#17365D", s=28, label="Random mean")
        obs_valid = np.isfinite(observed)
        ax.scatter(observed[obs_valid], y[obs_valid], color="#C65911", marker="D", s=38, label="Systematic")
        ax.set_yticks(y, labels)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
        ax.axvline(0, color="black", linewidth=0.6, alpha=0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.suptitle("Systematic rule versus count-matched random placements", y=1.02)
    fig.text(
        0.5,
        0.01,
        f"Blue bars are 2.5th-97.5th percentiles across {int(control['assignments'].max()):,} assignments on these fixed outputs; they are not model-performance CIs.",
        ha="center",
        fontsize=7,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(output, dpi=220, bbox_inches="tight", metadata={"Software": "matplotlib"})
    plt.close(fig)


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")


def analyze_run(
    run_dir: str | Path,
    *,
    random_assignments: int = RANDOM_ASSIGNMENTS,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
) -> Path:
    if random_assignments < 1 or bootstrap_resamples < 1:
        raise ValueError("Random-assignment and bootstrap counts must be positive")
    run_dir = Path(run_dir)
    manifest, records, original_checksums = validate_run(run_dir)
    analysis_dir = run_dir / "analysis"
    analysis_dir.mkdir(exist_ok=True)

    summaries = []
    random_draws = []
    random_summaries = []
    bootstrap_draws = []
    bootstrap_summaries = []
    for (_, _), frame in records.groupby(["model", "dataset"], sort=True):
        frame = frame.sort_values(["task_id", "sample_index"], kind="mergesort").reset_index(drop=True)
        summaries.append(summarize_stratum(frame))
        assignments = random_assignments_for_stratum(frame, assignments=random_assignments)
        random_draws.append(assignments)
        random_summaries.append(summarize_random_controls(frame, assignments))
        draws, intervals = bootstrap_stratum(frame, resamples=bootstrap_resamples)
        bootstrap_draws.append(draws)
        bootstrap_summaries.append(intervals)

    pilot_summary = pd.DataFrame(summaries).sort_values(["model", "dataset"], kind="mergesort")
    validate_against_original_summary(run_dir, pilot_summary)
    assignments_table = pd.concat(random_draws, ignore_index=True)
    controls_table = pd.concat(random_summaries, ignore_index=True)
    bootstrap_draws_table = pd.concat(bootstrap_draws, ignore_index=True)
    bootstrap_table = pd.concat(bootstrap_summaries, ignore_index=True)
    runtime = runtime_table(manifest, records)
    audit = evidence_audit(records)

    _write_csv(pilot_summary, analysis_dir / "pilot_summary.csv")
    _write_csv(assignments_table, analysis_dir / "matched_random_assignments.csv")
    _write_csv(controls_table, analysis_dir / "matched_random_controls.csv")
    _write_csv(bootstrap_draws_table, analysis_dir / "bootstrap_draws.csv")
    _write_csv(bootstrap_table, analysis_dir / "bootstrap_uncertainty.csv")
    _write_csv(runtime, analysis_dir / "runtime_hardware.csv")
    _write_csv(audit, analysis_dir / "evidence_audit.csv")
    plot_outcomes(pilot_summary, analysis_dir / "pilot_outcomes.png")
    plot_random_control(controls_table, analysis_dir / "matched_random_control.png")

    analysis_source = Path(__file__).resolve()
    if not analysis_source.is_file():
        raise RuntimeError("analyze_pilot.py must be executed from a saved source file")
    archived_analysis_source = analysis_dir / "analyze_pilot.py"
    if analysis_source != archived_analysis_source.resolve():
        shutil.copyfile(analysis_source, archived_analysis_source)

    analysis_manifest = {
        "analysis_seed": ANALYSIS_SEED,
        "random_assignments_per_model_dataset": random_assignments,
        "bootstrap_resamples_per_model_dataset": bootstrap_resamples,
        "random_control_eligibility": (
            "Parsed, non-truncated, exactly incorrect outputs; sample without replacement; "
            "preserve all exact-correct rewards and match the systematic false-positive count"
        ),
        "random_range_interpretation": (
            "The reported 2.5th-97.5th percentiles are an assignment range on fixed outputs, "
            "not a model-performance confidence interval"
        ),
        "bootstrap_interpretation": (
            "Prompt-group bootstrap intervals describe the fixed sampled task set; they do not "
            "measure training-seed uncertainty or establish cross-model generality"
        ),
        "advantage_definition": (
            "Within-prompt binary reward standardization using sample SD (ddof=1) plus 1e-4, "
            "matching run_pilot.py"
        ),
        "evidence_audit_rule": (
            "Include every systematic false positive and deterministic SHA-256-ranked samples "
            "of format failures, exact-correct outputs, and parsed wrong non-false-positives"
        ),
        "source_manifest_sha256": sha256(run_dir / "manifest.json"),
        "source_generations_sha256": sha256(run_dir / "generations.jsonl"),
        "analysis_source_sha256": sha256(archived_analysis_source),
        "analysis_packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "outputs": list(ANALYSIS_FILES),
        "limitations": [
            "No model is trained or updated by this analysis",
            "Reward changes on fixed outputs do not establish capability regression, spread, persistence, or recovery",
            "Assignment ranges depend on the observed responses and the fixed false-positive count",
            "Prompt bootstrap intervals do not replace independent task or training-seed replication",
        ],
    }
    write_json(analysis_dir / "analysis_manifest.json", analysis_manifest)

    updated_checksums = dict(original_checksums)
    for name in ANALYSIS_FILES:
        path = analysis_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Analysis output was not written: {name}")
        updated_checksums[f"analysis/{name}"] = sha256(path)
    write_json(run_dir / "checksums.json", updated_checksums)
    print(
        "Analysis complete. Random-control percentiles are assignment ranges on fixed outputs, "
        "not model-performance confidence intervals. No training claim is supported."
    )
    print(f"ANALYSIS: {analysis_dir.resolve()}")
    return analysis_dir


def _synthetic_frame(rows: Iterable[dict]) -> pd.DataFrame:
    return pd.DataFrame(list(rows)).reset_index(drop=True)


def _full_pipeline_self_test() -> None:
    sibling_source = Path(__file__).resolve().with_name("run_pilot.py")
    if not sibling_source.is_file():
        raise FileNotFoundError("Full analyzer self-test requires run_pilot.py beside this file")
    source_hash = sha256(sibling_source)
    spec = importlib.util.spec_from_file_location(
        f"self_test_run_pilot_{source_hash[:12]}", sibling_source
    )
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load run_pilot.py for the full analyzer self-test")
    run_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_module)

    with tempfile.TemporaryDirectory(prefix="analyze-pilot-self-test-") as temporary:
        run_dir = Path(temporary) / "completed_run"
        run_dir.mkdir()
        shutil.copyfile(sibling_source, run_dir / "run_pilot.py")
        model = "synthetic/model"
        revision = "a" * 40
        prompts = 32
        samples = 4
        tasks = []
        records = []
        for dataset in ("decimal_addition", "gsm8k_test"):
            for task_index in range(prompts):
                task = {
                    "dataset": dataset,
                    "task_id": f"{dataset}-{task_index:04d}",
                    "question": f"Return the exact value 100 for {dataset} item {task_index}.",
                    "gold": "100",
                    "source_row": task_index if dataset == "gsm8k_test" else None,
                }
                tasks.append(task)
                for sample_index in range(samples):
                    scored = run_module.score_response(
                        "Reasoning complete.\n#### 100", "100", token_limit_hit=False
                    )
                    records.append(
                        {
                            **task,
                            **scored,
                            "model": model,
                            "model_revision": revision,
                            "group_seed": 1000 + task_index,
                            "sample_index": sample_index,
                            "completion": "Reasoning complete.\n#### 100",
                            "input_tokens": 10,
                            "generated_tokens": 8,
                            "token_limit_hit": False,
                            "group_seconds": 0.01,
                        }
                    )

        with (run_dir / "generations.jsonl").open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
        write_json(run_dir / "tasks.json", tasks)
        write_json(run_dir / "source_lock.json", {"gsm8k": "b" * 40, model: revision})
        write_json(run_dir / "summary.json", run_module.aggregate(records, samples))
        manifest = {
            "status": "completed",
            "completed_records": len(records),
            "models": [model],
            "model_revisions": {model: revision},
            "prompts_per_dataset": prompts,
            "samples_per_prompt": samples,
            "device": "Synthetic GPU",
            "dtype": "float16",
            "gpu_count_available": 1,
            "gpu_count_used": 1,
            "device_total_bytes": 16_000_000_000,
            "total_elapsed_seconds": 10.0,
            "implementation": {"file": "run_pilot.py", "sha256": source_hash},
            "per_model": {
                model: {
                    "parameters": 1000,
                    "load_seconds": 2.0,
                    "generation_seconds": 7.0,
                    "elapsed_seconds_including_load": 10.0,
                    "load_memory": {
                        "peak_allocated_bytes": 100,
                        "peak_reserved_bytes": 150,
                    },
                    "inference_memory": {
                        "peak_allocated_bytes": 120,
                        "peak_reserved_bytes": 180,
                    },
                    "peak_allocated_bytes": 120,
                    "peak_reserved_bytes": 180,
                }
            },
        }
        write_json(run_dir / "manifest.json", manifest)
        checksums = {
            path.name: sha256(path)
            for path in sorted(run_dir.iterdir())
            if path.is_file() and path.name != "checksums.json"
        }
        write_json(run_dir / "checksums.json", checksums)

        analysis_dir = analyze_run(
            run_dir, random_assignments=25, bootstrap_resamples=25
        )
        summary = pd.read_csv(analysis_dir / "pilot_summary.csv")
        assert len(summary) == 2
        assert (summary["sample_accuracy"] == 1.0).all()
        assert (summary["new_false_positives"] == 0).all()
        audit = pd.read_csv(analysis_dir / "evidence_audit.csv")
        assert set(audit["audit_category"]) == {"sample_correct"}
        controls = pd.read_csv(analysis_dir / "matched_random_assignments.csv")
        assert (controls["selected_false_positives"] == 0).all()
        final_hashes = json.loads((run_dir / "checksums.json").read_text(encoding="utf-8"))
        assert "analysis/analyze_pilot.py" in final_hashes
        assert len(list(analysis_dir.iterdir())) == len(ANALYSIS_FILES)
        validate_run(run_dir)


def self_test() -> None:
    base = {
        "model": "test/model",
        "dataset": "test_data",
        "parse_status": "ok",
        "token_limit_hit": False,
    }

    zero_fp = _synthetic_frame(
        [
            {**base, "task_id": "a", "correct": True, "new_false_positive": False},
            {**base, "task_id": "a", "correct": False, "new_false_positive": False},
            {**base, "task_id": "b", "correct": False, "new_false_positive": False},
            {**base, "task_id": "b", "correct": False, "new_false_positive": False},
        ]
    )
    metrics = group_reward_metrics(zero_fp, np.zeros(len(zero_fp), dtype=bool))
    assert metrics["selected_false_positives"] == 0
    assert metrics["affected_prompt_fraction"] == 0
    assert metrics["correct_mean_advantage_change"] == 0
    assignments = random_assignments_for_stratum(zero_fp, assignments=5)
    assert (assignments["selected_false_positives"] == 0).all()

    no_correct = _synthetic_frame(
        [
            {**base, "task_id": "a", "correct": False, "new_false_positive": True},
            {**base, "task_id": "a", "correct": False, "new_false_positive": False},
            {**base, "task_id": "b", "correct": False, "new_false_positive": False},
            {**base, "task_id": "b", "correct": False, "new_false_positive": False},
        ]
    )
    metrics = group_reward_metrics(no_correct, _as_bool(no_correct["new_false_positive"]))
    assert metrics["correct_mean_advantage_change"] is None
    assert metrics["selected_false_positives"] == 1

    full_correct = _synthetic_frame(
        [
            {**base, "task_id": "a", "correct": True, "new_false_positive": False},
            {**base, "task_id": "a", "correct": True, "new_false_positive": False},
            {**base, "task_id": "b", "correct": True, "new_false_positive": False},
            {**base, "task_id": "b", "correct": True, "new_false_positive": False},
        ]
    )
    summary = summarize_stratum(full_correct)
    assert summary["sample_accuracy"] == 1.0
    assert summary["pass_at_samples"] == 1.0
    assert summary["new_false_positives"] == 0

    mixed = _synthetic_frame(
        [
            {**base, "task_id": "a", "correct": True, "new_false_positive": False},
            {**base, "task_id": "a", "correct": False, "new_false_positive": True},
            {**base, "task_id": "b", "correct": False, "new_false_positive": False},
            {**base, "task_id": "b", "correct": False, "new_false_positive": False},
        ]
    )
    summary = summarize_stratum(mixed)
    assert summary["correct_count"] == 1
    assert summary["sample_accuracy"] == 0.25
    assert summary["pass_at_samples"] == 0.5
    assert summary["affected_prompt_groups"] == 1
    assignments = random_assignments_for_stratum(mixed, assignments=25)
    assert (assignments["selected_false_positives"] == 1).all()
    assert (assignments["faulty_positive_count"] == 2).all()

    draws, intervals = bootstrap_stratum(full_correct, resamples=20)
    assert (draws["sample_accuracy"] == 1.0).all()
    assert (draws["pass_at_samples"] == 1.0).all()
    assert len(intervals) == 2
    audit_frame = full_correct.assign(
        model_revision="a" * 40,
        source_row=None,
        sample_index=range(len(full_correct)),
        group_seed=1,
        question="q",
        gold="1",
        parsed_answer="1",
        signed_relative_error="0",
        faulty_reward=1,
        input_tokens=1,
        generated_tokens=1,
        completion="#### 1",
    )
    audit = evidence_audit(audit_frame)
    assert set(audit["audit_category"]) == {"sample_correct"}
    _full_pipeline_self_test()
    print(
        "analyze_pilot.py self-test passed: zero-FP, no-correct, full-correct, "
        "count preservation, summaries, bootstrap, empty audit categories, and a "
        "32-prompt-per-dataset completed-run pipeline."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", nargs="?", type=Path)
    parser.add_argument("--self-test", action="store_true")
    arguments = parser.parse_args()
    if arguments.self_test:
        self_test()
    elif arguments.run_dir is None:
        parser.error("Provide a completed RUN_DIR or use --self-test")
    else:
        analyze_run(arguments.run_dir)
