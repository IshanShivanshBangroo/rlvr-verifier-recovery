#!/usr/bin/env python3
"""Freeze an unrun research configuration only after evidence passes its gates.

This command never generates responses or trains a model. It copies a bounded
evidence subset, preserves the original bytes/hashes, and recomputes eligibility.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import shlex
import shutil
import sys

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from rlvr_recovery.data import build_splits
from rlvr_recovery.experiment import (
    _canonical, _sha, _write_json, scientific_config_hash,
    scientific_source_hashes, validate_config, verify_research_evidence,
)

DECIMAL = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
ARITHMETIC_PROMPT = re.compile(rf"\s*Calculate\s+({DECIMAL})\s+([+-])\s+({DECIMAL})\s*\.\s*", re.I)


def semantic_pair(record):
    """Unordered exact operands, independent of task ID and prompt spelling."""
    match = ARITHMETIC_PROMPT.fullmatch(record["prompt"])
    if match is None:
        raise ValueError("Cannot establish operand identity for a non-arithmetic evidence prompt")
    left, operator, right = Decimal(match[1]), match[2], Decimal(match[3])
    if "operands_cents" in record:
        operands = record["operands_cents"]
        if (not isinstance(operands, list) or len(operands) != 2 or
                any(type(value) is not int for value in operands) or
                tuple(Decimal(value) / 100 for value in operands) != (left, right)):
            raise ValueError("Operand metadata does not match the evidence prompt")
    expected = left + right if operator == "+" else left - right
    if Decimal(record["gold"]) != expected:
        raise ValueError("Evidence reference answer does not match exact operand arithmetic")
    if record.get("task") not in (None, "decimal_addition" if operator == "+" else "decimal_subtraction"):
        raise ValueError("Evidence task label does not match its arithmetic operator")
    return tuple(sorted((left, right)))


def check_semantic_separation(splits, baseline_rows, development_splits):
    seen = {}
    for row in baseline_rows:
        seen.setdefault(semantic_pair(row), "baseline calibration")
    for number, prior in enumerate(development_splits):
        for name, records in prior.items():
            for row in records:
                seen.setdefault(semantic_pair(row), f"development evidence {number + 1}/{name}")
    frozen = set()
    for name, records in splits.items():
        for row in records:
            pair = semantic_pair(row)
            if pair in frozen:
                raise ValueError(f"Repeated operand pair within proposed frozen splits: {row['task_id']}")
            if pair in seen:
                raise ValueError(f"Semantic operand-pair overlap: proposed {name}/{row['task_id']} was seen in {seen[pair]}")
            frozen.add(pair)
    return {"passed": True, "proposed_unique_operand_pairs": len(frozen),
            "prior_unique_operand_pairs": len(seen),
            "scope": "Every proposed split against every supplied baseline/development record; unordered exact operands"}


def _json(path):
    return json.loads(Path(path).read_text())


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _copy_checked(source, destination, expected=None):
    source, destination = Path(source), Path(destination)
    digest = _sha(source)
    if expected is not None and digest != expected:
        raise ValueError(f"Evidence file hash mismatch: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    if _sha(destination) != digest:
        raise ValueError(f"Evidence copy hash mismatch: {destination}")
    return digest


def _snapshot_baseline(path, out):
    path = Path(path).resolve()
    manifest = _json(path)
    if manifest.get("status") != "completed" or manifest.get("stage") != "development_calibration":
        raise ValueError("Baseline must be a completed development calibration")
    target = out / "evidence" / "baseline"
    _copy_checked(path, target / "manifest.json")
    expected = manifest.get("files", {}).get("responses.jsonl")
    if not expected:
        raise ValueError("Baseline manifest does not bind its raw responses")
    _copy_checked(path.parent / "responses.jsonl", target / "responses.jsonl", expected)
    return {"path": "evidence/baseline/manifest.json", "sha256": _sha(path)}, _rows(target / "responses.jsonl")


def _snapshot_development(path, out, number):
    path = Path(path).resolve()
    if path.is_dir():
        path /= "manifest.json"
    manifest = _json(path)
    if manifest.get("status") != "completed" or manifest.get("stage") != "development":
        raise ValueError("Deficit evidence must be a completed development run, not an active or engineering run")
    if not manifest.get("completed_seeds"):
        raise ValueError("Development evidence has no completed seeds")
    config = _json(path.parent / "config.json")
    if hashlib.sha256(_canonical(config).encode()).hexdigest() != manifest.get("config_sha256"):
        raise ValueError("Development configuration does not match its manifest")
    target = out / "evidence" / f"development_{number:02d}"
    checksums = _json(path.parent / "checksums.json")
    for name in ("manifest.json", "config.json", "checksums.json"):
        _copy_checked(path.parent / name, target / name)
    _copy_checked(path.parent / "splits.json", target / "splits.json", manifest["split_sha256"])
    for seed in manifest["completed_seeds"]:
        if type(seed) is not int:
            raise ValueError("Development seed identifiers must be integers")
        for name in ("evaluations.jsonl", "training_metrics.jsonl", "rollouts.jsonl"):
            relative = f"seed_{seed}/{name}"
            if relative not in checksums:
                raise ValueError(f"Development checksum index does not bind {relative}")
            _copy_checked(path.parent / relative, target / relative, checksums[relative])
    reference = {"path": str((target / "manifest.json").relative_to(out)), "sha256": _sha(path),
                 "checksums_sha256": _sha(path.parent / "checksums.json")}
    return reference, _json(target / "splits.json"), config


def prepare_research(template, baseline_manifest, development_runs, protocol, out_dir):
    """Return a saved ready/failed decision. An existing output is never overwritten."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    decision = {"status": "failed", "ready": False, "research_executed": False,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "evidence_type": "research_preparation_only", "checks": {}}
    gate = {"passed": False}
    try:
        config = _json(template)
        config.pop("_template_notice", None)
        if config.get("stage") != "research":
            raise ValueError("The preparation template must use stage=research")
        protocol = Path(protocol)
        if not protocol.is_file() or not protocol.read_text().strip():
            raise ValueError("A nonempty written protocol is required before freezing")
        protocol_hash = _copy_checked(protocol, out / "protocol.md")
        config.update(protocol_path=str(out / "protocol.md"), protocol_sha256=protocol_hash,
                      development_gate_path=str(out / "gate.json"))
        _write_json(out / "config.json", config)
        _copy_checked(template, out / "input_template.json")
        _copy_checked(__file__, out / "prepare_research_source.py")
        for path in (REPOSITORY / "src" / "rlvr_recovery").glob("*.py"):
            _copy_checked(path, out / "src" / "rlvr_recovery" / path.name)
        _copy_checked(REPOSITORY / "scripts" / "run_experiment.py", out / "scripts" / "run_experiment.py")
        source_hashes = scientific_source_hashes()
        splits = build_splits(**config.get("data", {}))
        _write_json(out / "splits.json", splits)
        gate.update(model_id=config["model_id"], revision=config["revision"], protocol_sha256=protocol_hash,
                    scientific_config_sha256=scientific_config_hash(config), source_hashes=source_hashes,
                    split_sha256=_sha(out / "splits.json"), deficit_manifests=[])
        baseline_ref, baseline_rows = _snapshot_baseline(baseline_manifest, out)
        gate["baseline_manifest"] = baseline_ref
        development_data, development_configs = [], []
        for number, path in enumerate(development_runs):
            reference, prior_splits, prior_config = _snapshot_development(path, out, number)
            gate["deficit_manifests"].append(reference)
            development_data.append(prior_splits)
            development_configs.append(prior_config)
        if not development_data:
            raise ValueError("At least one completed development run is required")
        prior_seeds = {seed for previous in development_configs for seed in previous["seeds"]}
        if set(config["seeds"]) & prior_seeds:
            raise ValueError("Final training seeds must be independent of development training seeds")
        decision["checks"]["semantic_separation"] = check_semantic_separation(splits, baseline_rows, development_data)
        _write_json(out / "gate.json", gate)
        # This validator recomputes eligibility and deliberately does not trust
        # the passed flag. Keep passed=false until the evidence actually passes.
        decision["checks"]["evidence"] = verify_research_evidence(config, gate["split_sha256"], splits)
        gate["passed"] = True
        _write_json(out / "gate.json", gate)
        validate_config(config, confirmatory=True)
        decision["checks"]["configuration"] = "passed"
        if scientific_source_hashes() != source_hashes:
            raise ValueError("Scientific source files changed during preparation")
        if any(_sha(out / "src" / "rlvr_recovery" / name) != digest for name, digest in source_hashes.items()):
            raise ValueError("Frozen scientific source differs from the checked implementation")
        decision.update(status="ready", ready=True,
                        note="Eligibility passed. No confirmatory responses or training results were produced.",
                        run_command=shlex.join(["python", str(out / "scripts/run_experiment.py"),
                                                "--config", str(out / "config.json"), "--confirmatory"]))
    except (Exception, KeyboardInterrupt) as error:
        gate["passed"] = False
        decision["error"] = {"type": type(error).__name__, "message": str(error)}
    finally:
        _write_json(out / "gate.json", gate)
        _write_json(out / "decision.json", decision)
        hashes = {str(path.relative_to(out)): _sha(path) for path in out.rglob("*")
                  if path.is_file() and path.name != "freeze_manifest.json"}
        packages = {}
        for name in ("torch", "transformers", "peft", "numpy", "huggingface-hub"):
            try:
                packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pass
        _write_json(out / "freeze_manifest.json", {"status": decision["status"], "research_executed": False,
                    "python": platform.python_version(), "packages": packages, "files": hashes,
                    "evidence_copy": "Selected original evidence files only; training checkpoints are not copied"})
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--baseline-manifest", type=Path, required=True)
    parser.add_argument("--development-run", type=Path, action="append", required=True,
                        help="Completed development directory or manifest; repeat for separate runs")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        decision = prepare_research(args.template, args.baseline_manifest, args.development_run,
                                    args.protocol, args.out_dir)
    except FileExistsError:
        parser.error("Output directory already exists; choose a new directory to preserve the prior decision")
    print(json.dumps(decision, indent=2))
    return 0 if decision["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
