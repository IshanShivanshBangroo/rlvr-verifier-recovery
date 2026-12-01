"""Validate resume preflight evidence before invoking the frozen training runner.

This additive wrapper does not change historical source or results. It is only
needed for a future GPU run or resume, not for reanalysis of saved responses.
An absent runtime preflight is allowed: the frozen runner must then perform it.
An existing failed or incomplete receipt is rejected and is never deleted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_object(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def validate_resume(prepared: Path, out: Path, runner: Path) -> dict:
    """Fail before importing model libraries or starting the historical runner."""
    prepared, out, runner = map(Path, (prepared, out, runner))
    frozen = read_object(prepared / "FREEZE.json")
    config_path = prepared / "study_config.json"
    if digest(config_path) != frozen.get("config_sha256"):
        raise ValueError("Prepared study configuration differs from its frozen hash")
    expected_runner = frozen.get("followup_source_hashes", {}).get("run_late_repair.py")
    if not expected_runner or digest(runner) != expected_runner:
        raise ValueError("Selected runner differs from the frozen historical source")
    batch = read_object(config_path).get("eval_generation_batch_size")
    if type(batch) is not int or batch not in (16, 64):
        raise ValueError("Frozen evaluation batch must be integer 16 or 64")

    receipt_path = out / "preflight.json"
    if not receipt_path.exists():
        return {
            "status": "runtime_preflight_required",
            "declared_eval_batch": batch,
            "note": "The frozen runner must perform its runtime preflight before fresh evaluation.",
        }

    receipt = read_object(receipt_path)
    if receipt.get("status") != "passed" or receipt.get("responses_identical") is not True:
        raise ValueError(
            "Existing runtime preflight failed or is incomplete; resume is blocked. "
            "Preserve its receipt and resolve compatibility under a new recorded preparation."
        )
    observed_batch = receipt.get("declared_eval_batch")
    if type(observed_batch) is not int or observed_batch != batch:
        raise ValueError("Existing runtime preflight uses a different evaluation batch")
    for key in ("new_holdout_calls", "new_policy_updates"):
        if type(receipt.get(key)) is not int or receipt[key] != 0:
            raise ValueError(f"Runtime preflight must record integer zero for {key}")
    return {
        "status": "existing_runtime_preflight_verified",
        "declared_eval_batch": batch,
        "receipt_sha256": digest(receipt_path),
        "note": "Receipt fields verified; remaining runtime and source checks stay with the frozen runner.",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runner", "prepared", "source-run", "source-code", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--backup-root", type=Path)
    parser.add_argument("--max-hours", type=float, default=6.0)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Validate receipts without importing or invoking training code")
    args = parser.parse_args(argv)
    result = validate_resume(args.prepared, args.out, args.runner)
    print(json.dumps(result, sort_keys=True), flush=True)
    if args.check_only:
        return 0
    command = [sys.executable, str(args.runner.resolve())]
    for flag, value in (
        ("prepared", args.prepared), ("source-run", args.source_run),
        ("source-code", args.source_code), ("out", args.out),
    ):
        command.extend(["--" + flag, str(value.resolve())])
    command.extend(["--max-hours", str(args.max_hours)])
    if args.backup_root is not None:
        command.extend(["--backup-root", str(args.backup_root.resolve())])
    if args.preflight_only:
        command.append("--preflight-only")
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
