#!/usr/bin/env python3
"""Finalize an already completed RLVR study, leaving frozen evidence unchanged.

Runs only read-only audits and report generation. No model generation or training.
The original monitor remains responsible for the separate raw-evidence archive.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback
import zipfile

HERE = Path(__file__).resolve().parent
SEEDS = (1173, 1271, 1379)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def atomic_json(path, value):
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def tree_digest(root):
    root = Path(root).resolve(strict=True)
    found = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "Input contains a symbolic link: " + str(path))
        if path.is_file():
            found[str(path.relative_to(root))] = {"bytes": path.stat().st_size, "sha256": sha(path)}
    require(bool(found), "Input directory is empty: " + str(root))
    return found


def validate_complete(run, primary, trajectory):
    manifest, config = read(run / "manifest.json"), read(run / "config.json")
    require(manifest.get("status") == "completed" and sorted(manifest.get("completed_seeds", [])) == list(SEEDS),
            "The frozen three-seed experiment is incomplete; finalization is not permitted")
    require(config.get("stage") == "research" and sorted(config.get("seeds", [])) == list(SEEDS), "Unexpected study or seeds")
    require(len(manifest.get("completed_branches", [])) == 15,
            "The three-seed five-condition study needs all 15 completed branches")
    p = read(primary / "primary_analysis.json")
    t = read(trajectory / "audit.json")
    require(p.get("status") == "completed" and p.get("run_id") == run.name,
            "Successful frozen primary analysis for this run is required")
    require(t.get("audit_status") == "passed" and t.get("run_id") == run.name,
            "Successful frozen trajectory audit for this run is required")
    require((trajectory / "recovery_diagnostics.json").is_file(), "Recovery diagnostics missing")
    for relative, expected in p["input_sha256"].items():
        rel = Path(relative)
        require(not rel.is_absolute() and ".." not in rel.parts, "Unsafe primary input path")
        require(sha(run / rel) == expected, "Primary analysis input changed: " + relative)
    return manifest, p, t


def copy_verified(source, destination):
    require(not destination.exists(), "Refusing to replace delivery archive: " + str(destination))
    fd, name = tempfile.mkstemp(prefix="." + destination.name + ".", suffix=".partial", dir=destination.parent)
    temporary = Path(name)
    try:
        with source.open("rb") as incoming, os.fdopen(fd, "wb") as target:
            shutil.copyfileobj(incoming, target, length=1048576)
            target.flush()
            os.fsync(target.fileno())
        expected = sha(source)
        require(temporary.stat().st_size == source.stat().st_size and sha(temporary) == expected,
                "Archive copy differs before commit")
        require(not destination.exists(), "Delivery destination appeared during copy")
        os.replace(temporary, destination)
        require(destination.stat().st_size == source.stat().st_size and sha(destination) == expected,
                "Committed archive readback differs")
        return {"file": destination.name, "bytes": destination.stat().st_size, "sha256": expected,
                "readback_verified": True}
    finally:
        if temporary.exists():
            temporary.unlink()


def pipeline(project_root, run, drive_project, out, runner=subprocess.run):
    project_root, run, drive_project, out = (Path(p).resolve() for p in (project_root, run, drive_project, out))
    require(project_root.is_dir() and run.is_dir() and drive_project.is_dir(), "Existing project, run, and mounted destination folders are required")
    require(not out.exists(), "Use a new finalization output directory")
    require(out != project_root and project_root not in out.parents and out != drive_project and drive_project not in out.parents,
            "Finalization output must be a separate sibling outside source and destination folders")
    primary = project_root / "results/recovery_primary_analysis"
    trajectory = project_root / "results/recovery_trajectory_analysis"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    receipt = {"status": "validating", "run_id": run.name, "started_utc": now(), "model_calls": 0,
               "training_updates": 0, "out": str(out), "stages": [], "pipeline_sha256": sha(__file__)}
    out.mkdir(parents=True)
    logs = out / "logs"
    logs.mkdir()
    # Each invocation retains its own receipt. The convenience latest receipt is
    # updated only after the dated receipt and archive have been verified.
    dated_receipt = drive_project / f"finalization_completion_{run.name}_{stamp}.json"
    input_snapshots = {}
    input_roots = {}
    def persist():
        atomic_json(out / "finalization_completion.json", receipt)
        atomic_json(dated_receipt, receipt)

    def invoke(label, arguments):
        log = logs / (label + ".log")
        event = {"name": label, "started_utc": now(), "command": arguments, "log": str(log.relative_to(out))}
        receipt["stages"].append(event)
        persist()
        env = os.environ.copy()
        env["PYTHONPATH"] = str(project_root / "src")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        with log.open("x") as stream:
            result = runner([sys.executable, *arguments], cwd=project_root, env=env,
                            stdout=stream, stderr=subprocess.STDOUT)
        event.update(exit_code=result.returncode, finished_utc=now())
        persist()
        require(result.returncode == 0, label + " failed; inspect " + str(log))

    try:
        persist()
        validate_complete(run, primary, trajectory)
        for filename in ("audit_completed_study.py", "build_completed_report.py"):
            require((HERE / filename).is_file(), "Missing finalization helper: " + filename)
        input_roots = {"run": run, "primary_analysis": primary, "trajectory_analysis": trajectory,
                       "source": project_root / "src", "scripts": project_root / "scripts",
                       "prepared_design": project_root / "results/prepared_t4_recovery"}
        input_snapshots = {name: tree_digest(path) for name, path in input_roots.items()}
        atomic_json(out / "input_inventory_before.json", input_snapshots)
        receipt["status"] = "auditing"
        replay_dir = out / "replay"
        replay_dir.mkdir()
        for seed in SEEDS:
            target = replay_dir / f"seed_{seed}.json"
            invoke(f"replay_seed_{seed}", [str(project_root / "scripts/check_replay_equivalence.py"),
                                           "--run-dir", str(run), "--seed", str(seed), "--output", str(target)])
            replay = read(target)
            require(replay.get("status") == "pass" and replay.get("core_state_equal") is True
                    and replay.get("seed") == seed and replay.get("run_id") == run.name,
                    "Replay did not establish exact saved-state equality")
        supplement = out / "supplement"
        invoke("supplement", [str(HERE / "audit_completed_study.py"), "--run", str(run),
                              "--primary-analysis", str(primary / "primary_analysis.json"),
                              "--out", str(supplement), "--checkpoint-states"])
        require(read(supplement / "finalization_summary.json").get("status") == "passed", "Supplement did not pass")
        report = out / "report"
        invoke("report", [str(HERE / "build_completed_report.py"), "--run", str(run),
                          "--primary-analysis", str(primary / "primary_analysis.json"),
                          "--trajectory-analysis", str(trajectory),
                          "--supplement", str(supplement / "finalization_summary.json"), "--out", str(report)])
        require(any(p.is_file() for p in report.rglob("*")), "Report builder produced no artifacts")
        receipt["status"] = "checking_unchanged_inputs"
        after = {name: tree_digest(path) for name, path in input_roots.items()}
        atomic_json(out / "input_inventory_after.json", after)
        require(after == input_snapshots, "An immutable input changed during finalization")
        receipt["immutable_inputs_unchanged"] = True
        evidence = out / "frozen_analyses"
        evidence.mkdir()
        for name, src in (("primary", primary), ("trajectory", trajectory)):
            dst = evidence / name
            shutil.copytree(src, dst)
            require(tree_digest(dst) == tree_digest(src), "Copied analysis differs: " + name)
        helpers = out / "finalization_source"
        helpers.mkdir()
        for name in ("run_completion_pipeline.py", "audit_completed_study.py", "build_completed_report.py"):
            shutil.copy2(HERE / name, helpers / name)
        # Link the large raw archive through the monitor's existing receipt.
        monitor_path = drive_project / "research_completion.json"
        monitor = read(monitor_path)
        require(monitor.get("status") == "completed_and_audited" and monitor.get("run_id") == run.name,
                "The original monitor has not confirmed complete raw-evidence export")
        raw_name = Path(monitor["archive"])
        require(raw_name.name == str(raw_name), "Unexpected raw-evidence archive path")
        raw_archive = drive_project / raw_name
        require(raw_archive.is_file() and raw_archive.stat().st_size == monitor["archive_bytes"]
                and sha(raw_archive) == monitor["archive_sha256"], "Raw-evidence archive readback failed")
        raw_record = {"file": raw_name.name, "bytes": monitor["archive_bytes"], "sha256": monitor["archive_sha256"],
                      "included_in_this_zip": False, "reason": "Separate full raw-evidence archive retained by the original monitor"}
        atomic_json(out / "RAW_EVIDENCE_REFERENCE.json", raw_record)
        receipt["raw_evidence"] = raw_record
        receipt["status"] = "packaging"
        persist()
        # Completion receipts are external to this content-addressed package to
        # avoid a circular ZIP hash. All experimental inputs remain untouched.
        members = {str(p.relative_to(out)): {"bytes": p.stat().st_size, "sha256": sha(p)}
                   for p in sorted(out.rglob("*")) if p.is_file() and p.name != "finalization_completion.json"}
        atomic_json(out / "MANIFEST.json", {"run_id": run.name, "created_utc": now(), "files": members,
                    "scope": "Final report, audit outputs, frozen primary and trajectory analyses, input fingerprints, and finalization source. Raw run is referenced separately."})
        archive = out.parent / f"{run.name}_final_analysis_{stamp}.zip"
        require(not archive.exists(), "Final analysis archive already exists")
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as package:
            for relative in [*members, "MANIFEST.json"]:
                package.write(out / relative, relative)
        with zipfile.ZipFile(archive) as package:
            require(package.testzip() is None, "Final analysis ZIP CRC verification failed")
            require(set(package.namelist()) == set(members) | {"MANIFEST.json"}, "ZIP inventory differs")
            for name, expected in members.items():
                content = package.read(name)
                require(len(content) == expected["bytes"] and hashlib.sha256(content).hexdigest() == expected["sha256"], "ZIP member checksum failed: " + name)
        delivery = copy_verified(archive, drive_project / archive.name)
        receipt.update(status="completed", finished_utc=now(), archive=delivery,
                       local_archive=str(archive), package_members=len(members) + 1,
                       primary_mean_difference_pp=read(primary / "primary_analysis.json")["primary"]["mean_difference_pp"])
        persist()
        latest = drive_project / "finalization_completion.json"
        if latest.exists():
            previous = drive_project / f"finalization_completion_previous_{stamp}.json"
            shutil.copy2(latest, previous)
            require(sha(previous) == sha(latest), "Previous finalization receipt preservation failed")
        atomic_json(latest, receipt)
        require(read(latest) == receipt and read(dated_receipt) == receipt, "Final completion receipt readback failed")
        return receipt
    except BaseException as error:
        receipt.update(status="failed", finished_utc=now(), error=type(error).__name__ + ": " + str(error),
                       traceback=traceback.format_exc())
        if input_snapshots:
            try:
                receipt["immutable_inputs_unchanged"] = {name: tree_digest(path) for name, path in input_roots.items()} == input_snapshots
            except Exception as check_error:
                receipt["input_recheck_error"] = repr(check_error)
        try:
            persist()
            latest = drive_project / "finalization_completion.json"
            if latest.exists():
                previous = drive_project / f"finalization_completion_previous_{stamp}.json"
                if not previous.exists():
                    shutil.copy2(latest, previous)
            atomic_json(latest, receipt)
        except Exception as save_error:
            receipt["receipt_write_error"] = repr(save_error)
            atomic_json(out / "finalization_completion.json", receipt)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project-root", "run", "drive-project", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    receipt = pipeline(args.project_root, args.run, args.drive_project, args.out)
    print(json.dumps({k: receipt.get(k) for k in ("status", "run_id", "archive", "error", "immutable_inputs_unchanged")}, indent=2))
    return 0 if receipt["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
