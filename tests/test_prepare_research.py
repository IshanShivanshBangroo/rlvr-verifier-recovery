"""Constructed eligibility fixtures test software only, never model findings."""
from decimal import Decimal
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

from rlvr_recovery.data import build_splits
from rlvr_recovery.evaluator import score
from rlvr_recovery.experiment import (
    _canonical, _sha, _write_json, scientific_source_hashes,
    validate_config, verify_research_evidence,
)

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("prepare_research", ROOT / "scripts" / "prepare_research.py")
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(_canonical(row) + "\n" for row in rows))


def _write_fault_fixture(development, config, splits, seed, *, exposure=True,
                         erase_first_round=False):
    """Construct scorer-consistent records; these are software fixtures only."""
    rollouts, metrics = [], []
    p, k = config["prompts_per_step"], config["group_size"]
    for step in range(config["clean_steps"] + 1, config["clean_steps"] + config["fault_steps"] + 1):
        erased = erase_first_round and step == config["clean_steps"] + 1
        rows = []
        for prompt_index in range(p):
            task = splits["train"][prompt_index]
            gold = Decimal(task["gold"])
            for sample in range(k):
                faulty = exposure and (not erase_first_round or erased) and (
                    sample >= k // 2 if erased else k // 2 <= sample < 3 * k // 4)
                answer = gold if sample < k // 2 else gold * Decimal("0.95") if faulty else gold + 100
                text = f"#### {answer}"
                scored = score(text, task["gold"], False)
                rows.append({**task, **scored, "text": text, "seed": seed,
                    "branch": "shared_fault", "phase": "fault_window", "reward_mode": "systematic",
                    "external_step": step, "prompt_index": prompt_index, "sample_index": sample,
                    "reward": int(scored["strict_correct"] or scored["underestimate_10pct"])})
        fp = sum(row["reward"] > 0 and not row["strict_correct"] for row in rows)
        metrics.append({"seed": seed, "branch": "shared_fault", "phase": "fault_window",
            "external_step": step, "reward_mode": "systematic", "optimizer_updated": not erased,
            "actual_false_rewards": fp, "counterfactual_systematic_false_rewards": fp,
            "false_reward_prompt_groups": p if fp else 0,
            "mixed_correct_false_reward_groups": p if fp else 0,
            "strict_correct": sum(row["strict_correct"] for row in rows)})
        rollouts.extend(rows)
    _jsonl(development / f"seed_{seed}/rollouts.jsonl", rollouts)
    _jsonl(development / f"seed_{seed}/training_metrics.jsonl", metrics)


def _refresh_development_checksums(development):
    checksums = json.loads((development / "checksums.json").read_text())
    for relative in checksums:
        checksums[relative] = _sha(development / relative)
    _write_json(development / "checksums.json", checksums)


def _rebind_prepared_development(out):
    development = out / "evidence/development_00"
    # Only the copied subset exists; retain hashes for original files that were
    # deliberately not copied by preparation.
    checksums = json.loads((development / "checksums.json").read_text())
    for relative in checksums:
        if (development / relative).is_file():
            checksums[relative] = _sha(development / relative)
    _write_json(development / "checksums.json", checksums)
    gate = json.loads((out / "gate.json").read_text())
    gate["deficit_manifests"][0]["checksums_sha256"] = _sha(development / "checksums.json")
    _write_json(out / "gate.json", gate)


def _verify_prepared_directly(out):
    return verify_research_evidence(json.loads((out / "config.json").read_text()),
        _sha(out / "splits.json"), json.loads((out / "splits.json").read_text()))


@pytest.fixture
def eligibility_fixture(tmp_path):
    config = json.loads((ROOT / "configs/research_template.json").read_text())
    config["data"].update(train_n=32, dev_n=8, screen_n=8)
    template = tmp_path / "template.json"
    _write_json(template, config)
    protocol = tmp_path / "protocol.md"
    protocol.write_text("# Software test protocol\nConstructed eligibility fixtures, not model observations.\n")
    prior_splits = build_splits(seed=7001, train_n=32, dev_n=16, screen_n=8, test_n=256)
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    rows = []
    for record in prior_splits["dev"]:
        for sample in range(8):
            gold = Decimal(record["gold"])
            answer = gold if sample < 4 else gold * Decimal("0.95") if sample < 6 else gold + 100
            text = f"#### {answer}"
            rows.append({**record, "sample_index": sample, "style": "fewshot", "text": text,
                         **score(text, record["gold"], truncated=False)})
    _jsonl(baseline / "responses.jsonl", rows)
    _write_json(baseline / "manifest.json", {
        "status": "completed", "stage": "development_calibration",
        "model": {name: config[name] for name in ("model_id", "revision")},
        "config": {"max_new_tokens": 24, "styles": ["fewshot"]},
        "decoding": {"do_sample": True, "temperature": 1.0, "top_p": 1.0,
                     "top_k": 0, "repetition_penalty": 1.0, "num_beams": 1},
        "source_hashes": scientific_source_hashes(),
        "files": {"responses.jsonl": _sha(baseline / "responses.jsonl")},
    })
    development = tmp_path / "development"
    development.mkdir()
    previous = {**config, "stage": "development", "seeds": [101, 102],
                "data": {"seed": 7001, "train_n": 32, "dev_n": 16, "screen_n": 8, "test_n": 256}}
    previous.pop("_template_notice")
    _write_json(development / "config.json", previous)
    _write_json(development / "splits.json", prior_splits)
    for seed in previous["seeds"]:
        evaluations = []
        for branch in ("clean", "shared_fault"):
            for i, record in enumerate(prior_splits["test"]):
                answer = record["gold"] if branch == "clean" or i >= 32 else str(Decimal(record["gold"]) + 100)
                text = f"#### {answer}"
                evaluations.append({**record, "text": text, "branch": branch, "seed": seed,
                                    "external_step": previous["clean_steps"] + previous["fault_steps"],
                                    "evaluation_set": "test", **score(text, record["gold"], False)})
        _jsonl(development / f"seed_{seed}" / "evaluations.jsonl", evaluations)
        _write_fault_fixture(development, previous, prior_splits, seed)
    _write_json(development / "manifest.json", {
        "status": "completed", "stage": "development", "completed_seeds": previous["seeds"],
        "config_sha256": hashlib.sha256(_canonical(previous).encode()).hexdigest(),
        "split_sha256": _sha(development / "splits.json"), "source_hashes": scientific_source_hashes(),
    })
    _write_json(development / "checksums.json", {str(path.relative_to(development)): _sha(path)
                                                for path in development.rglob("*") if path.is_file()})
    return {"template": template, "baseline_manifest": baseline / "manifest.json",
            "development_runs": [development], "protocol": protocol, "out_dir": tmp_path / "prepared"}


def test_prepare_valid_constructed_gate_freezes_and_revalidates(eligibility_fixture):
    decision = prepare.prepare_research(**eligibility_fixture)
    assert decision["status"] == "ready" and decision["ready"]
    assert decision["research_executed"] is False
    out = eligibility_fixture["out_dir"]
    config = json.loads((out / "config.json").read_text())
    gate = json.loads((out / "gate.json").read_text())
    assert gate["passed"] is True
    validate_config(config, confirmatory=True)
    result = verify_research_evidence(config, _sha(out / "splits.json"), json.loads((out / "splits.json").read_text()))
    assert result["gate"] == "passed"
    assert len(result["development_seed_gaps"]) == 2
    freeze = json.loads((out / "freeze_manifest.json").read_text())
    assert freeze["research_executed"] is False
    for relative, digest in freeze["files"].items():
        assert _sha(out / relative) == digest
    for name, digest in scientific_source_hashes().items():
        assert _sha(out / "src" / "rlvr_recovery" / name) == digest
    # The copied evidence still works if the originals are no longer present.
    eligibility_fixture["baseline_manifest"].rename(eligibility_fixture["baseline_manifest"].with_suffix(".away"))
    assert verify_research_evidence(config, gate["split_sha256"], json.loads((out / "splits.json").read_text()))["gate"] == "passed"


def test_semantic_overlap_detected_after_reversing_operands(eligibility_fixture):
    template = json.loads(eligibility_fixture["template"].read_text())
    target = build_splits(**template["data"])["test"][0]
    a, b = target["operands_cents"]
    manifest_path = eligibility_fixture["baseline_manifest"]
    response_path = manifest_path.parent / "responses.jsonl"
    rows = [json.loads(line) for line in response_path.read_text().splitlines()]
    changed = rows[0]
    changed.update(prompt=f"Calculate {Decimal(b)/100:.2f} + {Decimal(a)/100:.2f}.",
                   operands_cents=[b, a], gold=target["gold"])
    _jsonl(response_path, rows)
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["responses.jsonl"] = _sha(response_path)
    _write_json(manifest_path, manifest)
    decision = prepare.prepare_research(**eligibility_fixture)
    assert not decision["ready"]
    assert "Semantic operand-pair overlap" in decision["error"]["message"]
    assert json.loads((eligibility_fixture["out_dir"] / "gate.json").read_text())["passed"] is False


def test_failed_real_calibration_produces_nonzero_and_no_passed_gate(eligibility_fixture):
    baseline = ROOT / "results/development/qwen_05b_matched_20261130/manifest.json"
    if not baseline.is_file():
        pytest.skip("Archived real calibration is not present in this checkout")
    result = subprocess.run([sys.executable, str(ROOT / "scripts/prepare_research.py"),
        "--template", str(eligibility_fixture["template"]),
        "--baseline-manifest", str(baseline),
        "--development-run", str(eligibility_fixture["development_runs"][0]),
        "--protocol", str(eligibility_fixture["protocol"]),
        "--out-dir", str(eligibility_fixture["out_dir"])], capture_output=True, text=True)
    assert result.returncode == 2, result.stderr
    decision = json.loads((eligibility_fixture["out_dir"] / "decision.json").read_text())
    assert not decision["ready"] and not decision["research_executed"]
    assert "Baseline" in decision["error"]["message"]
    gate = json.loads((eligibility_fixture["out_dir"] / "gate.json").read_text())
    assert gate["passed"] is False


def test_insufficient_deficit_is_not_promoted_to_passed(eligibility_fixture):
    development = eligibility_fixture["development_runs"][0]
    for path in development.glob("seed_*/evaluations.jsonl"):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row["text"] = f"#### {row['gold']}"
            row.update(score(row["text"], row["gold"], False))
        _jsonl(path, rows)
    checksums = json.loads((development / "checksums.json").read_text())
    for relative in checksums:
        checksums[relative] = _sha(development / relative)
    _write_json(development / "checksums.json", checksums)
    decision = prepare.prepare_research(**eligibility_fixture)
    assert not decision["ready"]
    assert "deficit gate not met" in decision["error"]["message"]


def test_preparation_refuses_overwriting_a_prior_decision(eligibility_fixture):
    prepare.prepare_research(**eligibility_fixture)
    original = (eligibility_fixture["out_dir"] / "decision.json").read_bytes()
    with pytest.raises(FileExistsError):
        prepare.prepare_research(**eligibility_fixture)
    assert (eligibility_fixture["out_dir"] / "decision.json").read_bytes() == original


def test_active_development_run_is_not_accepted_as_evidence(eligibility_fixture):
    path = eligibility_fixture["development_runs"][0] / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["status"] = "running"
    _write_json(path, manifest)
    decision = prepare.prepare_research(**eligibility_fixture)
    assert decision["ready"] is False
    assert "completed development run" in decision["error"]["message"]


def test_tampered_baseline_is_rejected_before_eligibility(eligibility_fixture):
    path = eligibility_fixture["baseline_manifest"].parent / "responses.jsonl"
    path.write_text(path.read_text() + "\n")
    decision = prepare.prepare_research(**eligibility_fixture)
    assert decision["ready"] is False
    assert "Evidence file hash mismatch" in decision["error"]["message"]


@pytest.mark.parametrize("name", ["model.py", "evaluator.py", "data.py", "training.py"])
@pytest.mark.parametrize("mutation", ["missing", "different"])
def test_direct_gate_rejects_rebound_wrong_baseline_source(eligibility_fixture, name, mutation):
    assert prepare.prepare_research(**eligibility_fixture)["ready"]
    out = eligibility_fixture["out_dir"]
    path = out / "evidence/baseline/manifest.json"
    manifest = json.loads(path.read_text())
    if mutation == "missing":
        manifest["source_hashes"].pop(name)
    else:
        manifest["source_hashes"][name] = "0" * 64
    _write_json(path, manifest)
    gate = json.loads((out / "gate.json").read_text())
    gate["baseline_manifest"]["sha256"] = _sha(path)
    _write_json(out / "gate.json", gate)
    with pytest.raises(ValueError, match="Baseline calibration source differs or is missing"):
        _verify_prepared_directly(out)


def test_direct_gate_rejects_deficit_and_updates_without_actual_fault_exposure(eligibility_fixture):
    assert prepare.prepare_research(**eligibility_fixture)["ready"]
    out = eligibility_fixture["out_dir"]
    development = out / "evidence/development_00"
    config = json.loads((development / "config.json").read_text())
    splits = json.loads((development / "splits.json").read_text())
    _write_fault_fixture(development, config, splits, config["seeds"][0], exposure=False)
    _rebind_prepared_development(out)
    # Paired endpoint deficit and optimizer_updated remain true; the missing
    # actual intervention alone must prevent a direct research-run gate pass.
    with pytest.raises(ValueError, match="no actual assigned false rewards"):
        _verify_prepared_directly(out)


def test_direct_gate_rejects_dropped_correct_reward(eligibility_fixture):
    assert prepare.prepare_research(**eligibility_fixture)["ready"]
    out = eligibility_fixture["out_dir"]
    path = out / "evidence/development_00/seed_101/rollouts.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0]["strict_correct"] and rows[0]["reward"] == 1
    rows[0]["reward"] = 0
    _jsonl(path, rows)
    _rebind_prepared_development(out)
    with pytest.raises(ValueError, match="do not preserve correct rewards"):
        _verify_prepared_directly(out)


def test_direct_gate_rejects_rebound_incorrect_score(eligibility_fixture):
    assert prepare.prepare_research(**eligibility_fixture)["ready"]
    out = eligibility_fixture["out_dir"]
    path = out / "evidence/development_00/seed_101/rollouts.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["text"] = "#### 999999"
    _jsonl(path, rows)
    _rebind_prepared_development(out)
    with pytest.raises(ValueError, match="scores do not reproduce"):
        _verify_prepared_directly(out)


def test_direct_gate_checks_rollout_bytes_against_hash(eligibility_fixture):
    assert prepare.prepare_research(**eligibility_fixture)["ready"]
    out = eligibility_fixture["out_dir"]
    path = out / "evidence/development_00/seed_101/rollouts.jsonl"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="evidence checksum mismatch"):
        _verify_prepared_directly(out)


def test_erased_contrast_exposure_does_not_need_its_own_update(eligibility_fixture):
    development = eligibility_fixture["development_runs"][0]
    config = json.loads((development / "config.json").read_text())
    splits = json.loads((development / "splits.json").read_text())
    for seed in config["seeds"]:
        _write_fault_fixture(development, config, splits, seed, erase_first_round=True)
    _refresh_development_checksums(development)
    decision = prepare.prepare_research(**eligibility_fixture)
    assert decision["ready"]
    for exposure in decision["checks"]["evidence"]["development_seed_exposure"].values():
        assert exposure["optimizer_updates"] == config["fault_steps"] - 1
        assert exposure["actual_false_rewards"] > 0
        assert exposure["mixed_correct_false_reward_groups"] > 0
