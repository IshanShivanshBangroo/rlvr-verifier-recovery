import json
import hashlib

import pytest

from rlvr_recovery.experiment import branch_schedule, validate_config, scientific_config_hash


def base_config():
    return dict(model_id="fixture", revision="a" * 40, seeds=[13], stage="integration",
                clean_steps=2, fault_steps=3, recovery_steps=4)


def test_rollback_never_reenters_fault_window():
    assert branch_schedule("rollback", 2, 3, 4) == [
        (6, "post_discovery", "clean"), (7, "post_discovery", "clean"),
        (8, "post_discovery", "clean"), (9, "post_discovery", "clean")]


def test_continuation_and_rollback_have_same_external_budget():
    assert branch_schedule("continue", 2, 3, 4) == branch_schedule("rollback", 2, 3, 4)


def test_random_is_only_random_during_fault_window():
    assert [row[2] for row in branch_schedule("random", 2, 3, 4)] == ["random"] * 3 + ["clean"] * 4
    assert [row[2] for row in branch_schedule("never_fixed", 2, 3, 4)] == ["systematic"] * 4


def test_research_cannot_run_without_frozen_protocol():
    config = {**base_config(), "stage": "research"}
    with pytest.raises(ValueError, match="confirmatory"):
        validate_config(config)
    with pytest.raises(ValueError, match="protocol"):
        validate_config(config, confirmatory=True)


def test_benchmark_cannot_be_five_rounds():
    with pytest.raises(ValueError, match="50 rounds"):
        validate_config({**base_config(), "stage": "benchmark"})


def test_duplicate_seeds_and_unknown_branches_rejected():
    with pytest.raises(ValueError, match="unique training seed"):
        validate_config({**base_config(), "seeds": [1, 1]})
    with pytest.raises(ValueError, match="branches"):
        validate_config({**base_config(), "branches": ["invented"]})


def test_confirmatory_gate_binds_revision_and_protocol(tmp_path):
    protocol = tmp_path / "protocol.md"
    protocol.write_text("Frozen before data collection\n")
    digest = hashlib.sha256(protocol.read_bytes()).hexdigest()
    gate = tmp_path / "gate.json"
    config = {**base_config(), "stage": "research", "seeds": [1, 2],
              "protocol_path": str(protocol), "protocol_sha256": digest,
              "development_gate_path": str(gate), "data": {"test_n": 256}}
    fields = dict(passed=True, model_id="fixture", revision="a" * 40,
        protocol_sha256=digest, scientific_config_sha256=scientific_config_hash(config),
        source_hashes={"fixture": "test"}, split_sha256="fixture",
        baseline_manifest={"path": "fixture", "sha256": "fixture"},
        deficit_manifests=[{"path": "fixture", "sha256": "fixture"}])
    gate.write_text(json.dumps(fields))
    validate_config(config, confirmatory=True)
    gate.write_text(json.dumps(dict(passed=True, model_id="fixture",
        revision="b" * 40, protocol_sha256=digest)))
    with pytest.raises(ValueError, match="revision"):
        validate_config(config, confirmatory=True)


def test_scientific_hash_changes_with_settings_but_not_output_path():
    config = base_config()
    assert scientific_config_hash(config) == scientific_config_hash({**config, "output": "elsewhere"})
    for changes in ({"learning_rate": 0.001}, {"prompt_style": "fewshot"}, {"seeds": [14]},
                    {"fault_steps": 4}, {"revision": "b" * 40}):
        assert scientific_config_hash(config) != scientific_config_hash({**config, **changes})


def test_development_stage_is_explicitly_allowed():
    validate_config({**base_config(), "stage": "development"})


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_evaluation_batch_size_must_be_a_positive_integer(value):
    with pytest.raises(ValueError, match="eval_generation_batch_size"):
        validate_config({**base_config(), "eval_generation_batch_size": value})


@pytest.fixture
def orchestration_fixture(monkeypatch):
    """Synthetic engine exercises control flow only, never research evidence."""
    import random
    import numpy as np
    import torch
    from rlvr_recovery import data, model, training

    def build_splits(**kwargs):
        return {name: [dict(task_id=f"{name}-{i}", task="decimal_subtraction" if name == "neighbor"
                           else "decimal_addition", prompt=f"{name} prompt {i}", gold="10", split=name)
                       for i in range(3)] for name in ("train", "dev", "screen", "test", "neighbor")}

    def load_model(model_id, revision, **kwargs):
        return torch.nn.Linear(1, 1), None, {"revision": revision, "device": "cpu"}

    def generate(model, tokenizer, prompts, *, group_size=8, do_sample=True, **kwargs):
        rows = []
        for p, prompt in enumerate(prompts):
            for i in range(group_size):
                draw = random.random() + np.random.random() + torch.rand(()).item() if do_sample else 0
                code = int(draw * 100 + model.weight.item() * 10 + sum(map(ord, prompt))) % 3
                answer = ["9", "10", "20"][code]
                rows.append(dict(prompt_index=p, sample_index=i, text=f"#### {answer}",
                                 input_ids=[p+1], response_ids=[code+1, 0], response_mask=[1, 1],
                                 truncated=False, generated_tokens=2, finish_reason="eos"))
        return rows

    def update(model, rows, rewards, optimizer, *, scheduler=None, **kwargs):
        optimizer.zero_grad(set_to_none=True)
        # Real optimizer/RNG state with a small synthetic loss makes a replay
        # error observable without loading or claiming results from an LM.
        target = sum(r * row["response_ids"][0] for r, row in zip(rewards, rows)) / len(rows)
        target += random.random() + np.random.random() + torch.rand(()).item()
        loss = (model(torch.ones(1, 1)).sum() - target).square()
        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        return dict(optimizer_updated=True, loss=loss.item(), grad_norm=0.0,
                    mean_reward=sum(rewards)/len(rewards), mean_advantage=0.0,
                    nonzero_advantages=len(rows), groups=2, rollouts=len(rows))

    monkeypatch.setattr(data, "build_splits", build_splits)
    monkeypatch.setattr(model, "load_model", load_model)
    monkeypatch.setattr(model, "format_prompt", lambda tokenizer, prompt, **kwargs: prompt)
    monkeypatch.setattr(training, "generate_rollouts", generate)
    monkeypatch.setattr(training, "update_from_rollouts", update)
    return {**base_config(), "clean_steps": 2, "fault_steps": 3, "recovery_steps": 3,
            "branches": ["clean", "continue", "rollback", "never_fixed", "random"],
            "lora_rank": 0, "compact_checkpoints": False, "group_size": 4,
            "eval_every": 2, "resume_every": 2, "checkpoint_every": 2,
            "screen_samples": 2, "screen_threshold": 1, "learning_rate": .01}


def _scientific_rows(path):
    ignored = {"generation_seconds", "update_seconds", "elapsed_seconds", "evaluation_seconds",
               "peak_process_rss_bytes", "peak_allocated_bytes", "peak_reserved_bytes"}
    return [{key: value for key, value in json.loads(line).items() if key not in ignored}
            for line in path.read_text().splitlines()]


def _assert_state_equal(a, b):
    import numpy as np
    import torch
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            _assert_state_equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _assert_state_equal(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("branch, step, filename", [
    ("shared_fault", 5, "training_metrics.jsonl"),
    ("continue", 8, "training_metrics.jsonl"),
    ("continue", 7, "evaluations.jsonl"),
])
@pytest.mark.parametrize("eval_batch_size", [1, 4])
def test_interrupted_run_resume_matches_uninterrupted(tmp_path, monkeypatch, orchestration_fixture,
                                                     branch, step, filename, eval_batch_size):
    import torch
    from rlvr_recovery import experiment
    config = {**orchestration_fixture, "eval_generation_batch_size": eval_batch_size}
    uninterrupted = experiment.run_experiment(config, tmp_path / "complete")
    original_append = experiment._append
    interruption = {"enabled": True}

    def interrupt(path, row):
        original_append(path, row)
        if (interruption["enabled"] and path.name == filename and row.get("branch") == branch
                and row.get("external_step") == step):
            interruption["enabled"] = False
            raise RuntimeError("Test interruption after a partial append")

    monkeypatch.setattr(experiment, "_append", interrupt)
    with pytest.raises(RuntimeError, match="Test interruption"):
        experiment.run_experiment(config, tmp_path / "interrupted")
    interrupted = next((tmp_path / "interrupted").iterdir())
    before = json.loads((interrupted / "manifest.json").read_text())
    assert before["status"] == "failed"
    completed = experiment.run_experiment(config, resume_dir=interrupted)
    manifest = json.loads((completed / "manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert len(manifest["completed_branches"]) == len(config["branches"])
    assert manifest["resume_history"][0]["discarded_uncommitted_log_rows"]
    for original in uninterrupted.glob("seed_*/*.jsonl"):
        assert _scientific_rows(original) == _scientific_rows(completed / original.relative_to(uninterrupted))
    for original in uninterrupted.glob("seed_*/checkpoints/*/final.pt"):
        actual = completed / original.relative_to(uninterrupted)
        _assert_state_equal(torch.load(original, weights_only=False), torch.load(actual, weights_only=False))
    rows = _scientific_rows(completed / "seed_13/evaluation_summary.jsonl")
    identities = [(r["branch"], r["external_step"], r["evaluation_set"], r["task"]) for r in rows]
    assert len(identities) == len(set(identities))
    for name in ("clean", "continue", "rollback", "never_fixed", "random"):
        post_discovery = {r["external_step"] for r in rows if r["branch"] == name and r["external_step"] > 5}
        assert post_discovery == {7, 8}


def test_resume_rejects_config_and_source_changes(tmp_path, monkeypatch, orchestration_fixture):
    from rlvr_recovery import experiment
    original_append = experiment._append

    def interrupt(path, row):
        original_append(path, row)
        if path.name == "training_metrics.jsonl":
            raise RuntimeError("Interrupted fixture")

    monkeypatch.setattr(experiment, "_append", interrupt)
    with pytest.raises(RuntimeError):
        experiment.run_experiment(orchestration_fixture, tmp_path)
    run = next(tmp_path.iterdir())
    with pytest.raises(ValueError, match="config differs"):
        experiment.run_experiment({**orchestration_fixture, "learning_rate": .2}, resume_dir=run)
    manifest = json.loads((run / "manifest.json").read_text())
    manifest["source_hashes"]["experiment.py"] = "changed"
    (run / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="original source"):
        experiment.run_experiment(orchestration_fixture, resume_dir=run)


def test_resume_refuses_live_writer(tmp_path):
    from rlvr_recovery.experiment import _run_directory_lock
    with _run_directory_lock(tmp_path):
        with pytest.raises(ValueError, match="Another process"):
            with _run_directory_lock(tmp_path):
                pass


def test_resume_at_seed_boundary_and_completed_run_is_unchanged(tmp_path, monkeypatch, orchestration_fixture):
    import torch
    from rlvr_recovery import experiment, model
    config = {**orchestration_fixture, "seeds": [13, 17]}
    uninterrupted = experiment.run_experiment(config, tmp_path / "complete")
    original_load = model.load_model
    calls = []

    def interrupt_second_seed(*args, **kwargs):
        calls.append(True)
        if len(calls) == 2:
            raise RuntimeError("Interrupted before second seed load")
        return original_load(*args, **kwargs)

    monkeypatch.setattr(model, "load_model", interrupt_second_seed)
    with pytest.raises(RuntimeError, match="second seed"):
        experiment.run_experiment(config, tmp_path / "interrupted")
    run = next((tmp_path / "interrupted").iterdir())
    assert json.loads((run / "manifest.json").read_text())["completed_seeds"] == [13]
    experiment.run_experiment(config, resume_dir=run)
    for original in uninterrupted.glob("seed_*/*.jsonl"):
        assert _scientific_rows(original) == _scientific_rows(run / original.relative_to(uninterrupted))
    for original in uninterrupted.glob("seed_*/checkpoints/*/final.pt"):
        actual = run / original.relative_to(uninterrupted)
        _assert_state_equal(torch.load(original, weights_only=False), torch.load(actual, weights_only=False))
    before = (run / "checksums.json").read_bytes()
    experiment.run_experiment(config, resume_dir=run)
    assert (run / "checksums.json").read_bytes() == before


@pytest.mark.parametrize("legacy_absolute_index", [False, True])
def test_move_interrupted_run_then_resume_matches_original(tmp_path, monkeypatch, orchestration_fixture,
                                                          legacy_absolute_index):
    import shutil
    import torch
    from rlvr_recovery import experiment
    config = orchestration_fixture
    uninterrupted = experiment.run_experiment(config, tmp_path / "complete")
    original_append = experiment._append
    interrupted_once = []

    def interrupt(path, row):
        original_append(path, row)
        if (not interrupted_once and path.name == "training_metrics.jsonl"
                and row.get("branch") == "continue" and row.get("external_step") == 8):
            interrupted_once.append(True)
            raise RuntimeError("Interruption before relocation")

    monkeypatch.setattr(experiment, "_append", interrupt)
    with pytest.raises(RuntimeError, match="relocation"):
        experiment.run_experiment(config, tmp_path / "interrupted")
    original_run = next((tmp_path / "interrupted").iterdir())
    if legacy_absolute_index:
        payload_path = original_run / "resume.json"
        payload = json.loads(payload_path.read_text())
        for item in payload["checkpoint_index"]:
            item["path"] = str(original_run / item["path"])
        for relative, artifact in payload["json_artifacts"].items():
            if relative.endswith("/checkpoints/index.json"):
                for item in artifact:
                    item["path"] = str(original_run / item["path"])
        payload_path.write_text(json.dumps(payload))
    moved = tmp_path / "another_mount" / "moved_run"
    moved.parent.mkdir()
    shutil.move(original_run, moved)
    assert not original_run.exists()
    experiment.run_experiment(config, resume_dir=moved)
    for original in uninterrupted.glob("seed_*/*.jsonl"):
        assert _scientific_rows(original) == _scientific_rows(moved / original.relative_to(uninterrupted))
    for original in uninterrupted.glob("seed_*/checkpoints/*/final.pt"):
        actual = moved / original.relative_to(uninterrupted)
        _assert_state_equal(torch.load(original, weights_only=False), torch.load(actual, weights_only=False))
    for index in moved.glob("seed_*/checkpoints/index.json"):
        for item in json.loads(index.read_text()):
            from pathlib import Path
            assert not Path(item["path"]).is_absolute()
            assert (moved / item["path"]).is_file()


def test_checkpoint_index_rejects_escape_mismatch_and_corruption(tmp_path):
    from rlvr_recovery.experiment import _portable_checkpoint_index
    checkpoint_dir = tmp_path / "seed_13" / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    checkpoint = checkpoint_dir / "pre_fault.pt"
    checkpoint.write_bytes(b"fixture")
    relative = "seed_13/checkpoints/pre_fault.pt"
    item = {"branch": "shared_clean", "path": relative,
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    index = checkpoint_dir / "index.json"
    assert _portable_checkpoint_index([item], index, tmp_path) == [item]
    for path in ("seed_13/checkpoints/../checkpoints/pre_fault.pt", "/old/seed_17/checkpoints/pre_fault.pt",
                 "seed_13/checkpoints/faulty.pt"):
        with pytest.raises(ValueError, match="traversal|expected seed"):
            _portable_checkpoint_index([{**item, "path": path}], index, tmp_path)
    checkpoint.write_bytes(b"altered")
    with pytest.raises(ValueError, match="altered"):
        _portable_checkpoint_index([item], index, tmp_path)


def test_batched_evaluation_maps_shuffled_outputs_to_their_tasks(tmp_path, monkeypatch, orchestration_fixture):
    from rlvr_recovery import experiment, training
    original_generate = training.generate_rollouts
    batch_calls = []

    def generate(model, tokenizer, prompts, **kwargs):
        rows = original_generate(model, tokenizer, prompts, **kwargs)
        if not kwargs.get("do_sample", True):
            batch_calls.append((list(prompts), kwargs["group_size"], kwargs["generation_batch_size"]))
            for row in rows:
                prompt = prompts[row["prompt_index"]]
                row["text"] = "#### 10" if prompt.endswith("1") else "#### 9"
            return list(reversed(rows))
        return rows

    monkeypatch.setattr(training, "generate_rollouts", generate)
    config = {**orchestration_fixture, "eval_generation_batch_size": 4, "clean_steps": 0,
              "fault_steps": 0, "recovery_steps": 0, "branches": ["clean"], "screen_samples": 0}
    root = experiment.run_experiment(config, tmp_path)
    assert {len(prompts) for prompts, _, _ in batch_calls} == {2, 4}
    assert all(group == 1 and batch == 4 for _, group, batch in batch_calls)
    rows = _scientific_rows(root / "seed_13/evaluations.jsonl")
    for row in rows:
        assert row["strict_correct"] == row["prompt"].endswith("1")
        expected_index = int(row["task_id"].rsplit("-", 1)[1]) + (3 if row["split"] == "neighbor" else 0)
        assert row["prompt_index"] == expected_index
    identities = [(r["branch"], r["external_step"], r["task_id"]) for r in rows]
    assert len(identities) == len(set(identities))


@pytest.mark.parametrize("failure", ["duplicate", "missing", "out_of_range"])
def test_batched_evaluation_rejects_broken_prompt_mapping(tmp_path, monkeypatch, orchestration_fixture, failure):
    from rlvr_recovery import experiment, training
    original_generate = training.generate_rollouts

    def generate(model, tokenizer, prompts, **kwargs):
        rows = original_generate(model, tokenizer, prompts, **kwargs)
        if not kwargs.get("do_sample", True):
            if failure == "duplicate":
                rows[1]["prompt_index"] = rows[0]["prompt_index"]
            elif failure == "missing":
                rows.pop()
            else:
                rows[0]["prompt_index"] = len(prompts)
        return rows

    monkeypatch.setattr(training, "generate_rollouts", generate)
    with pytest.raises(RuntimeError, match="one indexed response"):
        experiment.run_experiment({**orchestration_fixture, "eval_generation_batch_size": 4,
                                   "screen_samples": 0}, tmp_path)
