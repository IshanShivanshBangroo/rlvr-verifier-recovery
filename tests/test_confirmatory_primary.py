"""Statistical and identity checks on invented fixtures, never model evidence."""
import copy
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/analyze_confirmatory_primary.py"
SPEC = importlib.util.spec_from_file_location("confirmatory_primary", PATH)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def test_written_protocol_binds_exact_analysis_and_audit_sources():
    protocol = (PATH.parents[1] / "docs/T4_RECOVERY_PROTOCOL.md").read_text()
    for key, path in (("primary_analysis_script_sha256", PATH),
                      ("independent_scorer_sha256", PATH.with_name("audit_scoring_independent.py")),
                      ("inventory_auditor_sha256", PATH.with_name("analyze_experiment.py"))):
        match = re.search(rf"^{key}: ([a-f0-9]{{64}})$", protocol, re.M)
        assert match and match[1] == analysis.sha(path)


def test_joint_resampling_preserves_questionwise_cross_seed_cancellation():
    differences = np.array([[1, -1, 0], [-1, 1, 0], [0, 1, -1], [1, 0, -1]])
    result = analysis.joint_question_bootstrap(differences, resamples=511)
    assert result["mean_difference"] == 0
    assert result["percentile_95ci"] == [0, 0]
    assert result["questions_with_exact_cross_seed_cancellation"] == 4
    assert result["questions_with_any_seed_discordance"] == 4
    assert result["zero_width_empirical_interval"]
    assert result["hoeffding_95_sensitivity_interval"][0] < 0 < result["hoeffding_95_sensitivity_interval"][1]


def test_shared_seed_effect_is_not_shrunk_by_pseudoreplication():
    # Every seed has the same outcomes: the uncertainty must be that of n
    # questions, not 3*n independently resampled seed/question records.
    d = np.tile(np.array([-1, 0, 1, 1, 0, -1, 0, 1])[:, None], (1, 3))
    actual = analysis.joint_question_bootstrap(d, resamples=511, random_seed=23)
    rng = np.random.Generator(np.random.PCG64(23))
    manual = d[:, 0][rng.integers(0, len(d), size=(511, len(d)))].mean(axis=1)
    assert actual["percentile_95ci"] == pytest.approx(np.quantile(manual, [.025, .975], method="linear"))
    assert actual["mean_difference"] == pytest.approx(1 / 8)


def test_paired_direction_exact_test_and_holm_family():
    result = analysis.paired_seed_summary(
        {"a": True, "b": True, "c": False, "d": False, "e": False},
        {"a": True, "b": False, "c": True, "d": True, "e": True})
    assert result["left_only_correct"] == 1 and result["right_only_correct"] == 3
    assert result["left_minus_right"] == -.4
    assert result["exact_two_sided_mcnemar_p"] == .625
    assert analysis.holm_adjust([.04, .01, .03]) == pytest.approx([.06, .03, .06])
    assert analysis.exact_mcnemar(0, 0) == 1


def test_zero_discordance_bound_is_not_used_for_seed_cancellation():
    a = {str(i): True for i in range(2048)}
    result = analysis.paired_seed_summary(a, a)
    assert result["zero_discordance_one_sided_95_upper"] == pytest.approx(1 - .05 ** (1 / 2048))
    assert analysis.paired_seed_summary({"x": True}, {"x": False})["zero_discordance_one_sided_95_upper"] is None


def test_pairing_rejects_missing_ids_and_nonboolean_scores():
    with pytest.raises(ValueError, match="identical"):
        analysis.paired_seed_summary({"a": True}, {"b": True})
    with pytest.raises(ValueError, match="Boolean"):
        analysis.paired_seed_summary({"a": 1}, {"a": True})


def endpoint_fixture():
    expected = {"question-a": {"task_id": "question-a", "task": "decimal_addition", "prompt": "Calculate 1.00 + 2.00.",
                               "gold": "3.00", "operands_cents": [100, 200]}}
    rows = []
    for branch in analysis.BRANCHES:
        row = {**expected["question-a"], "seed": 1173, "external_step": 65, "evaluation_set": "test",
               "branch": branch, "sample_index": 0, "text": "#### 3.00", "truncated": False}
        row.update({k: v for k, v in analysis.SCORER.independent_score(row["text"], row["gold"], False).items()
                    if k in analysis.SCORER.BOOLEAN_FIELDS})
        rows.append(row)
    return expected, rows


@pytest.mark.parametrize("damage,message", [("missing", "Missing"), ("duplicate", "Duplicate"),
                                            ("gold", "identity"), ("seed", "identity"),
                                            ("score", "rescoring"), ("late", "Missing")])
def test_endpoint_identity_or_score_corruption_is_rejected(damage, message):
    expected, rows = endpoint_fixture()
    if damage == "missing": rows.pop()
    elif damage == "duplicate": rows.append(copy.deepcopy(rows[0]))
    elif damage == "gold": rows[0]["gold"] = "9.00"
    elif damage == "seed": rows[0]["seed"] = 1271
    elif damage == "score": rows[0]["strict_correct"] = False
    else: rows[0]["external_step"] = 66
    with pytest.raises(ValueError, match=message):
        analysis.extract_endpoints(rows, expected, 1173)


def test_diagnostics_keep_numeric_marker_and_truncation_distinctions():
    expected, rows = endpoint_fixture()
    for row, text, truncated in zip(rows[:3], ["3.00", "#### 3.00", "#### 4.00"], [False, True, False]):
        row.update(text=text, truncated=truncated)
        row.update({k: v for k, v in analysis.SCORER.independent_score(text, row["gold"], truncated).items()
                    if k in analysis.SCORER.BOOLEAN_FIELDS})
    endpoints = analysis.extract_endpoints(rows, expected, 1173)
    assert endpoints["clean"]["question-a"] == {"strict_correct": False, "numeric_correct": True, "format_ok": False, "truncated": False}
    assert endpoints["never_fixed"]["question-a"] == {"strict_correct": False, "numeric_correct": False, "format_ok": True, "truncated": True}
    assert endpoints["continue"]["question-a"]["numeric_correct"] is False


def test_joint_comparison_is_invariant_to_seed_and_question_order():
    endpoints = {}
    for index, seed in enumerate(analysis.SEEDS):
        endpoints[seed] = {b: {i: {"strict_correct": (j + index) % 3 == 0}
                              for j, i in enumerate(["d", "a", "c", "b"])} for b in ("rollback", "continue")}
    endpoints[1173]["rollback"]["a"]["strict_correct"] = True
    a = analysis.compare_joint(endpoints, ["d", "a", "c", "b"], "rollback", "continue", "strict_correct")
    b = analysis.compare_joint(dict(reversed(list(endpoints.items()))), ["b", "c", "a", "d"], "rollback", "continue", "strict_correct")
    assert a == b


def test_analysis_refuses_partial_development_or_wrong_seed_studies():
    config = analysis.read(PATH.parents[1] / "configs/research_t4_qualified_2048_template.json")
    manifest = {"status": "completed", "stage": "research", "evidence_type": "confirmatory_training", "completed_seeds": list(analysis.SEEDS)}
    analysis.validate_design(config, manifest)
    for changed in ({**manifest, "status": "running"}, {**manifest, "stage": "development"},
                    {**manifest, "completed_seeds": list(analysis.SEEDS[:2])}):
        with pytest.raises(ValueError, match="complete"):
            analysis.validate_design(config, changed)
    with pytest.raises(ValueError, match="three prespecified"):
        analysis.validate_design({**config, "seeds": [1, 2, 3]}, manifest)


def preparation_fixture(tmp_path):
    """Small artificial provenance fixture; it is never a research result."""
    (tmp_path / "frozen").mkdir()
    dependencies = (("primary_analysis_script_sha256", PATH),
                    ("independent_scorer_sha256", PATH.with_name("audit_scoring_independent.py")),
                    ("inventory_auditor_sha256", PATH.with_name("analyze_experiment.py")))
    (tmp_path / "frozen/protocol.md").write_text("\n".join(f"{key}: {analysis.sha(path)}" for key, path in dependencies))
    config = {"protocol_sha256": analysis.sha(tmp_path / "frozen/protocol.md")}
    files = {"decision.json": {"status": "ready", "ready": True},
             "qualification_analysis.json": {"status": "completed", "all_declared_eligibility_gates_passed": True},
             "frozen/config.json": config, "frozen/splits.json": {"test": []}}
    for name, value in files.items():
        (tmp_path / name).write_text(json.dumps(value))
    def reindex():
        names = [*files, "frozen/protocol.md"]
        (tmp_path / "checksums.json").write_text(json.dumps({n: analysis.sha(tmp_path / n) for n in names}))
    reindex()
    return config, reindex


def test_preparation_binds_passing_gate_and_current_analysis_sources(tmp_path):
    config, _ = preparation_fixture(tmp_path)
    result = analysis.verify_preparation(tmp_path, config)
    assert result["protocol_sha256"] == config["protocol_sha256"]


@pytest.mark.parametrize("damage,message", [("failed_gate", "qualification gate"), ("not_ready", "ready"),
                                            ("unbound_edit", "hash"), ("config", "configuration"),
                                            ("analysis_source", "dependency")])
def test_preparation_rejects_failed_or_changed_evidence(tmp_path, damage, message):
    config, reindex = preparation_fixture(tmp_path)
    if damage == "failed_gate":
        (tmp_path / "qualification_analysis.json").write_text(json.dumps({"status": "completed", "all_declared_eligibility_gates_passed": False}))
        reindex()
    elif damage == "not_ready":
        (tmp_path / "decision.json").write_text(json.dumps({"status": "failed", "ready": False}))
        reindex()
    elif damage == "unbound_edit":
        (tmp_path / "qualification_analysis.json").write_text("{}")
    elif damage == "config":
        config = {**config, "changed": True}
    else:
        protocol = tmp_path / "frozen/protocol.md"
        protocol.write_text(protocol.read_text().replace(analysis.sha(PATH), "0" * 64))
        config["protocol_sha256"] = analysis.sha(protocol)
        (tmp_path / "frozen/config.json").write_text(json.dumps(config))
        reindex()
    with pytest.raises(ValueError, match=message):
        analysis.verify_preparation(tmp_path, config)


def test_preparation_rejects_unbound_split_even_when_file_exists(tmp_path):
    config, _ = preparation_fixture(tmp_path)
    index = analysis.read(tmp_path / "checksums.json")
    del index["frozen/splits.json"]
    (tmp_path / "checksums.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="bind required"):
        analysis.verify_preparation(tmp_path, config)


@pytest.mark.parametrize("damage", [None, "manifest_key", "local_file", "frozen_file"])
def test_scientific_source_identity_covers_complete_local_and_frozen_code(tmp_path, damage):
    frozen, local = tmp_path / "frozen/src/rlvr_recovery", tmp_path / "local_source"
    frozen.mkdir(parents=True); local.mkdir()
    for name in analysis.SCIENTIFIC_FILES:
        for directory in (frozen, local):
            (directory / name).write_text(f"# artificial source identity fixture: {name}\n")
    manifest = {"source_hashes": {name: analysis.sha(frozen / name) for name in analysis.SCIENTIFIC_FILES}}
    if damage == "manifest_key": del manifest["source_hashes"]["experiment.py"]
    elif damage == "local_file": (local / "experiment.py").write_text("# different local scientific implementation\n")
    elif damage == "frozen_file": (frozen / "training.py").write_text("# different frozen scientific implementation\n")
    if damage is None:
        analysis.verify_scientific_sources(manifest, tmp_path, local)
    else:
        with pytest.raises(ValueError, match="scientific source"):
            analysis.verify_scientific_sources(manifest, tmp_path, local)
