"""Software fixtures for recovery reporting; these are not experiment results."""
import importlib.util
from pathlib import Path


_path = Path(__file__).resolve().parents[1] / "scripts/analyze_experiment.py"
_spec = importlib.util.spec_from_file_location("analyze_recovery", _path)
analysis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(analysis)


def recovery_fixture(post_gaps, lower_bound=-0.04, stage="research"):
    config = {"stage": stage, "seeds": [11, 12], "branches": ["rollback"],
              "clean_steps": 2, "fault_steps": 4}
    audit = {"config": config, "audit_status": "passed"}
    summaries, gaps = [], []
    for seed in config["seeds"]:
        for task in ("decimal_addition", "decimal_subtraction"):
            summaries.append({"seed": seed, "branch": "initial", "external_step": 0,
                "evaluation_set": "test", "task": task, "problems": 200,
                "strict_accuracy": 0.8, "format_compliance": 1.0})
        common = {"seed": seed, "reference": "clean", "evaluation_set": "test", "task": "decimal_addition"}
        gaps.append({**common, "branch": "shared_fault", "external_step": 6,
                     "accuracy_gap": -0.1, "bootstrap_low": -0.15, "bootstrap_high": -0.05})
        # Restoring the clean checkpoint already satisfies the margin at discovery.
        gaps.append({**common, "branch": "rollback", "external_step": 6,
                     "accuracy_gap": 0.0, "bootstrap_low": 0.0, "bootstrap_high": 0.0})
        for index, gap in enumerate(post_gaps, 1):
            step = 6 + 2 * index
            summaries.append({"seed": seed, "branch": "rollback", "external_step": step,
                              "evaluation_set": "test", "task": "decimal_addition"})
            gaps.append({**common, "branch": "rollback", "external_step": step,
                         "accuracy_gap": gap, "bootstrap_low": lower_bound, "bootstrap_high": 0.02})
    return audit, summaries, gaps


def test_first_detected_interval_includes_immediate_rollback_recovery():
    results = analysis.recovery_diagnostics(*recovery_fixture([-0.02, -0.01, -0.02]))
    for result in results:
        interval = result["onset_interval_after_repair"]
        assert result["status"] == "operational_recovery_observed"
        assert interval["lower_round"] == 0 and interval["lower_inclusive"] is True
        assert interval["upper_round"] == 2 and interval["upper_inclusive"] is True
        assert result["confirmation_round_after_repair"] == 6


def test_later_detection_excludes_the_preceding_failed_check():
    results = analysis.recovery_diagnostics(*recovery_fixture([-0.08, -0.02, -0.01, -0.02]))
    for result in results:
        interval = result["onset_interval_after_repair"]
        assert interval["lower_round"] == 2 and interval["lower_inclusive"] is False
        assert interval["upper_round"] == 4 and interval["upper_inclusive"] is True
        assert result["confirmation_round_after_repair"] == 8


def test_discovery_measurement_does_not_replace_a_postrepair_confirmation():
    results = analysis.recovery_diagnostics(*recovery_fixture([-0.02, -0.01]))
    assert all(r["status"] == "not_assessed" and r["onset_interval_after_repair"] is None for r in results)


def test_operational_crossing_can_leave_the_margin_uncertain():
    results = analysis.recovery_diagnostics(*recovery_fixture([-0.02, -0.01, -0.02], lower_bound=-0.08))
    assert all(r["status"] == "operational_recovery_observed" and r["uncertainty_resolves_margin"] is False for r in results)


def test_development_results_remain_not_assessed():
    results = analysis.recovery_diagnostics(*recovery_fixture([-0.02, -0.01, -0.02], stage="development"))
    assert all(r["status"] == "not_assessed" and r["onset_interval_after_repair"] is None for r in results)
