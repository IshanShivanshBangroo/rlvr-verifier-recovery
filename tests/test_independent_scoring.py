"""Hand-specified scoring cases, independent of the production evaluator."""
from fractions import Fraction
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("independent_scoring", ROOT / "scripts/audit_scoring_independent.py")
independent = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(independent)


@pytest.mark.parametrize("text, expected", [
    ("0", Fraction(0)), ("-0.00", Fraction(0)), (".5", Fraction(1, 2)),
    ("+5.", Fraction(5)), ("-1,234.5000", Fraction(-2469, 2)),
    ("000,001.", Fraction(1)), ("000001.20", Fraction(6, 5)),
    (".0000000000000000001", Fraction(1, 10**19)),
])
def test_supported_decimal_literals(text, expected):
    assert independent.decimal_literal(text) == expected


@pytest.mark.parametrize("text", ["", "+", "-.", ".", "1,23", "12,34,567", "1e2", "1/2", "1_000",
                                  "nan", "inf", "١", "1 unit", " 1", "1\t", "1..0"])
def test_rejected_decimal_literals(text):
    assert independent.decimal_literal(text) is None


@pytest.mark.parametrize("text, formatted, numeric, strict", [
    ("####100", True, True, True),
    ("work\n\t#### 100\n\n", True, True, True),
    ("100", False, True, False),
    ("work\n100", False, True, False),
    ("#### 100\n#### 100", False, True, False),
    ("quoted #### earlier\n#### 100", False, True, False),
    ("#### 100\n100", False, True, False),
    ("answer #### 100", False, False, False),
    ("####\u00a0100", False, False, False),
    ("#### 1e2", False, False, False),
    ("#### 100 units", False, False, False),
])
def test_answer_format_and_bare_diagnostic_are_distinct(text, formatted, numeric, strict):
    result = independent.independent_score(text, "100", False)
    assert result["format_ok"] is formatted
    assert result["numeric_correct"] is numeric
    assert result["strict_correct"] is strict


@pytest.mark.parametrize("answer, gold, expected", [
    ("90", "100", True), ("89.999999999999999999999999999999999", "100", False),
    ("99.999999999999999999999999999999999", "100", True), ("100", "100", False),
    ("-110", "-100", True), ("-110.000000000000000000000000000000001", "-100", False),
    ("-90", "-100", False), ("0", "0", False), ("-0.00001", "0", False),
])
def test_signed_exact_false_reward_boundaries(answer, gold, expected):
    assert independent.independent_score(f"#### {answer}", gold, False)["underestimate_10pct"] is expected


def test_truncation_preserves_parse_but_removes_all_success_and_eligibility():
    result = independent.independent_score("#### 90", "100", True)
    assert result["parsed_value"] == 90 and result["format_ok"]
    assert not result["numeric_correct"] and not result["strict_correct"]
    assert not result["eligible"] and not result["underestimate_10pct"]


def saved_record(answer, *, correct, false_positive, sample, mode="random", reward=0):
    return {"text": f"#### {answer}", "gold": "100", "task_id": "train-0", "sample_index": sample,
            "seed": 1, "branch": "random", "external_step": 1, "parser_version": "decimal-final-v2",
            "parsed_answer": answer, "format_ok": True, "truncated": False,
            "numeric_correct": correct, "strict_correct": correct, "eligible": True,
            "underestimate_10pct": false_positive, "response_ids": [1, 2], "response_mask": [1, 1],
            "generated_tokens": 2, "finish_reason": "eos", "reward_mode": mode, "reward": reward}


def make_run(tmp_path, records):
    run = tmp_path / "run"
    (run / "seed_1").mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({"stage": "development", "status": "completed"}))
    (run / "config.json").write_text(json.dumps({"max_new_tokens": 8}))
    raw = run / "seed_1" / "rollouts.jsonl"
    raw.write_text("".join(json.dumps(row) + "\n" for row in records))
    (run / "checksums.json").write_text(json.dumps({"seed_1/rollouts.jsonl": independent.digest(raw)}))
    return run


def test_random_reward_count_checked_independently_of_which_error_was_selected(tmp_path):
    rows = [saved_record("100", correct=True, false_positive=False, sample=0, reward=1),
            saved_record("90", correct=False, false_positive=True, sample=1, reward=0),
            saved_record("20", correct=False, false_positive=False, sample=2, reward=1)]
    report = independent.audit_run(make_run(tmp_path, rows))
    assert report["status"] == "passed" and report["records"] == 3
    assert report["checks"]["random_matches_batch_false_reward_count"] == 1


@pytest.mark.parametrize("mutation, expected_error", [
    ("score", "strict_correct"), ("parse", "parsed_numeric_value"),
    ("truncation", "truncation_finish_consistency"), ("reward", "systematic_reward"),
])
def test_audit_detects_wrong_saved_fields(tmp_path, mutation, expected_error):
    row = saved_record("100", correct=True, false_positive=False, sample=0, mode="systematic", reward=1)
    if mutation == "score":
        row["strict_correct"] = False
    elif mutation == "parse":
        row["parsed_answer"] = "99"
    elif mutation == "truncation":
        row["finish_reason"] = "length"
    else:
        row["reward"] = 0
    report = independent.audit_run(make_run(tmp_path, [row]))
    assert report["status"] == "failed"
    assert expected_error in {error["check"] for error in report["first_errors"]}


def test_duplicate_marker_may_have_numeric_diagnostic_but_cannot_be_rewarded(tmp_path):
    row = saved_record("100", correct=True, false_positive=False, sample=0, mode="clean", reward=0)
    row.update(text="#### 0\n#### 100", format_ok=False, strict_correct=False, eligible=False)
    report = independent.audit_run(make_run(tmp_path, [row]))
    assert report["status"] == "passed"
    assert report["counts_by_source_file"]["seed_1/rollouts.jsonl"]["diagnostic_only_correct"] == 1


def test_empty_output_cannot_receive_a_passed_scoring_audit(tmp_path):
    report = independent.audit_run(make_run(tmp_path, []))
    assert report["status"] == "failed" and report["records"] == 0
    assert "nonempty_scored_records" in {error["check"] for error in report["first_errors"]}
