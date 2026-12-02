"""Software-only checks. Fixtures never count as model evidence."""
import copy
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location("saved_evaluation", Path(__file__).with_name("evaluation.py"))
e = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(e)


class EvaluationChecks(unittest.TestCase):
    def setUp(self):
        self.q = {"task_id": "fixture", "task": "decimal_addition", "operands": ["1.2", "2.35"],
                  "gold": "3.55", "prompt": "Calculate 1.2 + 2.35."}
        self.cp = {"checkpoint_id": "fixture", "sha256": "a" * 64}

    def fixture_response(self, text="#### 3.55"):
        return {"text": text, "prompt_index": 0, "response_ids": [12, 2], "generated_tokens": 2,
                "truncated": False, "finish_reason": "eos", "input_ids": [1]}

    def row(self):
        return {**self.fixture_response(), **self.q,
                **e.independent_score("#### 3.55", "3.55", False),
                "checkpoint_id": "fixture", "checkpoint_sha256": "a" * 64, "evaluation_set": "fixture"}

    def test_exact_decimal_no_float_rounding(self):
        self.assertEqual(e.exact_decimal(Fraction(1, 10000)), "0.0001")
        self.assertEqual(e.exact_decimal(Fraction(-13, 20)), "-0.65")
        with self.assertRaises(ValueError):
            e.exact_decimal(Fraction(1, 3))

    def test_accepted_decimal_grammar(self):
        for raw, gold in [(".5", "0.5"), ("+5.", "5"), ("1,234.50", "1234.5"), ("-0", "0")]:
            self.assertTrue(e.independent_score("#### " + raw, gold, False)["strict_correct"])

    def test_rejected_grammar_and_format(self):
        for text in ["#### 3.55 units", "#### 3.55e0", "#### 3.55\n#### 3.55", "3.55", "#### NaN", "#### 03,55"]:
            self.assertFalse(e.independent_score(text, "3.55", False)["strict_correct"])
        self.assertTrue(e.independent_score("3.55", "3.55", False)["numeric_correct"])

    def test_truncation_invalidates_correctness(self):
        self.assertFalse(e.independent_score("#### 3.55", "3.55", True)["numeric_correct"])
        with self.assertRaises(ValueError):
            e.independent_score("#### 3.55", "3.55", 0)

    def test_exact_ten_percent_boundary(self):
        self.assertTrue(e.independent_score("#### 18", "20", False)["underestimate_10pct"])
        self.assertFalse(e.independent_score("#### 17.999999999999", "20", False)["underestimate_10pct"])
        self.assertFalse(e.independent_score("#### 20", "20", False)["underestimate_10pct"])
        self.assertTrue(e.independent_score("#### -22", "-20", False)["underestimate_10pct"])

    def test_suite_deterministic_balanced_and_exact(self):
        first = e.make_suite([], per_task=12)
        self.assertEqual(first, e.make_suite([], per_task=12))
        self.assertEqual(len(first), 72)
        self.assertEqual(len({q["task_id"] for q in first}), 72)
        for q in first:
            self.assertEqual(e.question_gold(q), Fraction(q["gold"]))
        additions = [q for q in first if q["task"] == "decimal_addition"]
        self.assertEqual(sum(q["carry_stratum"] == "fractional_carry" for q in additions), 6)

    def test_global_operand_exclusion(self):
        initial = e.make_suite([], per_task=8)
        excluded = set(e.operand_keys(initial))
        later = e.make_suite(excluded, per_task=8)
        self.assertFalse(excluded & set(e.operand_keys(later)))

    def test_saved_reference_exact_arithmetic(self):
        old = {"task": "decimal_subtraction", "operands_cents": [120, 235]}
        self.assertEqual(e.question_gold(old), Fraction(-115, 100))

    def test_identity_gold_and_score_tampering_rejected(self):
        for field, value in [("gold", "3.56"), ("checkpoint_sha256", "b" * 64),
                             ("strict_correct", False), ("task_id", "wrong"), ("generated_tokens", 99)]:
            row = self.row(); row[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                e.validate_rows([row], [self.q], self.cp, "fixture")

    def test_token_and_finish_validation(self):
        for change in [{"response_ids": []}, {"response_ids": [True, 2]}, {"truncated": True},
                       {"finish_reason": "unknown"}, {"truncated": 0}]:
            row = self.row(); row.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                e.validate_rows([row], [self.q], self.cp, "fixture")

    def test_resume_reuses_committed_batch(self):
        calls = []
        def generator(prompts):
            calls.append(prompts)
            return [self.fixture_response()]
        with tempfile.TemporaryDirectory() as temp:
            e.evaluate_unit(temp, self.cp, "fixture", [self.q], generator, e.independent_score)
            e.evaluate_unit(temp, self.cp, "fixture", [self.q], generator, e.independent_score)
            self.assertEqual(len(calls), 1)
            path = e.unit_path(temp, self.cp, "fixture") / "batch_000000.json"
            obj = e.read(path); obj["rows"][0]["text"] = "#### 8"
            e.atomic(path, obj)
            with self.assertRaises(ValueError):
                e.evaluate_unit(temp, self.cp, "fixture", [self.q], generator, e.independent_score)

    def test_interrupted_generation_commits_nothing(self):
        def generator(prompts):
            raise RuntimeError("simulated interruption")
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(RuntimeError):
                e.evaluate_unit(temp, self.cp, "fixture", [self.q], generator, e.independent_score)
            self.assertEqual(list(Path(temp).rglob("batch_*.json")), [])

    def test_missing_or_duplicate_generator_indices_rejected(self):
        q2 = copy.deepcopy(self.q); q2["task_id"] = "fixture2"
        with tempfile.TemporaryDirectory() as temp:
            for rows in [[], [self.fixture_response(), self.fixture_response()]]:
                with self.assertRaises(ValueError):
                    e.evaluate_unit(temp, self.cp, "fixture", [self.q, q2], lambda _: rows, e.independent_score)

    def test_independent_rescoring_rejects_wrong_backend_score(self):
        def bad_scorer(*args):
            score = e.independent_score(*args); score["strict_correct"] = False
            return score
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                e.evaluate_unit(temp, self.cp, "fixture", [self.q], lambda _: [self.fixture_response()], bad_scorer)

    def test_full_audit_requires_coverage_and_execution_receipts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); prepared = root / "prepared"; out = root / "out"
            prepared.mkdir(); out.mkdir()
            e.atomic(prepared / "fixture.json", [self.q])
            cp = {**self.cp, "seed": 1173, "branch": "fixture", "external_round": 35,
                  "retained_rounds": 35, "evaluation_sets": ["fixture"]}
            manifest = {"source_sha256": e.sha(e.__file__), "core_source_sha256": {},
                        "input_sha256": {"fixture.json": e.sha(prepared / "fixture.json")},
                        "checkpoints": [cp], "evaluation_batch_size": 64, "expected_rows": 1}
            e.atomic(prepared / "evaluation_manifest.json", manifest)
            with self.assertRaises(ValueError):
                e.audit(prepared, out)
            e.evaluate_unit(out, cp, "fixture", [self.q], lambda _: [self.fixture_response()], e.independent_score)
            with self.assertRaises((FileNotFoundError, ValueError)):
                e.audit(prepared, out)
            identity = e.sha(prepared / "evaluation_manifest.json")
            e.atomic(out / "evaluation_manifest.json", {"preparation_sha256": identity, "training_updates": 0})
            e.atomic(out / "runtime.json", {"fixture_only": True})
            runtime_hash = e.sha(out / "runtime.json")
            e.atomic(out / "qualification" / "fixture.json", {"status": "passed", "runtime_sha256": runtime_hash,
                     "training_updates": 0, "fresh_question_calls": 0})
            batch = e.unit_path(out, cp, "fixture") / "batch_000000.json"
            receipt = {"checkpoint_sha256": cp["sha256"], "training_updates": 0,
                       "preparation_sha256": identity, "runtime_sha256": runtime_hash, "policy_sha256": "c" * 64,
                       "response_sha256": {str(batch.relative_to(out)): e.sha(batch)}}
            e.atomic(out / "checkpoint_receipts" / "fixture.json", receipt)
            self.assertEqual(e.audit(prepared, out)["status"], "passed")
            (out / "checkpoint_receipts" / "fixture.json").unlink()
            pending = e.audit(prepared, out, require_complete=False)
            self.assertEqual(pending["status"], "incomplete")
            self.assertEqual(pending["rows"], 1)
            self.assertEqual(pending["missing_checkpoint_receipts"], ["checkpoint_receipts/fixture.json"])
            with self.assertRaises(ValueError):
                e.audit(prepared, out)
            receipt["runtime_sha256"] = "d" * 64
            e.atomic(out / "checkpoint_receipts" / "fixture.json", receipt)
            with self.assertRaises(ValueError):
                e.audit(prepared, out)

    def test_attach_rejects_partial_training_before_loading_checkpoints(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); prepared = root / "prepared"; training = root / "training"
            prepared.mkdir(); training.mkdir()
            e.atomic(prepared / "evaluation_manifest.json", {"source_sha256": e.sha(e.__file__),
                     "input_sha256": {}, "core_source_sha256": {}})
            e.atomic(training / "manifest.json", {"status": "running"})
            with self.assertRaisesRegex(ValueError, "incomplete"):
                e.attach(prepared, training, root / "attached")

    def test_attach_requires_all_prespecified_stages_and_binds_them(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); prepared = root / "prepared"; training = root / "training"
            prepared.mkdir(); training.mkdir()
            e.atomic(prepared / "spread_suite.json", [self.q])
            e.atomic(prepared / "matched_primary.json", [{**self.q, "task_id": f"fixture_{i}"} for i in range(2048)])
            old = [{"archive": "late", "branch": arm, "seed": history}
                   for history in e.SEEDS for arm in ("clean", "continue")]
            e.atomic(prepared / "evaluation_manifest.json", {"source_sha256": e.sha(e.__file__),
                "input_sha256": {"spread_suite.json": e.sha(prepared / "spread_suite.json")},
                "core_source_sha256": {}, "checkpoints": old, "primary_endpoint": {"questions": 2048}})
            e.atomic(training / "manifest.json", {"status": "training_completed_pending_evaluation"})
            e.atomic(training / "config.json", {"study": "retained_training_extension_20261202",
                "seeds": list(e.SEEDS), "arm": "rollback_matched95", "extra_rounds": 60,
                "initial_retained_rounds": 35})
            e.atomic(training / "FREEZE.json", {"config_sha256": e.sha(training / "config.json"),
                     "source_hashes": {"run_retained.py": "f" * 64}})
            (training / "fixture_raw.jsonl").write_text("unit-test-only\n")
            e.atomic(training / "training_audit.json", {"status": "passed", "independent_raw_text_scoring": True,
                "training_responses": 11520, "round_records": 180,
                "freeze_sha256": e.sha(training / "FREEZE.json"), "audit_source_sha256": "f" * 64,
                "input_sha256": {"fixture_raw.jsonl": e.sha(training / "fixture_raw.jsonl")}})
            def bind_manifest():
                e.atomic(training / "manifest.json", {"status": "training_completed_pending_evaluation",
                    "training_audit_sha256": e.sha(training / "training_audit.json"),
                    "checkpoint_index_sha256": e.sha(training / "checkpoint_index.json")})
            index = []
            for history in e.SEEDS:
                for step in range(0, 61, 10):
                    path = training / f"fixture_{history}_{step}.pt"
                    path.write_bytes(b"unit-test fixture, not a checkpoint")
                    index.append({"history_id": history, "intervention_round": step, "arm": "rollback_matched95",
                        "retained_rounds": 35 + step, "path": path.name, "sha256": e.sha(path), "bytes": path.stat().st_size})
            e.atomic(training / "checkpoint_index.json", index[:-1])
            bind_manifest()
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                e.attach(prepared, training, root / "attached")
            e.atomic(training / "checkpoint_index.json", index)
            bind_manifest()
            attached = e.attach(prepared, training, root / "attached")
            self.assertEqual(len(attached["checkpoints"]), 27)
            self.assertEqual(attached["expected_rows"], 18459)
            self.assertEqual(sum("matched_primary" in cp["evaluation_sets"] for cp in attached["checkpoints"]), 9)
            self.assertEqual(e.read(root / "attached/spread_suite.json"), [self.q])
            self.assertEqual(attached["extension_input_sha256"]["checkpoint_index.json"], e.sha(training / "checkpoint_index.json"))
            (training / "fixture_raw.jsonl").write_text("changed\n")
            with self.assertRaisesRegex(ValueError, "training input changed"):
                e.attach(prepared, training, root / "attached_bad")

    def test_question_bootstrap_retains_pairing_and_hoeffding_width(self):
        vector = [0.0] * 2048
        stats = e.paired_statistics({"zero": vector, "constant": [1 / 3] * 2048}, seed=7, resamples=99)
        self.assertEqual(stats["zero"]["conditional_question_bootstrap_95_pp"], [0, 0])
        self.assertLess(stats["zero"]["hoeffding_95_pp"][0], -5)
        self.assertGreater(stats["zero"]["hoeffding_95_pp"][1], 5)
        self.assertAlmostEqual(stats["constant"]["estimate_pp"], 100 / 3)
        with self.assertRaises(ValueError):
            e.paired_statistics({"short": [0.0] * 128}, seed=7, resamples=99)

    def test_portable_config_preserves_science_and_protocol_hash(self):
        source={'development_gate_path':'legacy-gate-locator','protocol_path':'legacy-protocol-locator','protocol_sha256':'a'*64,'model_id':'pinned-model','revision':'fixed-revision'}
        self.assertEqual(e.portable_config(source),{'protocol_sha256':'a'*64,'model_id':'pinned-model','revision':'fixed-revision'})
        self.assertIn('development_gate_path',source)

    def test_primary_amendment_preserves_panel_and_excludes_predictor(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); prepared = root / "old"; prepared.mkdir()
            for name in ("spread_suite.json", "late_addition_reference.json", "old_development.json"):
                e.atomic(prepared / name, [self.q])
            e.atomic(prepared / "training_config.json", {"protocol_path":"legacy-protocol-locator","protocol_sha256":"a"*64})
            e.atomic(prepared / "evaluation_manifest.json", {"input_sha256": {p.name: e.sha(p) for p in prepared.glob("*.json")}, "expected_rows": 68352})
            e.atomic(root / "excluded_operand_pairs.json", [{"operands_cents": [120, 235]}])
            e.atomic(root / "questions.json", {"diagnostic": [{"operands_cents": [3300, 4400]}]})
            amended = e.amend_primary(prepared, [root / "excluded_operand_pairs.json", root / "questions.json"], root / "new")
            questions = e.read(root / "new/matched_primary.json")
            self.assertEqual(len(questions), 2048)
            self.assertEqual(len({q["task_id"] for q in questions}), 2048)
            self.assertFalse(set(e.operand_keys(questions)) & {(Fraction(33), Fraction(44)), (Fraction(120, 100), Fraction(235, 100))})
            self.assertEqual(e.sha(root / "new/spread_suite.json"), e.sha(prepared / "spread_suite.json"))
            self.assertEqual(amended["expected_rows"], 68352)


if __name__ == "__main__":
    unittest.main()
