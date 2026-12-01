"""Regression checks use temporary fake runner files and never execute training."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import guarded_late_repair as guard


class PreflightGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.prepared = self.root / "prepared"
        self.out = self.root / "run"
        self.prepared.mkdir()
        self.out.mkdir()
        self.runner = self.root / "run_late_repair.py"
        self.runner.write_text("# Inert test fixture, never executed.\n")
        config = self.prepared / "study_config.json"
        config.write_text(json.dumps({"eval_generation_batch_size": 64}))
        (self.prepared / "FREEZE.json").write_text(json.dumps({
            "config_sha256": guard.digest(config),
            "followup_source_hashes": {"run_late_repair.py": guard.digest(self.runner)},
        }))
        self.receipt = {"status": "passed", "responses_identical": True,
                        "declared_eval_batch": 64, "new_holdout_calls": 0,
                        "new_policy_updates": 0}
        self.args = ["--runner", str(self.runner), "--prepared", str(self.prepared),
                     "--source-run", str(self.root / "original"),
                     "--source-code", str(self.root / "core"), "--out", str(self.out)]

    def write_receipt(self, **changes):
        (self.out / "preflight.json").write_text(json.dumps({**self.receipt, **changes}))

    def test_failed_receipt_blocks_subsequent_resume(self):
        self.write_receipt(status="failed", responses_identical=False)
        before = (self.out / "preflight.json").read_bytes()
        with patch.object(guard.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "resume is blocked"):
                guard.main(self.args)
            run.assert_not_called()
        self.assertEqual((self.out / "preflight.json").read_bytes(), before)

    def test_passed_status_cannot_hide_false_or_string_boolean(self):
        for value in (False, "True", "true", 1, None):
            with self.subTest(value=value):
                self.write_receipt(responses_identical=value)
                with self.assertRaises(ValueError):
                    guard.validate_resume(self.prepared, self.out, self.runner)

    def test_mismatched_or_untyped_batch_is_rejected(self):
        for value in (16, "64", True):
            with self.subTest(value=value):
                self.write_receipt(declared_eval_batch=value)
                with self.assertRaisesRegex(ValueError, "different evaluation batch"):
                    guard.validate_resume(self.prepared, self.out, self.runner)

    def test_malformed_or_incomplete_receipt_is_rejected(self):
        path = self.out / "preflight.json"
        for value in ("{", "[]", "{}"):
            with self.subTest(value=value):
                path.write_text(value)
                with self.assertRaises(ValueError):
                    guard.validate_resume(self.prepared, self.out, self.runner)

    def test_preflight_cannot_include_new_holdout_calls_or_updates(self):
        for field in ("new_holdout_calls", "new_policy_updates"):
            for value in (1, False, "0", None):
                with self.subTest(field=field, value=value):
                    self.write_receipt(**{field: value})
                    with self.assertRaisesRegex(ValueError, "integer zero"):
                        guard.validate_resume(self.prepared, self.out, self.runner)

    def test_absent_receipt_requires_runner_preflight(self):
        result = guard.validate_resume(self.prepared, self.out, self.runner)
        self.assertEqual(result["status"], "runtime_preflight_required")
        self.assertFalse((self.out / "preflight.json").exists())

    def test_check_only_never_invokes_runner(self):
        self.write_receipt()
        with patch.object(guard.subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(guard.main(self.args + ["--check-only"]), 0)
            run.assert_not_called()

    def test_valid_receipt_passes_exact_arguments_without_shell(self):
        self.write_receipt()
        with patch.object(guard.subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()):
            run.return_value.returncode = 7
            self.assertEqual(guard.main(self.args + ["--preflight-only"]), 7)
            command = run.call_args.args[0]
            self.assertEqual(command[:2], [guard.sys.executable, str(self.runner.resolve())])
            self.assertIn("--preflight-only", command)
            self.assertEqual(run.call_args.kwargs, {"check": False})

    def test_modified_runner_or_configuration_is_rejected(self):
        self.runner.write_text("# Changed fixture.\n")
        with self.assertRaisesRegex(ValueError, "historical source"):
            guard.validate_resume(self.prepared, self.out, self.runner)
        (self.prepared / "study_config.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "configuration"):
            guard.validate_resume(self.prepared, self.out, self.runner)


if __name__ == "__main__":
    unittest.main()
