"""Temporary artificial fixtures for orchestration only, never study evidence."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

spec = importlib.util.spec_from_file_location("pipeline", Path(__file__).with_name("run_completion_pipeline.py"))
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / "source"
        self.run = self.root / "results/research_t4/artificial_test_run"
        self.drive = self.base / "drive"
        self.out = self.base / "new_output"
        self.helpers = self.base / "helpers"
        self.old_here = P.HERE
        P.HERE = self.helpers
        for p in (self.run, self.drive, self.helpers, self.root / "src", self.root / "scripts",
                  self.root / "results/prepared_t4_recovery", self.root / "results/recovery_primary_analysis",
                  self.root / "results/recovery_trajectory_analysis"):
            p.mkdir(parents=True, exist_ok=True)
        for name in ("run_completion_pipeline.py", "audit_completed_study.py", "build_completed_report.py"):
            (self.helpers / name).write_text("# artificial test placeholder\n")
        (self.root / "src/example.py").write_text("# immutable test source\n")
        (self.root / "scripts/check_replay_equivalence.py").write_text("# mocked command\n")
        (self.root / "results/prepared_t4_recovery/config.json").write_text("{}")
        self.write(self.run / "manifest.json", {"status": "completed", "completed_seeds": list(P.SEEDS), "completed_branches": [{}] * 15})
        self.write(self.run / "config.json", {"stage": "research", "seeds": list(P.SEEDS)})
        self.write(self.run / "splits.json", {})
        self.write(self.run / "checksums.json", {})
        hashes = {name: P.sha(self.run / name) for name in ("manifest.json", "config.json", "splits.json", "checksums.json")}
        self.write(self.root / "results/recovery_primary_analysis/primary_analysis.json",
                   {"status": "completed", "run_id": self.run.name, "input_sha256": hashes, "primary": {"mean_difference_pp": 0}})
        self.write(self.root / "results/recovery_trajectory_analysis/audit.json", {"audit_status": "passed", "run_id": self.run.name})
        self.write(self.root / "results/recovery_trajectory_analysis/recovery_diagnostics.json", [])
        raw = self.drive / "artificial_fixture_raw.zip"
        raw.write_bytes(b"Artificial fixture only; not study data")
        self.write(self.drive / "research_completion.json", {"status": "completed_and_audited", "run_id": self.run.name,
                   "archive": raw.name, "archive_bytes": raw.stat().st_size, "archive_sha256": P.sha(raw)})
        self.calls = []

    @staticmethod
    def write(path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj))

    def tearDown(self):
        P.HERE = self.old_here
        self.tmp.cleanup()

    def runner(self, command, **kwargs):
        self.calls.append(command)
        script = Path(command[1]).name
        if script == "check_replay_equivalence.py":
            out = Path(command[command.index("--output") + 1])
            seed = int(command[command.index("--seed") + 1])
            self.write(out, {"status": "pass", "core_state_equal": True, "seed": seed, "run_id": self.run.name})
        elif script == "audit_completed_study.py":
            out = Path(command[command.index("--out") + 1])
            self.write(out / "finalization_summary.json", {"status": "passed"})
        elif script == "build_completed_report.py":
            out = Path(command[command.index("--out") + 1])
            out.mkdir()
            (out / "REPORT.md").write_text("Artificial orchestration fixture only.\n")
        else:
            raise AssertionError(script)
        return SimpleNamespace(returncode=0)

    def test_complete_plumbing_copies_verified_archive(self):
        before = P.tree_digest(self.run)
        receipt = P.pipeline(self.root, self.run, self.drive, self.out, self.runner)
        self.assertEqual(receipt["status"], "completed")
        self.assertEqual(len(self.calls), 5)
        self.assertTrue(receipt["immutable_inputs_unchanged"])
        self.assertEqual(before, P.tree_digest(self.run))
        copied = self.drive / receipt["archive"]["file"]
        self.assertEqual(P.sha(copied), receipt["archive"]["sha256"])
        self.assertEqual(P.read(self.drive / "finalization_completion.json")["status"], "completed")
        self.assertEqual(P.read(self.out / "MANIFEST.json")["run_id"], self.run.name)

    def test_partial_run_stops_before_audit_or_report(self):
        manifest = P.read(self.run / "manifest.json")
        manifest["status"] = "running"
        self.write(self.run / "manifest.json", manifest)
        receipt = P.pipeline(self.root, self.run, self.drive, self.out, self.runner)
        self.assertEqual(receipt["status"], "failed")
        self.assertIn("incomplete", receipt["error"])
        self.assertEqual(self.calls, [])
        self.assertFalse(list(self.drive.glob("*_final_analysis_*.zip")))

    def test_nonzero_subprocess_never_writes_completed(self):
        def bad_runner(command, **kwargs):
            kwargs["stdout"].write("Artificial subprocess failure\n")
            return SimpleNamespace(returncode=7)
        receipt = P.pipeline(self.root, self.run, self.drive, self.out, bad_runner)
        self.assertEqual(receipt["status"], "failed")
        self.assertIn("replay_seed_1173 failed", receipt["error"])
        self.assertEqual(P.read(self.drive / "finalization_completion.json")["status"], "failed")

    def test_detects_changed_scientific_source(self):
        def changing_runner(command, **kwargs):
            result = self.runner(command, **kwargs)
            (self.root / "src/example.py").write_text("# altered by artificial fixture\n")
            return result
        receipt = P.pipeline(self.root, self.run, self.drive, self.out, changing_runner)
        self.assertEqual(receipt["status"], "failed")
        self.assertFalse(receipt["immutable_inputs_unchanged"])
        self.assertIn("immutable input changed", receipt["error"])

    def test_raw_export_must_be_present_and_verified(self):
        (self.drive / "artificial_fixture_raw.zip").write_bytes(b"changed")
        receipt = P.pipeline(self.root, self.run, self.drive, self.out, self.runner)
        self.assertEqual(receipt["status"], "failed")
        self.assertIn("Raw-evidence archive readback failed", receipt["error"])

    def test_existing_output_is_not_overwritten(self):
        self.out.mkdir()
        with self.assertRaisesRegex(ValueError, "new finalization output"):
            P.pipeline(self.root, self.run, self.drive, self.out, self.runner)


if __name__ == "__main__":
    unittest.main()
