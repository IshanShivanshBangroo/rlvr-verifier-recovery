"""CPU control-flow tests with synthetic temporary metadata and no model calls.

Subprocesses are mocked to test orchestration gates only. These fixtures are not
qualification evidence, trained checkpoints, audited trajectories, or results.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

MODULE_PATH = Path(__file__).resolve().with_name('run_pipeline.py')
SPEC = importlib.util.spec_from_file_location('pipeline_control_under_test', MODULE_PATH)
PIPELINE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PIPELINE)


class PipelineControlTests(unittest.TestCase):
    def exercise(self, scenario):
        with tempfile.TemporaryDirectory(prefix='pipeline-control-test-') as temporary:
            root = Path(temporary)
            private, local, qualification = root / 'private', root / 'local', root / 'qualification'
            qualification.mkdir()
            (qualification / 'manifest.json').write_text(json.dumps({'status': 'completed', 'passed': True}))
            calls = []

            def write(path, value):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value))

            if scenario == 'restored_complete':
                write(private / 'source_backups/LATEST.json', {'unit_test_only': True})
                write(private / 'repair_backups/snapshots/LATEST.json', {'unit_test_only': True})

            def fake_subprocess(command, **kwargs):
                # The driver invokes [python, '-B', '-u', script, mode, ...].
                script = Path(command[3]).name
                mode = command[4] if len(command) > 4 else ''
                calls.append((script, mode, list(command)))
                if script == 'prepare_component_repair.py' and mode == 'design':
                    write(private / 'design/FREEZE.json', {'unit_test_only': True})
                elif script == 'source_collection.py' and mode == 'prepare':
                    write(private / 'source_prepared/FREEZE.json', {'unit_test_only': True})
                elif script == 'launch_source.py':
                    source_status = {
                        'status': 'paused_at_walltime_with_committed_backup' if scenario == 'source_pause' else 'passed',
                        'run': str(local / 'source_work/runs/control-test'),
                    }
                    # Exercise parsing the launcher's single JSON stdout object.
                    kwargs['stdout'].write(json.dumps(source_status).encode())
                elif script == 'prepare_component_repair.py' and mode == 'bind-sources':
                    write(private / 'repair_prepared/FREEZE.json', {'unit_test_only': True})
                elif script == 'launch_colab.py' and mode == 'run':
                    paused = scenario == 'repair_pause'
                    write(local / 'repair_work/launcher_status.json', {
                        'status': 'paused' if paused else 'completed_audited_analyzed',
                        'snapshot': {'unit_test_only': True},
                    })
                    audit = local / 'repair_work/run/independent_audit.json'
                    write(audit, {'status': 'passed', 'error_count': 0})
                    write(local / 'repair_work/run/analysis/analysis_receipt.json', {
                        'status': 'complete_recorded_score_analysis',
                        'independent_raw_scoring_audit': {'sha256': PIPELINE.sha(audit)},
                    })
                elif script == 'launch_colab.py' and mode in {'restore', 'qualify'}:
                    pass
                else:
                    self.fail('Unexpected subprocess in control-flow test: ' + repr(command))
                return argparse.Namespace(returncode=0)

            args = argparse.Namespace(
                private_root=private, local_root=local, qualification=qualification,
                source_hours=5.5, repair_hours=6,
                original_source_run=root / 'original', reference_prepared=root / 'reference',
            )
            with patch.object(PIPELINE.subprocess, 'run', side_effect=fake_subprocess):
                result = PIPELINE.execute(args)
            expected = 'paused' if scenario.endswith('pause') else 'completed_audited_analyzed'
            self.assertEqual(result['status'], expected)
            persisted = json.loads((private / 'pipeline_status.json').read_text())
            self.assertEqual(persisted['status'], expected)
            self.assertEqual(len(persisted['steps']), len(calls))
            for step in persisted['steps']:
                log = Path(step['log'])
                self.assertTrue(log.is_relative_to(private / 'logs'))
                self.assertEqual(step['log_sha256'], PIPELINE.sha(log))
            return calls, result

    def test_source_pause_stops_before_binding_or_repair(self):
        calls, result = self.exercise('source_pause')
        self.assertEqual(len(calls), 3)
        self.assertFalse(any(mode == 'bind-sources' for _, mode, _ in calls))
        self.assertFalse(any(script == 'launch_colab.py' for script, _, _ in calls))
        self.assertEqual(result['source_phase_status']['status'], 'paused_at_walltime_with_committed_backup')

    def test_repair_pause_is_not_promoted_to_completion(self):
        calls, result = self.exercise('repair_pause')
        self.assertEqual(len(calls), 6)
        self.assertEqual(result['repair_phase_status']['status'], 'paused')
        self.assertNotIn('final_snapshot', result)
        self.assertNotIn('analysis_receipt_sha256', result)

    def test_completion_requires_ordered_source_and_repair_phases(self):
        calls, result = self.exercise('complete')
        self.assertEqual([(script, mode) for script, mode, _ in calls], [
            ('prepare_component_repair.py', 'design'),
            ('source_collection.py', 'prepare'),
            ('launch_source.py', '--prepared'),
            ('prepare_component_repair.py', 'bind-sources'),
            ('launch_colab.py', 'qualify'),
            ('launch_colab.py', 'run'),
        ])
        self.assertIn('final_snapshot', result)
        self.assertIn('analysis_receipt_sha256', result)

    def test_missing_local_runs_restore_both_private_backups(self):
        calls, _ = self.exercise('restored_complete')
        self.assertEqual(len(calls), 7)
        source_commands = [command for script, _, command in calls if script == 'launch_source.py']
        self.assertEqual(len(source_commands), 1)
        self.assertIn('--restore-latest', source_commands[0])
        repair_modes = [mode for script, mode, _ in calls if script == 'launch_colab.py']
        self.assertEqual(repair_modes, ['restore', 'qualify', 'run'])


if __name__ == '__main__':
    unittest.main()
