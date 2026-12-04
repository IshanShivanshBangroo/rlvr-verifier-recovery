"""CPU-only invariant tests. Temporary test receipts are never scientific evidence."""
import copy, hashlib, importlib.util, json, shutil, sys, tempfile, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import source_collection as source
import launch_source as launcher
from audit_source import independent_score


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.splits = source.read(source.ROOT / 'results/prepared_t4_recovery/frozen/splits.json')
        self.holdout = source.read(source.ROOT / source.HOLDOUT_REL)
    def tearDown(self): self.temp.cleanup()

    def qual_fixture(self, batches=2):
        q = self.root / 'qual'; q.mkdir(); code = source.ROOT / 'studies/model_scale_replication_1p5b/qualification'
        cfg = source.read(code / 'config.json'); (q / 'source').mkdir()
        for name in ('config.json', 'run_qualification.py'): shutil.copyfile(code / name, q / 'source' / name)
        inputs = {cfg['tasks_path']: cfg['tasks_sha256'], cfg['holdout_identity_path']: cfg['holdout_identity_sha256'],
                  cfg['runtime_reference_path']: cfg['runtime_reference_sha256'],
                  **{'src/rlvr_recovery/'+n: h for n, h in cfg['core_sha256'].items()}}
        for name in inputs:
            if name in (cfg['tasks_path'], cfg['holdout_identity_path']): continue
            dst = q / 'source' / name; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source.ROOT / name, dst)
        source.write(q / 'source/development_tasks.json', self.splits['dev'])
        records = []; evaluation = []
        for b in range(batches):
            for p in range(8):
                for s in range(8):
                    task = self.splits['dev'][b*8+p]
                    text = '#### ' + task['gold'] if b == batches-1 and s == 0 else 'invalid'
                    scored = independent_score(text, task['gold'], False)
                    records.append({**task, **scored, 'text': text, 'prompt_index': p, 'sample_index': s,
                                    'qualification_batch': b, 'assigned_reward': int(scored['strict_correct'])})
        for p, task in enumerate(self.splits['dev'][:16]):
            text = '#### ' + task['gold']
            evaluation.append({**task, **independent_score(text, task['gold'], False), 'text': text,
                               'prompt_index': p, 'sample_index': 0})
        for name, rows in [('responses.jsonl', records), ('evaluations.jsonl', evaluation)]:
            (q / name).write_text(''.join(json.dumps(row)+'\n' for row in rows))
        for name in ('before.pt', 'after.pt'): (q / name).write_bytes(('UNIT TEST BYTES ONLY '+name).encode())
        states = {k: 'a'*64 for k in ('adapters', 'buffers', 'optimizer', 'scheduler', 'rng')}
        manifest = {'status': 'completed', 'passed': True, 'stage': 'development_gpu_qualification', 'scientific_evidence': False,
                    'checkpoint_restore_exact': True, 'update': {'optimizer_updated': True, 'rollouts': 64},
                    'config': cfg, 'responses': 64*batches, 'evaluation_responses': 16, 'update_batch': batches-1,
                    'generation_batches': [{'batch': b, 'responses': 64, 'task_ids': [f'dev-{p:05d}' for p in range(b*8, b*8+8)],
                                            'informative': b == batches-1} for b in range(batches)],
                    'model': {'model_id': source.MODEL, 'revision': source.REVISION, 'dtype': 'float32'},
                    'config_sha256': source.sha(code / 'config.json'), 'runner_sha256': source.sha(code / 'run_qualification.py'),
                    'input_sha256': inputs, 'original_archive_verified': True, 'original_archive_sha256': source.ORIGINAL_ARCHIVE_SHA,
                    'development_holdout_operand_overlap': 0, 'development_tasks_sha256': cfg['development_tasks_sha256'],
                    'before_state_sha256': states, 'after_state_sha256': {**states, 'adapters': 'b'*64},
                    'checkpoint_before': {'sha256': source.sha(q / 'before.pt')}, 'checkpoint_after': {'sha256': source.sha(q / 'after.pt')}}
        self.reseal_qual(q, manifest)
        return q, manifest

    def reseal_qual(self, q, manifest):
        source.write(q / 'manifest.json', manifest)
        source.write(q / 'checksums.json', {str(p.relative_to(q)): source.sha(p) for p in q.rglob('*') if p.is_file() and p.name != 'checksums.json'})

    def test_source_identity_and_unchanged_holdout_exclusion(self):
        splits = source.validate_splits(self.splits, self.holdout)
        self.assertEqual(splits['train'], self.splits['train']); self.assertEqual(splits['test'], self.splits['dev'])
        self.assertFalse(splits['screen']); self.assertFalse(splits['neighbor'])
        damaged = copy.deepcopy(self.holdout); damaged['addition'][0]['operands_cents'] = self.splits['train'][0]['operands_cents']
        with self.assertRaisesRegex(ValueError, 'overlaps'): source.validate_splits(self.splits, damaged)

    def test_declared_source_config_is_legal_and_exact_budget(self):
        core = import_file('source_test_experiment', source.ROOT / 'src/rlvr_recovery/experiment.py')
        cfg = source.make_config('data', 'protocol', 'adapter', 'design'); core.validate_config(cfg)
        total = 5+60+sum(len(core.branch_schedule(b, 5, 60, 0)) for b in cfg['branches'])
        self.assertEqual(total*len(source.SEEDS), 375); self.assertEqual(total*len(source.SEEDS)*64, 24000)
        self.assertEqual(cfg['model_id'], source.MODEL); self.assertEqual(cfg['seeds'], [21173,21271,21379])

    def test_later_informative_qualification_batch_is_accepted(self):
        q, manifest = self.qual_fixture(batches=4)
        self.assertEqual(source.check_qualification(q)['responses'], 256)

    def test_failed_wrong_model_or_incomplete_state_qualification_refuses(self):
        q, valid = self.qual_fixture()
        for change in ({'passed': False}, {'model': {'model_id': 'Qwen/Qwen2.5-0.5B-Instruct'}}, {'before_state_sha256': {'adapters': 'a'*64}}):
            self.reseal_qual(q, {**valid, **change})
            with self.assertRaises(ValueError): source.check_qualification(q)

    def test_bad_qualification_order_and_fabricated_information_refuse(self):
        q, valid = self.qual_fixture()
        changed = copy.deepcopy(valid); changed['generation_batches'][0]['batch'] = 1
        self.reseal_qual(q, changed)
        with self.assertRaisesRegex(ValueError, 'fixed development order'): source.check_qualification(q)
        self.reseal_qual(q, valid)
        rows = [json.loads(s) for s in (q / 'responses.jsonl').read_text().splitlines()]
        for row in rows:
            row.update(text='invalid', **independent_score('invalid', row['gold'], False), assigned_reward=0)
        (q / 'responses.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows)); self.reseal_qual(q, valid)
        with self.assertRaisesRegex(ValueError, 'information claim'): source.check_qualification(q)

    def test_qualification_stale_or_incomplete_inventory_refuses(self):
        q, valid = self.qual_fixture()
        (q / 'after.pt').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'evidence changed'): source.check_qualification(q)
        self.reseal_qual(q, valid)
        hashes = source.read(q / 'checksums.json'); del hashes['after.pt']; source.write(q / 'checksums.json', hashes)
        with self.assertRaisesRegex(ValueError, 'inventory is incomplete'): source.check_qualification(q)

    def snapshot_fixture(self):
        prepared = self.root / 'prepared'; prepared.mkdir()
        shutil.copyfile(source.ROOT / 'scripts/snapshot_committed_run.py', prepared / 'snapshot_committed_run.py')
        run = self.root / 'work/runs/unit-test'; run.mkdir(parents=True)
        config = source.make_config('unit-test', 'unit-test', 'unit-test', 'unit-test')
        checked = {'freeze_sha256': 'f'*64, 'config': config}
        source.write(run / 'config.json', config); source.write(run / 'splits.json', {'unit_test_only': True})
        (run / 'resume_state_0.pt').write_bytes(b'UNIT TEST STATE ONLY')
        config_sha = hashlib.sha256(source.canonical(config).encode()).hexdigest()
        manifest = {'status': 'running', 'config_sha256': config_sha, 'source_hashes': {'unit_test': 'a'*64}, 'split_sha256': source.sha(run / 'splits.json')}
        source.write(run / 'manifest.json', manifest)
        payload = {'version': 1, 'sequence': 0, 'manifest': manifest, 'config_sha256': config_sha, 'source_hashes': manifest['source_hashes'],
                   'checkpoint': {'relative_path': 'resume_state_0.pt', 'sha256': source.sha(run / 'resume_state_0.pt')},
                   'scientific_checkpoints': {}, 'logs': {}, 'json_artifacts': {}, 'progress': {'unit_test': True}}
        source.write(run / 'resume.json', payload)
        backups = self.root / 'backups'; backups.mkdir()
        return prepared, run, backups, checked

    def test_committed_backup_restores_exact_bytes_and_rejects_corruption(self):
        prepared, run, backups, checked = self.snapshot_fixture()
        receipt = launcher.backup_run(prepared, run, backups, checked)
        target = launcher.restore(backups, self.root / 'fresh_work', checked)
        self.assertEqual(source.sha(target / 'resume_state_0.pt'), source.sha(run / 'resume_state_0.pt'))
        snapshot, _ = launcher.latest_backup(backups, checked)
        (snapshot / 'resume_state_0.pt').write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError, 'Stale/corrupted'): launcher.latest_backup(backups, checked)

    def test_stale_pointer_and_foreign_preparation_refuse(self):
        prepared, run, backups, checked = self.snapshot_fixture(); launcher.backup_run(prepared, run, backups, checked)
        with self.assertRaisesRegex(ValueError, 'different source preparation'):
            launcher.latest_backup(backups, {**checked, 'freeze_sha256': '0'*64})
        pointer = source.read(backups / 'LATEST.json'); pointer['receipt_sha256'] = '0'*64; source.write(backups / 'LATEST.json', pointer)
        with self.assertRaisesRegex(ValueError, 'pointer'): launcher.latest_backup(backups, checked)

    def test_failure_evidence_never_replaces_resume_pointer(self):
        prepared, run, backups, checked = self.snapshot_fixture(); launcher.backup_run(prepared, run, backups, checked)
        previous = (backups / 'LATEST.json').read_bytes(); (run / 'traceback.txt').write_text('unit-test failure')
        saved = launcher.preserve_failure(run, run.parent.parent, backups, checked, 'test failure')
        self.assertEqual(previous, (backups / 'LATEST.json').read_bytes())
        self.assertEqual((saved / 'stopped_run/traceback.txt').read_text(), 'unit-test failure')
        self.assertEqual(source.read(saved / 'FAILURE_EVIDENCE.json')['status'], 'preserved_stopped_attempt_not_resumable')

    def test_repository_outputs_and_unsafe_paths_refuse(self):
        with self.assertRaisesRegex(ValueError, 'outside'): source.private_path(source.ROOT / 'results/new_source')
        with self.assertRaises(ValueError): source.safe_child(self.root, '../outside')
        (self.root / 'link').symlink_to('/tmp')
        with self.assertRaises(ValueError): source.safe_child(self.root, 'link/file')
        self.assertEqual(source.private_path(self.root / 'portable_output', repository='/'), self.root / 'portable_output')


if __name__ == '__main__': unittest.main()
