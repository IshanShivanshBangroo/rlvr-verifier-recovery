"""Private prospective 1.5B source collection. Importing performs no model call."""
from __future__ import annotations
import argparse, copy, hashlib, json, os, re, shutil, sys, tempfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
REVISION = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
SEEDS = [21173, 21271, 21379]
ORIGINAL_SPLITS_SHA = 'f7fa024e7a6d5a8bf977fef1be5cdccd0545dd8f371ab71a7460653bb120174a'
ORIGINAL_ARCHIVE_SHA = '482959920b08fd17b947afdd0f047f620ff0f7706c43d2e0afd6478074582807'
HOLDOUT_REL = 'studies/state_repair_extension_20261201/prepared_v2/holdout.json'
NUMERICAL = dict(model_id=MODEL, revision=REVISION, device='cuda', dtype='float32',
                 lora_rank=8, prompt_style='fewshot', prompts_per_step=8, group_size=8,
                 max_new_tokens=32, generation_batch_size=4, eval_generation_batch_size=16,
                 update_microbatch_size=1, learning_rate=0.0001, max_grad_norm=1.0)
SOURCE_FILES = ('source_collection.py', 'audit_source.py', 'launch_source.py')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def canonical(value): return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
def read(path): return json.loads(Path(path).read_text())
def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(value, f, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def private_path(path, repository=ROOT):
    path, repository = Path(path).expanduser().resolve(), Path(repository).resolve()
    # A frozen copy runs outside the checkout. Its ancestors are not repositories.
    # Detect actual checkouts both from the original script and the chosen path.
    repositories = [p for p in (repository, *path.parents)
                    if (p / 'src/rlvr_recovery').is_dir() and (p / 'pyproject.toml').is_file()]
    if any(path == p or p in path.parents for p in repositories):
        raise ValueError('Prepared data, runs and backups must be outside the source repository')
    return path


def safe_child(root, name):
    root = Path(root).resolve(); relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts or relative.as_posix() != name:
        raise ValueError('Unsafe evidence path')
    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink(): raise ValueError('Evidence must not use symbolic links')
    if root not in current.resolve().parents: raise ValueError('Evidence leaves its root')
    return current


def pairs(rows):
    return {tuple(sorted(row['operands_cents'])) for row in rows}


def validate_splits(original, holdout):
    train, dev = original.get('train', []), original.get('dev', [])
    if len(train) != 512 or len(dev) != 32:
        raise ValueError('Expected original training512 and development32')
    for rows, split in ((train, 'train'), (dev, 'dev')):
        if len({r['task_id'] for r in rows}) != len(rows) or len(pairs(rows)) != len(rows):
            raise ValueError('Duplicate source task identity')
        if any(r['split'] != split or r['task'] != 'decimal_addition' for r in rows):
            raise ValueError('Source pool identity differs')
    if pairs(train) & pairs(dev): raise ValueError('Training and monitoring overlap')
    if set(holdout) != {'addition', 'subtraction'} or any(len(v) != 512 for v in holdout.values()):
        raise ValueError('Expected the unchanged512+512 component holdout')
    final_pairs = pairs(holdout['addition'] + holdout['subtraction'])
    if len(final_pairs) != 1024 or final_pairs & pairs(train + dev):
        raise ValueError('Source training/monitoring overlaps the repair holdout')
    # The legacy runner calls these monitoring records "test". They are the old
    # development pool, never the component endpoint. This adaptation is explicit.
    return {'train': copy.deepcopy(train), 'dev': copy.deepcopy(dev), 'screen': [],
            'test': copy.deepcopy(dev), 'neighbor': []}


def check_qualification(directory, qualification_code=ROOT / 'studies/model_scale_replication_1p5b/qualification'):
    directory, qualification_code = Path(directory).resolve(), Path(qualification_code).resolve()
    receipt = read(directory / 'manifest.json'); config = receipt.get('config', {})
    if (receipt.get('status') != 'completed' or receipt.get('passed') is not True or
            receipt.get('stage') != 'development_gpu_qualification' or
            receipt.get('scientific_evidence') is not False or
            receipt.get('checkpoint_restore_exact') is not True or
            receipt.get('update', {}).get('optimizer_updated') is not True):
        raise ValueError('A completed, passed1.5B disposable-update qualification is required')
    for name, expected in NUMERICAL.items():
        if config.get(name) != expected: raise ValueError('Qualification setting differs: ' + name)
    if config.get('seed') in SEEDS: raise ValueError('Qualification seed overlaps scientific sources')
    batches = receipt.get('generation_batches', [])
    if (not 1 <= len(batches) <= 4 or receipt.get('responses') != 64 * len(batches)
            or receipt.get('evaluation_responses') != 16 or receipt.get('update_batch') != len(batches)-1
            or receipt.get('update', {}).get('rollouts') != 64):
        raise ValueError('Qualification response coverage differs')
    for i, batch in enumerate(batches):
        if (batch.get('batch') != i or batch.get('responses') != 64
                or batch.get('task_ids') != [f'dev-{j:05d}' for j in range(i*8, i*8+8)]
                or batch.get('informative') is not (i == len(batches)-1)):
            raise ValueError('Qualification must use the first informative batch in the fixed development order')
    if (receipt.get('model', {}).get('model_id') != MODEL or
            receipt.get('model', {}).get('revision') != REVISION or
            receipt.get('model', {}).get('dtype') != 'float32'):
        raise ValueError('Qualification model identity differs')
    for key, filename in [('config_sha256', 'config.json'), ('runner_sha256', 'run_qualification.py')]:
        if receipt.get(key) != sha(qualification_code / filename):
            raise ValueError('Qualification code/config is not the reviewed current version')
        if sha(directory / 'source' / filename) != receipt[key]:
            raise ValueError('Qualification captured source changed')
    if read(directory / 'source/config.json') != config:
        raise ValueError('Qualification captured configuration differs')
    checksums = read(directory / 'checksums.json')
    if checksums.get('manifest.json') != sha(directory / 'manifest.json'):
        raise ValueError('Qualification receipt is not in its recorded inventory')
    for name, digest in checksums.items():
        if sha(safe_child(directory, name)) != digest: raise ValueError('Qualification evidence changed: ' + name)
    actual_inventory = {str(p.relative_to(directory)) for p in directory.rglob('*')
                        if p.is_file() and p.name != 'checksums.json'}
    if set(checksums) != actual_inventory: raise ValueError('Qualification evidence inventory is incomplete')
    if ORIGINAL_SPLITS_SHA not in receipt.get('input_sha256', {}).values():
        raise ValueError('Qualification must use the original development pool')
    if (receipt.get('original_archive_verified') is not True
            or receipt.get('original_archive_sha256') != ORIGINAL_ARCHIVE_SHA
            or receipt.get('development_holdout_operand_overlap') != 0
            or receipt.get('development_tasks_sha256') != config.get('development_tasks_sha256')):
        raise ValueError('Qualification private-input provenance differs')
    expected_inputs = {config['tasks_path']: config['tasks_sha256'],
                       config['holdout_identity_path']: config['holdout_identity_sha256'],
                       config['runtime_reference_path']: config['runtime_reference_sha256'],
                       **{'src/rlvr_recovery/' + name: digest for name, digest in config['core_sha256'].items()}}
    if receipt['input_sha256'] != expected_inputs: raise ValueError('Qualification input inventory differs')
    for name, digest in expected_inputs.items():
        if name in (config['tasks_path'], config['holdout_identity_path']): continue
        if sha(safe_child(directory / 'source', name)) != digest: raise ValueError('Qualification captured input differs: ' + name)
    dev_path = directory / 'source/development_tasks.json'
    if sha(dev_path) != config['development_tasks_sha256']: raise ValueError('Qualification development task snapshot differs')
    # Independently count and rescore the actual qualification responses. This is
    # a feasibility gate, not a scientific outcome or source checkpoint.
    from audit_source import check_task, rows
    dev = read(dev_path); raw = list(rows(directory / 'responses.jsonl'))
    if len(raw) != receipt['responses']: raise ValueError('Qualification raw response coverage differs')
    for i, batch in enumerate(batches):
        group = [r for r in raw if r.get('qualification_batch') == i]
        if len(group) != 64 or {(r['prompt_index'], r['sample_index']) for r in group} != {(p, s) for p in range(8) for s in range(8)}:
            raise ValueError('Qualification indexed responses differ')
        for row in group:
            scored = check_task(row, dev[i*8 + row['prompt_index']])
            if row['assigned_reward'] != int(scored['strict_correct']): raise ValueError('Qualification must use exact reward')
        mixed = any(len({r['assigned_reward'] for r in group if r['prompt_index'] == p}) > 1 for p in range(8))
        if mixed != batch['informative']: raise ValueError('Qualification information claim differs from its raw responses')
    evaluation = list(rows(directory / 'evaluations.jsonl'))
    if len(evaluation) != 16 or {(r['prompt_index'], r['sample_index']) for r in evaluation} != {(p, 0) for p in range(16)}:
        raise ValueError('Qualification greedy evaluation coverage differs')
    for row in evaluation: check_task(row, dev[row['prompt_index']])
    for key, name in (('checkpoint_before', 'before.pt'), ('checkpoint_after', 'after.pt')):
        if sha(directory / name) != receipt[key]['sha256']: raise ValueError('Qualification checkpoint bytes differ')
    for field in ('before_state_sha256', 'after_state_sha256'):
        value = receipt.get(field)
        if (not isinstance(value, dict) or set(value) != {'adapters', 'buffers', 'optimizer', 'scheduler', 'rng'}
                or any(re.fullmatch('[0-9a-f]{64}', str(x)) is None for x in value.values())):
            raise ValueError('Qualification state restoration evidence is incomplete')
    if receipt['before_state_sha256']['adapters'] == receipt['after_state_sha256']['adapters']:
        raise ValueError('Qualification did not change the trainable adapter bytes')
    return receipt


def check_design(design, source_data, holdout, protocol):
    design = Path(design).resolve(); frozen = read(design / 'FREEZE.json')
    if (frozen.get('stage') != 'pre_source_design' or frozen.get('model_id') != MODEL
            or frozen.get('revision') != REVISION or frozen.get('scientific_model_calls_before_design_freeze') != 0):
        raise ValueError('A pre-source1.5B repair design freeze is required')
    for name, digest in frozen['files'].items():
        if sha(safe_child(design, name)) != digest: raise ValueError('Repair design changed: ' + name)
    actual = {str(p.relative_to(design)): sha(p) for p in sorted(design.rglob('*'))
              if p.is_file() and p.name != 'FREEZE.json' and '__pycache__' not in p.parts}
    if actual != frozen['files']: raise ValueError('Repair design inventory differs')
    config = read(design / 'design_config.json')
    if config.get('seeds') != SEEDS or config.get('model_id') != MODEL or config.get('revision') != REVISION:
        raise ValueError('Repair design scientific identity differs')
    expected = make_config('', '', '', '')
    if any(expected.get(k) != v for k, v in config['source_expected'].items()):
        raise ValueError('Repair design expects a different source configuration')
    if read(design / 'source_prompt_inventory.json') != {k: source_data[k] for k in ('train', 'dev')}:
        raise ValueError('Repair design source pools differ')
    if read(design / 'holdout.json') != read(holdout) or sha(design / 'source_bundle/study_protocol.md') != sha(protocol):
        raise ValueError('Repair design endpoint/protocol differs')
    return sha(design / 'FREEZE.json')


def make_config(splits_sha, protocol_sha, adapter_sha, design_sha):
    config = {k: v for k, v in NUMERICAL.items() if k != 'dtype'}
    config.update(seeds=SEEDS, stage='development', clean_steps=5, fault_steps=60, recovery_steps=0,
                  branches=['clean', 'never_fixed'], compact_checkpoints=True, checkpoint_every=60,
                  resume_every=5, eval_every=60, eval_max_new_tokens=32, eval_limit=None,
                  screen_samples=0, screen_threshold=0,
                  data={'supplied_splits_sha256': splits_sha},
                  purpose='prospective_exploratory_source_collection',
                  monitoring_scope='original_dev32_only; no component endpoint scoring',
                  source_protocol_sha256=protocol_sha, supplied_splits_adapter_sha256=adapter_sha,
                  repair_design_freeze_sha256=design_sha,
                  expected_training_rounds=375, expected_training_responses=24000,
                  expected_monitoring_responses=576)
    return config


def prepare(splits, holdout, qualification, protocol, repair_design, out):
    out = private_path(out)
    if out.exists(): raise FileExistsError('Use a new preparation directory; do not overwrite a freeze')
    splits, holdout, protocol = map(lambda p: Path(p).resolve(), (splits, holdout, protocol))
    if sha(splits) != ORIGINAL_SPLITS_SHA: raise ValueError('Original split identity differs')
    if sha(holdout) != sha(ROOT / HOLDOUT_REL): raise ValueError('The unchanged component-v2 holdout is required')
    if not protocol.is_file(): raise ValueError('Reviewed source protocol is required')
    q = check_qualification(qualification)
    supplied = validate_splits(read(splits), read(holdout))
    design_sha = check_design(repair_design, supplied, holdout, protocol)
    actual_core = {p.name: sha(p) for p in (ROOT / 'src/rlvr_recovery').glob('*.py')}
    if q['config']['core_sha256'] != actual_core: raise ValueError('Qualified core is different')
    design_core = {p.name: sha(p) for p in (Path(repair_design) / 'core_bundle/src/rlvr_recovery').glob('*.py')}
    if design_core != actual_core: raise ValueError('Repair design numerical core differs from qualification')
    os.umask(0o077); out.mkdir(parents=True)
    write(out / 'source_splits.json', supplied)
    shutil.copyfile(holdout, out / 'component_holdout.json')
    shutil.copyfile(protocol, out / 'protocol.md')
    shutil.copytree(ROOT / 'src/rlvr_recovery', out / 'core/src/rlvr_recovery', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    # Qualification checksums include every recorded file, including imported
    # bytecode. Preserve that evidence tree exactly; it is not executed here.
    shutil.copytree(Path(qualification), out / 'qualification')
    shutil.copytree(Path(repair_design), out / 'repair_design', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in SOURCE_FILES: shutil.copyfile(HERE / name, out / name)
    shutil.copyfile(ROOT / 'scripts/snapshot_committed_run.py', out / 'snapshot_committed_run.py')
    config = make_config(sha(out / 'source_splits.json'), sha(out / 'protocol.md'), sha(out / 'source_collection.py'), design_sha)
    write(out / 'config.json', config)
    frozen = {'schema_version': 1, 'study': 'model_scale_replication_1p5b_source_collection',
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'scientific_model_calls_before_freeze': 0, 'qualification_only_before_freeze': True,
              'original_splits_sha256': ORIGINAL_SPLITS_SHA,
              'component_holdout_sha256': sha(holdout),
              'qualification_receipt_sha256': sha(out / 'qualification/manifest.json'),
              'repair_design_freeze_sha256': design_sha,
              'core_source_hashes': actual_core,
              'runtime': q['runtime'],
              'files': {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob('*')) if p.is_file()}}
    write(out / 'FREEZE.json', frozen)
    return check(out)


def check(prepared):
    prepared = Path(prepared).resolve(); frozen = read(prepared / 'FREEZE.json')
    for name, digest in frozen['files'].items():
        if sha(safe_child(prepared, name)) != digest: raise ValueError('Frozen source input changed: ' + name)
    if sha(__file__) != frozen['files']['source_collection.py']:
        raise ValueError('Active source wrapper differs from preparation')
    config = read(prepared / 'config.json')
    expected = make_config(sha(prepared / 'source_splits.json'), sha(prepared / 'protocol.md'), sha(prepared / 'source_collection.py'),
                           frozen['repair_design_freeze_sha256'])
    if config != expected: raise ValueError('Source collection configuration differs')
    q = read(prepared / 'qualification/manifest.json')
    if (sha(prepared / 'qualification/manifest.json') != frozen['qualification_receipt_sha256'] or
            q.get('status') != 'completed' or q.get('passed') is not True or q.get('runtime') != frozen['runtime']):
        raise ValueError('Frozen qualification differs')
    data = read(prepared / 'source_splits.json')
    if data != validate_splits(data, read(prepared / 'component_holdout.json')):
        raise ValueError('Frozen supplied splits are not the declared source/monitoring pools')
    if check_design(prepared / 'repair_design', data, prepared / 'component_holdout.json', prepared / 'protocol.md') != frozen['repair_design_freeze_sha256']:
        raise ValueError('Repair design binding differs')
    return {'status': 'verified_preparation', 'config': config, 'freeze_sha256': sha(prepared / 'FREEZE.json'),
            'qualification_receipt_sha256': frozen['qualification_receipt_sha256'],
            'repair_design_freeze_sha256': frozen['repair_design_freeze_sha256'], 'core_source_hashes': frozen['core_source_hashes']}


def supplied_splits(prepared, arguments):
    config = read(Path(prepared) / 'config.json')
    if arguments != config['data']: raise ValueError('Data adapter arguments differ')
    path = Path(prepared) / 'source_splits.json'
    if sha(path) != arguments['supplied_splits_sha256']: raise ValueError('Supplied source splits changed')
    return read(path)


def finalize_identity(prepared, run):
    """Complete metadata after a crash without making or repeating model calls."""
    prepared, run = Path(prepared).resolve(), private_path(run)
    checked = check(prepared); manifest = read(run / 'manifest.json')
    if (manifest.get('status') != 'completed' or read(run / 'config.json') != checked['config']
            or manifest.get('source_hashes') != checked['core_source_hashes']):
        raise ValueError('Only the matching completed collection can be finalized')
    identity = {
        'purpose': 'prospective_exploratory_source_collection', 'prepared_freeze_sha256': checked['freeze_sha256'],
        'qualification_receipt_sha256': checked['qualification_receipt_sha256'],
        'repair_design_freeze_sha256': checked['repair_design_freeze_sha256'],
        'source_wrapper_sha256': sha(prepared / 'source_collection.py'),
        'monitoring_only': True, 'main_holdout_responses': 0,
        'new_history_semantics': 'fresh seeded model initialization; no prior checkpoint imported'}
    path = run / 'source_collection_identity.json'
    if path.exists() and read(path) != identity: raise ValueError('Existing collection identity differs')
    if not path.exists(): write(path, identity)


def run(prepared, work_root, resume=None):
    prepared = Path(prepared).resolve(); checked = check(prepared); frozen = read(prepared / 'FREEZE.json')
    os.umask(0o077); work_root = private_path(work_root); work_root.mkdir(parents=True, exist_ok=True)
    if resume is not None: resume = private_path(resume)
    # Numerical code is the qualified, hash-bound snapshot. Only data provision is
    # explicitly adapted; no existing checkpoint is loaded into a fresh history.
    sys.path.insert(0, str(prepared / 'core/src'))
    import torch
    from rlvr_recovery import data, experiment
    current = experiment._runtime(); required = frozen['runtime']
    for field in ('python', 'packages'):
        if current[field] != required[field]: raise RuntimeError('Qualified runtime differs: ' + field)
    if (not current['cuda_available'] or current['cuda_device_count'] != 1 or
            current['gpu_name'] != required['gpu'] or torch.version.cuda != required['cuda']):
        raise RuntimeError('Qualified CUDA/GPU runtime differs')
    torch.set_num_threads(read(prepared / 'qualification/manifest.json')['config']['threads'])
    original_builder = data.build_splits
    data.build_splits = lambda **kwargs: supplied_splits(prepared, kwargs)
    try:
        result = experiment.run_experiment(checked['config'], work_root / 'runs', resume_dir=resume)
    finally:
        data.build_splits = original_builder
    finalize_identity(prepared, result)
    return {'status': 'source_training_completed_pending_independent_audit', 'run': str(result)}


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='mode', required=True)
    x = sub.add_parser('prepare')
    for name in ('splits', 'holdout', 'qualification', 'protocol', 'repair-design', 'out'): x.add_argument('--' + name, required=True)
    x = sub.add_parser('check'); x.add_argument('--prepared', required=True)
    x = sub.add_parser('run'); x.add_argument('--prepared', required=True); x.add_argument('--work-root', required=True); x.add_argument('--resume')
    a = p.parse_args()
    if a.mode == 'prepare': result = prepare(a.splits, a.holdout, a.qualification, a.protocol, a.repair_design, a.out)
    elif a.mode == 'check': result = check(a.prepared)
    else: result = run(a.prepared, a.work_root, a.resume)
    print(json.dumps(result, indent=2))

if __name__ == '__main__': main()
