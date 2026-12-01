"""Freeze a separate late-repair study without importing model libraries."""
from __future__ import annotations
import argparse, hashlib, json, random, re, zipfile, shutil
from datetime import datetime, timezone
from pathlib import Path

SEEDS = [1173, 1271, 1379]
BRANCHES = ['clean', 'never_fixed', 'continue', 'rollback']
SOURCE_ARCHIVE_SHA256 = '482959920b08fd17b947afdd0f047f620ff0f7706c43d2e0afd6478074582807'
SOURCE_RUN_ID = '20261130T053915Z-research-4cdace5f'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def rows_from(value):
    if isinstance(value, dict):
        if 'operands_cents' in value:
            yield value
        else:
            for child in value.values():
                yield from rows_from(child)
    elif isinstance(value, list):
        for child in value:
            yield from rows_from(child)


def load_rows(path):
    text = Path(path).read_text()
    if Path(path).suffix == '.jsonl':
        for line in text.splitlines():
            if line.strip():
                yield from rows_from(json.loads(line))
    else:
        yield from rows_from(json.loads(text))


def excluded_pairs(exclusion_paths):
    used = {(120, 235), (275, 640)}
    for path in exclusion_paths:
        for row in load_rows(path):
            pair = row['operands_cents']
            if len(pair) != 2 or any(type(x) is not int for x in pair):
                raise ValueError(f'Invalid operand pair in {path}')
            used.add(tuple(sorted(pair)))
    return used


def make_holdout(exclusion_paths, seed=951203, n=2048):
    used = excluded_pairs(exclusion_paths)
    excluded_n = len(used)
    rng = random.Random(seed)
    result = {}
    for name, op in [('addition', '+'), ('subtraction', '-')]:
        records = []
        while len(records) < n:
            a, b = rng.randint(100, 9999), rng.randint(100, 9999)
            key = tuple(sorted((a, b)))
            if key in used:
                continue
            used.add(key)
            cents = a + b if op == '+' else a - b
            def decimal(c):
                return ('-' if c < 0 else '') + f'{abs(c)//100}.{abs(c)%100:02d}'
            records.append({'task_id': f'late_{name}-{len(records):05d}',
                            'task': f'decimal_{name}', 'split': f'late_{name}',
                            'operands_cents': [a, b], 'gold': decimal(cents),
                            'prompt': f'Calculate {decimal(a)} {op} {decimal(b)}.'})
        result[name] = records
    return result, excluded_n


def prepare(source_run, source_code, archive, out, exclusions=(), eval_batch=16,
            test_n=2048, split_seed=951203, protocol_path=None, preflight_receipt=None):
    source_run, source_code, archive, out = map(lambda p: Path(p).resolve(),
                                               (source_run, source_code, archive, out))
    if out.exists():
        raise ValueError('Preparation output already exists; choose a new directory')
    if out == source_run or source_run in out.parents or out in source_run.parents:
        raise ValueError('Preparation and original run paths must be disjoint')
    if sha(archive) != SOURCE_ARCHIVE_SHA256:
        raise ValueError('Original raw archive SHA-256 differs')
    manifest = json.loads((source_run/'manifest.json').read_text())
    config = json.loads((source_run/'config.json').read_text())
    if manifest.get('status') != 'completed' or config.get('seeds') != SEEDS:
        raise ValueError('Require the completed original three-seed run')
    if config['model_id'] != 'Qwen/Qwen2.5-0.5B-Instruct' or config['revision'] != '7ae557604adf67be50417f59c2c2f167def9a775':
        raise ValueError('Original model identity differs')
    if eval_batch not in [16, 64]:
        raise ValueError('Declared evaluation batch must be16 or64')
    preflight = None
    if preflight_receipt:
        preflight = json.loads(Path(preflight_receipt).read_text())
        if preflight.get('selected_eval_batch_size') != eval_batch or preflight.get('new_policy_updates') != 0:
            raise ValueError('Preflight receipt disagrees with declared evaluation batch or used policy updates')
        if preflight.get('status') not in ['passed', 'fallback_to_16']:
            raise ValueError('Preflight receipt does not establish a declared batch')
    elif eval_batch == 64:
        raise ValueError('Batch64 requires a retained pre-holdout compatibility receipt')
    exclusions = [source_run/'splits.json'] + [Path(p).resolve() for p in exclusions]
    if len(exclusions) < 2:
        raise ValueError('Supply earlier development/calibration split files in --exclude-splits')
    # Preserve original core source; the runner is an additional orchestrator.
    source_hashes = {p.name: sha(p) for p in (source_code/'src/rlvr_recovery').glob('*.py')}
    original_hashes = manifest.get('source_hashes', {})
    if not original_hashes or source_hashes != original_hashes:
        raise ValueError('Core source hashes differ from completed run')
    paths = ['config.json', 'splits.json', 'manifest.json', 'checksums.json']
    lineage = {}
    for seed in SEEDS:
        sd = f'seed_{seed}/checkpoints'
        paths.append(f'{sd}/index.json')
        for branch, relative in [('clean', 'clean/final.pt'), ('never_fixed', 'never_fixed/final.pt'),
                                 ('continue', 'never_fixed/final.pt'), ('rollback', 'pre_fault.pt')]:
            name = f'{sd}/{relative}'
            sidecar = Path(name).with_suffix('.json').as_posix()
            info = json.loads((source_run/sidecar).read_text())
            digest = sha(source_run/name)
            if digest != info['sha256']:
                raise ValueError(f'Checkpoint digest mismatch: {name}')
            paths.extend([name, sidecar])
            lineage[f'{seed}/{branch}'] = {'path': name, 'sha256': digest,
                'original_external_round': 5 if branch == 'rollback' else 65,
                'reward_mode': 'systematic' if branch == 'never_fixed' else 'clean'}
    # Bind the extracted inputs to the independently identified immutable archive.
    with zipfile.ZipFile(archive) as original:
        names = original.namelist()
        for relative in sorted(set(paths)):
            matches = [name for name in names if name == relative or name.endswith('/' + relative)]
            # Several run exports may use the same basename; identify this exact run.
            if len(matches) > 1:
                matches = [name for name in matches if name == SOURCE_RUN_ID + '/' + relative or name.endswith('/' + SOURCE_RUN_ID + '/' + relative)]
            if len(matches) != 1:
                raise ValueError(f'Cannot uniquely resolve archive input: {relative}')
            if hashlib.sha256(original.read(matches[0])).hexdigest() != sha(source_run/relative):
                raise ValueError(f'Extracted input differs from original archive: {relative}')
    holdout, prior_n = make_holdout(exclusions, seed=split_seed, n=test_n)
    out.mkdir(parents=True)
    write_json(out/'holdout.json', holdout)
    write_json(out/'excluded_operand_pairs.json',
               [{'operands_cents': list(pair)} for pair in sorted(excluded_pairs(exclusions))])
    code_bundle = out/'source_bundle';code_bundle.mkdir()
    code_paths = sorted(Path(__file__).parent.glob('*.py'))
    if protocol_path:code_paths.append(Path(protocol_path))
    for path in code_paths:shutil.copyfile(path,code_bundle/path.name)
    if preflight_receipt:shutil.copyfile(preflight_receipt,out/'preflight_before_freeze.json')
    write_json(out/'study_config.json', {'study': 'late_repair_followup_20261201',
        'design_status': 'prospectively_frozen_followup_after_observed_original_results',
        'source_run_id': SOURCE_RUN_ID, 'seeds': SEEDS, 'branches': BRANCHES,
        'rounds': 30, 'evaluation_rounds_addition': [0,10,20,30],
        'evaluation_rounds_subtraction': [0,30], 'heldout_per_task': test_n,
        'holdout_seed': split_seed, 'eval_generation_batch_size': eval_batch,
        'original_training_config': config, 'source_lineage': lineage,
        'source_archive_sha256': SOURCE_ARCHIVE_SHA256,
        'primary': 'rollback_minus_continue_strict_addition_at_followup_round_30',
        'bootstrap_resamples': 19999, 'bootstrap_seed': 2026120101,
        'subtraction_bootstrap_seed': 2026120102,
        'discovery_deficit_pp': 5.0,
        'scope': 'Conditional follow-up of the same three trained trajectories, not fresh training-seed replication'})
    frozen = {'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_archive_sha256': SOURCE_ARCHIVE_SHA256,
        'source_files': {p: {'sha256': sha(source_run/p), 'bytes': (source_run/p).stat().st_size} for p in sorted(set(paths))},
        'core_source_hashes': source_hashes,
        'excluded_files': [{'path': str(p), 'sha256': sha(p)} for p in exclusions],
        'excluded_operand_pairs': prior_n,
        'holdout_sha256': sha(out/'holdout.json'), 'config_sha256': sha(out/'study_config.json'),
        'protocol_sha256': sha(protocol_path) if protocol_path else None,
        'preparation_source_sha256': sha(__file__),
        'followup_source_hashes': {p.name:sha(p) for p in code_paths},
        'excluded_pairs_sha256': sha(out/'excluded_operand_pairs.json'),
        'preflight_sha256': sha(out/'preflight_before_freeze.json') if preflight_receipt else None,
        'new_holdout_calls_before_freeze': 0}
    write_json(out/'FREEZE.json', frozen)
    return frozen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-run', required=True); ap.add_argument('--source-code', required=True)
    ap.add_argument('--source-archive', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--exclude-splits', nargs='+', required=True)
    ap.add_argument('--eval-batch', type=int, choices=[16,64], default=16)
    ap.add_argument('--protocol', required=True)
    ap.add_argument('--preflight-receipt')
    args = ap.parse_args()
    result = prepare(args.source_run, args.source_code, args.source_archive, args.out,
                     args.exclude_splits, eval_batch=args.eval_batch, protocol_path=args.protocol,
                     preflight_receipt=args.preflight_receipt)
    print(json.dumps({'status':'prepared','holdout_sha256':result['holdout_sha256'],
                      'excluded_operand_pairs':result['excluded_operand_pairs']}))
if __name__ == '__main__':
    main()
