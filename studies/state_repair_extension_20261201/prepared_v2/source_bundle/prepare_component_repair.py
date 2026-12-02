"""Prepare a prospective optimizer-state intervention without model calls."""
from __future__ import annotations
import argparse, hashlib, json, random, shutil
from datetime import datetime, timezone
from pathlib import Path

SEEDS = [1173, 1271, 1379]
ARMS = {
    'faulty_keep': {'source': 'never_fixed/final.pt', 'optimizer': 'keep', 'source_round': 65},
    'faulty_reset': {'source': 'never_fixed/final.pt', 'optimizer': 'reset', 'source_round': 65},
    'clean_keep': {'source': 'clean/final.pt', 'optimizer': 'keep', 'source_round': 65},
    'clean_reset': {'source': 'clean/final.pt', 'optimizer': 'reset', 'source_round': 65},
    'rewind_reset': {'source': 'pre_fault.pt', 'optimizer': 'reset', 'source_round': 5},
}
MASTER_SEED = 2026120200
HOLDOUT_SEED = 2026120203

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()

def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')

def read_json(path): return json.loads(Path(path).read_text())

def derived_seed(history, domain, round_index=0):
    value = f'{MASTER_SEED}|{history}|{domain}|{round_index}'.encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], 'big')

def pairs(value):
    if isinstance(value, dict):
        if 'operands_cents' in value:
            p = value['operands_cents']
            if len(p) != 2 or any(type(x) is not int for x in p): raise ValueError('Bad operand pair')
            yield tuple(sorted(p))
        else:
            for item in value.values(): yield from pairs(item)
    elif isinstance(value, list):
        for item in value: yield from pairs(item)

def make_holdout(used, n=512):
    used = set(used); rng = random.Random(HOLDOUT_SEED); result = {}
    def dec(x): return ('-' if x < 0 else '') + f'{abs(x)//100}.{abs(x)%100:02d}'
    for task, op in [('addition', '+'), ('subtraction', '-')]:
        rows = []
        while len(rows) < n:
            a, b = rng.randint(100, 9999), rng.randint(100, 9999)
            key = tuple(sorted((a, b)))
            if key in used: continue
            used.add(key); gold = a + b if op == '+' else a - b
            identity = f'component_{task}-{len(rows):05d}'
            rows.append({'id': identity, 'task_id': identity, 'task': f'decimal_{task}',
                         'split': f'component_{task}', 'operands_cents': [a,b],
                         'gold': dec(gold), 'prompt': f'Calculate {dec(a)} {op} {dec(b)}.'})
        result[task] = rows
    return result

def prepare(source_run, late_run, core, out):
    source_run, late_run, core, out = map(lambda x: Path(x).resolve(), (source_run, late_run, core, out))
    if out.exists(): raise ValueError('Use a new preparation directory; never overwrite a freeze')
    if any(out == p or p in out.parents or out in p.parents for p in [source_run, late_run, core]):
        raise ValueError('Preparation must be separate from inputs')
    oldfreeze = read_json(late_run/'FREEZE.json'); base = read_json(source_run/'config.json')
    if base['seeds'] != SEEDS or base['clean_steps'] != 5 or base['fault_steps'] != 30 or base['recovery_steps'] != 30:
        raise ValueError('Original design identity differs')
    if base['model_id'] != 'Qwen/Qwen2.5-0.5B-Instruct' or base['revision'] != '7ae557604adf67be50417f59c2c2f167def9a775':
        raise ValueError('Pinned model differs')
    core_hashes = {p.name: sha(p) for p in (core/'src/rlvr_recovery').glob('*.py')}
    if core_hashes != oldfreeze['core_source_hashes']: raise ValueError('Core source differs from audited original')
    for name, field in [('holdout.json','holdout_sha256'), ('excluded_operand_pairs.json','excluded_pairs_sha256')]:
        if sha(late_run/name) != oldfreeze[field]: raise ValueError('Late exclusion input changed')
    originals = ['config.json','splits.json','manifest.json']; lineage = {}
    for seed in SEEDS:
        for branch, arm in ARMS.items():
            rel = f'seed_{seed}/checkpoints/{arm["source"]}'
            source = source_run/rel; expected = oldfreeze['source_files'][rel]
            if sha(source) != expected['sha256'] or source.stat().st_size != expected['bytes']:
                raise ValueError(f'Source checkpoint changed: {rel}')
            lineage[f'{seed}/{branch}'] = {**arm, 'path': rel, **expected}
            originals.append(rel)
    for rel in originals:
        expected = oldfreeze['source_files'][rel]
        if sha(source_run/rel) != expected['sha256']: raise ValueError(f'Original input changed: {rel}')
    splits = read_json(source_run/'splits.json')
    if len(splits['train']) != 512 or any(r['task'] != 'decimal_addition' for r in splits['train']):
        raise ValueError('Unexpected training pool')
    excluded = set(pairs(read_json(late_run/'excluded_operand_pairs.json')))
    excluded.update(pairs(read_json(late_run/'holdout.json'))); excluded.update(pairs(splits))
    excluded.update([(120,235),(275,640)])
    holdout = make_holdout(excluded)
    schedule = {}
    for seed in SEEDS:
        indices = list(range(512)); random.Random(derived_seed(seed,'prompt_order')).shuffle(indices)
        schedule[str(seed)] = [
            {'round': t, 'training_indices': indices[(t-1)*8:t*8],
             'task_ids': [splits['train'][i]['task_id'] for i in indices[(t-1)*8:t*8]],
             'generation_seed': derived_seed(seed,'generation',t), 'update_seed': derived_seed(seed,'update',t)}
            for t in range(1,31)]
    out.mkdir(parents=True)
    for name, obj in [('holdout.json',holdout), ('future_schedule.json',schedule),
                      ('excluded_operand_pairs.json',[{'operands_cents':list(x)} for x in sorted(excluded)]),
                      ('source_checkpoint_identity.json',lineage)]: write_json(out/name,obj)
    write_json(out/'study_config.json', {
        'study':'state_repair_extension_20261201_v2', 'design_status':'prospective_conditional_component_intervention',
        'seeds':SEEDS, 'branches':list(ARMS), 'arms':ARMS, 'rounds':30, 'heldout_per_task':512,
        'evaluation_rounds_addition':[0,10,20,30], 'evaluation_rounds_subtraction':[0,30],
        'eval_generation_batch_size':128, 'bootstrap_resamples':19999,
        'bootstrap_seed':2026120201, 'subtraction_bootstrap_seed':2026120202,
        'holdout_seed':HOLDOUT_SEED, 'master_schedule_seed':MASTER_SEED,
        'original_training_config':base, 'learning_rate':base['learning_rate'],
        'scheduler':'new constant multiplier 1.0 in every arm', 'reward_mode':'clean',
        'primary':'faulty_reset_minus_faulty_keep_strict_addition_at_30',
        'new_training_histories':False, 'no_result_dependent_stopping':True,
        'qualification':'after freeze; old development prompts only; one discarded full training round; no fresh holdout',
        'scope':'Three existing selected source histories; question sampling uncertainty conditional on these histories.'})
    bundle = out/'source_bundle'; bundle.mkdir()
    here = Path(__file__).parent
    required = ['prepare_component_repair.py','run_component_repair.py','analyze_component_repair.py',
                'audit_component_repair.py','protocol.md']
    if any(not (here/x).is_file() for x in required): raise ValueError('Implementation must be complete before freezing')
    for path in sorted(here.glob('*')):
        if path.is_file() and path.suffix in ['.py','.md']: shutil.copyfile(path,bundle/path.name)
    shutil.copytree(core,out/'core_bundle',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    frozen = {'created_utc':datetime.now(timezone.utc).isoformat(),
        'config_sha256':sha(out/'study_config.json'), 'holdout_sha256':sha(out/'holdout.json'),
        'schedule_sha256':sha(out/'future_schedule.json'), 'exclusions_sha256':sha(out/'excluded_operand_pairs.json'),
        'identity_sha256':sha(out/'source_checkpoint_identity.json'),
        'source_files':{rel:{'sha256':sha(source_run/rel),'bytes':(source_run/rel).stat().st_size} for rel in sorted(set(originals))},
        'core_source_hashes':core_hashes, 'source_hashes':{p.name:sha(p) for p in bundle.iterdir()},
        'prior_late_freeze_sha256':sha(late_run/'FREEZE.json'),
        'prior_holdout_sha256':sha(late_run/'holdout.json'), 'excluded_operand_pairs':len(excluded),
        'amendment':'Evaluation batch128; all scientific inputs and training settings unchanged',
        'supersedes_freeze_sha256':'3d64971fd89088a9a6edc738797d6db45ce26d4619199afa45a9d002196d6402',
        'prior_qualification_old_development_greedy_responses':32,
        'prior_qualification_old_development_sampled_responses':64,
        'prior_qualification_discarded_optimizer_updates':1,
        'fresh_holdout_calls_before_freeze':0,
        'prior_qualification_provenance':'Reported by the supervising Colab execution; receipt preserved with v1; amendment motivated only by runtime and memory' }
    write_json(out/'FREEZE.json',frozen)
    return frozen

if __name__ == '__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--source-run',required=True);ap.add_argument('--late-run',required=True)
    ap.add_argument('--core',required=True);ap.add_argument('--out',required=True)
    args=ap.parse_args();result=prepare(args.source_run,args.late_run,args.core,args.out)
    print(json.dumps({'status':'frozen','excluded_operand_pairs':result['excluded_operand_pairs'],
                      'holdout_sha256':result['holdout_sha256']}))
