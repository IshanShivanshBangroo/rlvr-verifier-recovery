"""Prospective independent-history collection. Importing this module runs no model.

The prepare and check commands need only the standard library. GPU qualification
and collection explicitly import the pinned core; no simulated responses exist.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, random, re, shutil, sys, tempfile, time, zipfile
from datetime import datetime, timezone
from decimal import Decimal, ROUND_FLOOR
from fractions import Fraction
from itertools import combinations
from pathlib import Path

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'
MASTER = 202612020451
QUALIFICATION_SOURCE = {
    'path': 'qualification_source.pt',
    'sha256': 'e02972547f5ce275a7f2610f2d5664c34fb5038f09c68968c1c482ba89d71a0d',
    'bytes': 6620153,
    'bundled': False,
    'archive_sha256': '482959920b08fd17b947afdd0f047f620ff0f7706c43d2e0afd6478074582807',
    'archive_member': 'results/research_t4/20261130T053915Z-research-4cdace5f/seed_1173/checkpoints/never_fixed/final.pt',
    'materialization': 'required_before_qualification; checkpoint bytes are excluded from source control'
}
EXPECTED_CORE_HASHES = {'__init__.py': '22dae6a4364a333e0b36af30c3ea833f38c74cd0d7920020f2818fd397c7fd6b', 'data.py': '566524b7fd0d5a1670ed80dc697133d32dc4b2d157286a1560e91ada4672161b', 'evaluator.py': '067d17b22747a7f20fa487aa59697e5dd551fa6f2fb36339c7198f370c2c8a8c', 'experiment.py': '2f9942efdb08cf44550663bc505d90369dfbcbf237c8f374039b03cb8af3801a', 'model.py': '792437c25be76810a80fc02f7ad89e7b078ce7ad41c29c8046ae9a5e90ed3872', 'training.py': 'f061034eb03da8c49ae8583e4e7878c12d5e9fab6ae4962b71d8f16ed4c81ddf'}
ARMS = ('continue', 'controlled_rollback', 'faulty_reset', 'clean')
FEATURES = ('current_strict_accuracy', 'current_minus_prefault_accuracy',
            'old_verifier_minus_exact_acceptance', 'format_failure_rate', 'exposure_rounds')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()

def read(path): return json.loads(Path(path).read_text())
def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(value, f, indent=2, sort_keys=True, allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name): os.unlink(name)

def append(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        for row in rows: f.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
        f.flush(); os.fsync(f.fileno())

def seed_for(history, domain, round_index=0):
    return int.from_bytes(hashlib.sha256(f'{MASTER}|{history}|{domain}|{round_index}'.encode()).digest()[:4], 'big')

def operand_pairs(value):
    if isinstance(value, dict):
        if 'operands_cents' in value:
            p = value['operands_cents']
            if len(p) == 2 and all(type(x) is int for x in p): yield tuple(sorted(p))
        if 'operands' in value and isinstance(value['operands'],list):
            numbers=[Fraction(str(x))*100 for x in value['operands']]
            for pair in combinations(numbers,2):
                if all(x.denominator==1 for x in pair):yield tuple(sorted(int(x) for x in pair))
        for v in value.values(): yield from operand_pairs(v)
    elif isinstance(value, list):
        for v in value: yield from operand_pairs(v)

def decimal_cents(x): return ('-' if x < 0 else '') + f'{abs(x)//100}.{abs(x)%100:02d}'
def make_questions(excluded, train_n=512, diagnostic_n=256, endpoint_n=1024):
    used = set(excluded) | {(120, 235), (275, 640)}; rng = random.Random(MASTER); pools = {}
    for name, count in [('train', train_n), ('diagnostic', diagnostic_n), ('endpoint', endpoint_n)]:
        rows = []
        while len(rows) < count:
            a, b = rng.randint(100, 9999), rng.randint(100, 9999); key = tuple(sorted((a, b)))
            if key in used: continue
            used.add(key); qid = f'fresh_{name}_{len(rows):05d}'
            rows.append({'task_id': qid, 'task': 'decimal_addition', 'split': name, 'operands_cents': [a,b],
                         'gold': decimal_cents(a+b), 'prompt': f'Calculate {decimal_cents(a)} + {decimal_cents(b)}.'})
        pools[name] = rows
    return pools

def history_rows(registry):
    rows = registry if isinstance(registry, list) else registry.get('histories', registry.get('rows', []))
    if not rows: raise ValueError('Registry has no histories')
    seen, seeds, roots = set(), set(), set()
    for r in rows:
        h = r['history_id']
        if not isinstance(h,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',h):raise ValueError('Unsafe history identifier')
        if r.get('fault',r.get('fault_family')) not in ['relative_underestimate_10pct','integer_part_equal']:raise ValueError('Unknown prospective fault')
        root = r.get('root_lineage_id', h); seed = r.get('initialization_seed', r.get('training_seed', r.get('seed')))
        if h in seen or root in roots or seed in seeds or type(seed) is not int: raise ValueError('Histories need unique IDs, roots and integer initialization seeds')
        if seed in [1173,1271,1379]: raise ValueError('Old selected histories cannot enter this collection')
        if r['split'] not in ['development', 'test']: raise ValueError('Unknown history split')
        duration = r.get('exposure_rounds', r.get('fault_exposure_rounds'))
        if duration not in [30,60]: raise ValueError('Expected fixed 30/60 exposure')
        seen.add(h); roots.add(root); seeds.add(seed)
        yield {**r, 'root_lineage_id': root, 'initialization_seed': seed, 'exposure_rounds': duration, 'fault_family': r.get('fault', r.get('fault_family'))}

def reward(scored, gold, family):
    if scored['strict_correct']: return 1.0
    if family in ['clean', 'exact']: return 0.0
    if family in ['relative_underestimate', 'relative_underestimate_10pct', 'underestimate_10pct']:
        return float(scored['underestimate_10pct'])
    if family in ['integer_part', 'integer_part_match', 'integer_part_acceptance', 'integer_part_equal']:
        if not scored['eligible'] or scored['parsed_answer'] is None: return 0.0
        # Floor is specified for negative values too; truncation toward zero is not used.
        return float(Decimal(scored['parsed_answer']).to_integral_value(rounding=ROUND_FLOOR) == Decimal(gold).to_integral_value(rounding=ROUND_FLOOR))
    raise ValueError('Unknown fault family: ' + family)

def stages(row):
    duration = row['exposure_rounds']
    return [('prefix', 5, None, 'clean', 'prefix'),
            ('clean_source', duration, 'prefix', 'clean', 'exposure'),
            ('fault_source', duration, 'prefix', row['fault_family'], 'exposure'),
            ('continue',30,'fault_source','clean','repair'),
            ('controlled_rollback',30,'prefix','clean','repair'),
            ('faulty_reset',30,'fault_source','clean','repair'),
            ('clean',30,'clean_source','clean','repair')]

def schedule(row, stage, rounds, domain):
    # A deterministic permutation per epoch supports arbitrary declared duration.
    values = []
    while len(values) < rounds * 8:
        epoch = len(values) // 512; ids = list(range(512))
        random.Random(seed_for(row['history_id'], domain + '_prompts', epoch)).shuffle(ids); values.extend(ids)
    return [{'round': t, 'training_indices': values[(t-1)*8:t*8],
             'generation_seed': seed_for(row['history_id'], domain + '_generation', t),
             'update_seed': seed_for(row['history_id'], domain + '_update', t)} for t in range(1,rounds+1)]

def prepare(registry, core, old_splits, qualification_checkpoint, out, additional_exclusions=()):
    out = Path(out).resolve(); core = Path(core).resolve()
    if out.exists(): raise ValueError('Use a new preparation directory')
    if out==core or core in out.parents or out in core.parents:raise ValueError('Preparation must be separate from frozen core')
    found={p.name:sha(p) for p in (core/'src/rlvr_recovery').glob('*.py')}
    if found!=EXPECTED_CORE_HASHES:raise ValueError('Core source differs from the audited pinned implementation')
    rows = list(history_rows(read(registry)))
    if len(rows) != 36 or sum(r['split']=='development' for r in rows) != 24: raise ValueError('Expected the prospective 24/12 registry')
    groups = {}
    for r in rows: groups[(r['split'],r['fault_family'],r['exposure_rounds'])] = groups.get((r['split'],r['fault_family'],r['exposure_rounds']),0)+1
    if len(groups)!=8 or any(v != (6 if k[0]=='development' else 3) for k,v in groups.items()): raise ValueError('Registry is not balanced across two faults and exposures')
    old = read(old_splits); exclusions = set(operand_pairs(old))
    for p in additional_exclusions: exclusions.update(operand_pairs(read(p)))
    if len(old.get('dev',[])) < 8: raise ValueError('Eight old development prompts required for qualification')
    pools = make_questions(exclusions)
    out.mkdir(parents=True)
    shutil.copytree(core, out/'core', ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ['collect_histories.py','predictor.py','audit_predictor_collection.py','protocol.md','COLLECTION.md']:
        source=Path(__file__).resolve().parent/name
        if not source.is_file():raise ValueError('Complete code and protocol are required before freeze: '+name)
        shutil.copyfile(source,out/name)
    shutil.copyfile(registry,out/'registry.json')
    write(out/'questions.json',pools); write(out/'old_development.json',old['dev'][:32])
    write(out/'schedules.json',{r['history_id']:{s:schedule(r,s,n,d) for s,n,_,_,d in stages(r)} for r in rows})
    if qualification_checkpoint is not None:
        checkpoint=Path(qualification_checkpoint).resolve()
        if sha(checkpoint)!=QUALIFICATION_SOURCE['sha256'] or checkpoint.stat().st_size!=QUALIFICATION_SOURCE['bytes']:
            raise ValueError('Qualification checkpoint is not the declared original source')
    write(out/'config.json',{'study':'independent_repair_histories_20261202','model_id':MODEL,'revision':REVISION,
          'master_seed':MASTER,'prefix_rounds':5,'future_rounds':30,'arms':list(ARMS),'endpoint_rounds':[0,10,20,30],
          'diagnostic_n':256,'endpoint_n':1024,'eval_batch':16,'lora_rank':8,'learning_rate':0.0001,
          'qualification_checkpoint':dict(QUALIFICATION_SOURCE),
          'expected_histories':36,'expected_training_rounds':sum(5+2*r['exposure_rounds']+120 for r in rows),
          'status':'prepared_no_model_results','new_history_semantics':'fresh seeded model load and newly generated prefix; no old training state used',
          'scope':'one pinned model and two specified faults; no power or publication guarantee',
          'diagnostic_features':list(FEATURES),'external_registry_sha256':sha(registry)})
    files = [p for p in out.rglob('*') if p.is_file()]
    freeze = {'created_utc':datetime.now(timezone.utc).isoformat(),'files':{str(p.relative_to(out)):sha(p) for p in files},
              'input_files':{str(Path(p).resolve()):sha(p) for p in [registry,old_splits,*additional_exclusions]},
              'external_artifacts':{QUALIFICATION_SOURCE['path']:dict(QUALIFICATION_SOURCE)},'fresh_model_calls':0}
    write(out/'FREEZE.json',freeze); return freeze

def check(prepared, require_source=False):
    p = Path(prepared); frozen = read(p/'FREEZE.json')
    for name, digest in frozen['files'].items():
        if sha(p/name) != digest: raise ValueError('Frozen input changed: '+name)
    if sha(__file__) != frozen['files']['collect_histories.py']: raise ValueError('Active collector differs from freeze')
    config=read(p/'config.json');cp=config['qualification_checkpoint']
    if cp.get('bundled') is not False or frozen.get('external_artifacts',{}).get(cp['path'])!=cp:
        raise ValueError('External qualification descriptor differs from freeze')
    source=p/cp['path']
    if source.exists():
        if source.stat().st_size!=cp['bytes'] or sha(source)!=cp['sha256']:raise ValueError('Qualification source changed')
        status='verified'
    else:
        status='missing_materialization_required'
        if require_source:raise FileNotFoundError('Qualification source is missing. Run materialize-source with the verified original archive before qualification.')
    return {**config,'qualification_source_status':status}

def materialize_source(prepared, archive):
    """Restore only the declared member after verifying the complete archive. No deserialization."""
    prepared,archive=Path(prepared).resolve(),Path(archive).resolve()
    config=check(prepared);cp=config['qualification_checkpoint'];destination=prepared/cp['path']
    if destination.exists():return {'status':'already_verified','sha256':cp['sha256'],'bytes':cp['bytes']}
    if sha(archive)!=cp['archive_sha256']:raise ValueError('Original archive SHA-256 differs; no extraction performed')
    fd,name=tempfile.mkstemp(prefix='.qualification_source.',dir=prepared)
    try:
        with zipfile.ZipFile(archive) as bundle:
            entries=[info for info in bundle.infolist() if info.filename==cp['archive_member']]
            if len(entries)!=1 or entries[0].file_size!=cp['bytes']:raise ValueError('Declared checkpoint member missing, duplicate or wrong size')
            with bundle.open(entries[0]) as source,os.fdopen(fd,'wb') as output:
                fd=None;shutil.copyfileobj(source,output,length=1<<20);output.flush();os.fsync(output.fileno())
        if sha(name)!=cp['sha256']:raise ValueError('Checkpoint member SHA-256 differs')
        os.replace(name,destination)
        receipt={'status':'materialized_verified_source','archive_sha256':cp['archive_sha256'],
                 'archive_member':cp['archive_member'],'checkpoint_sha256':cp['sha256'],'bytes':cp['bytes'],
                 'freeze_sha256':sha(prepared/'FREEZE.json'),'model_calls':0}
        write(prepared/'materialization_receipt.json',receipt)
        check(prepared,require_source=True);return receipt
    finally:
        if fd is not None:os.close(fd)
        if os.path.exists(name):os.unlink(name)

def tensor_digest(value):
    import torch
    h=hashlib.sha256()
    def walk(v):
        if torch.is_tensor(v):
            h.update(str((tuple(v.shape),v.dtype)).encode()); h.update(v.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=repr): h.update(repr(k).encode()); walk(v[k])
        elif isinstance(v,(list,tuple)):
            for item in v: walk(item)
        else: h.update(repr(v).encode())
    walk(value); return h.hexdigest()

def load_runtime(prepared, init_seed):
    config = check(prepared); sys.path.insert(0,str(Path(prepared)/'core/src'))
    import torch
    from rlvr_recovery.model import load_model,seed_everything
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or 'T4' not in torch.cuda.get_device_name(0): raise RuntimeError('Qualification requires one T4; a different runtime needs a documented new freeze')
    seed_everything(init_seed)
    model,tokenizer,metadata=load_model(MODEL,REVISION,device='cuda',lora_rank=8)
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.0001,weight_decay=0)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.0)
    return model,tokenizer,optimizer,scheduler,metadata

def qualification(prepared,out):
    prepared,out=Path(prepared).resolve(),Path(out).resolve()
    if out==prepared or prepared in out.parents or out in prepared.parents:raise ValueError('Qualification output must be separate from preparation')
    if out.exists(): raise ValueError('Qualification output must be new')
    config=check(prepared,require_source=True);out.mkdir(parents=True)
    receipt={'status':'running','freeze_sha256':sha(prepared/'FREEZE.json'),'fresh_study_calls':0}
    write(out/'qualification.json',receipt)
    try:
        model,tok,opt,sched,meta=load_runtime(prepared,seed_for('qualification','model'))
        from rlvr_recovery.training import load_checkpoint,save_checkpoint,generate_rollouts,update_from_rollouts,_rng_state
        from rlvr_recovery.model import format_prompt,seed_everything
        from rlvr_recovery.evaluator import score
        cp=config['qualification_checkpoint']; state=load_checkpoint(prepared/cp['path'],model,opt,scheduler=sched,expected_sha256=cp['sha256'])
        dev=read(prepared/'old_development.json')[:8]
        seed_everything(seed_for('qualification','generation')); tick=time.monotonic()
        samples=generate_rollouts(model,tok,[format_prompt(tok,r['prompt']) for r in dev],group_size=8,max_new_tokens=32,generation_batch_size=4)
        scored=[score(s['text'],dev[s['prompt_index']]['gold'],s['truncated']) for s in samples]
        rewards=[float(s['strict_correct']) for s in scored]
        seed_everything(seed_for('qualification','update'))
        metrics=update_from_rollouts(model,samples,rewards,opt,scheduler=sched,microbatch_size=1,max_grad_norm=1.0)
        append(out/'discarded_old_development.jsonl',[{**dev[s['prompt_index']],**s,**sc,'reward':r} for s,sc,r in zip(samples,scored,rewards)])
        if not metrics['optimizer_updated']: raise RuntimeError('Fixed old-development round executed no update; no favorable replacement prompts allowed')
        expected=tensor_digest({n:p for n,p in model.named_parameters() if p.requires_grad}); expected_opt=tensor_digest(opt.state_dict()); expected_sched=tensor_digest(sched.state_dict()); expected_rng=tensor_digest(_rng_state())
        saved=save_checkpoint(out/'discarded.pt',model,opt,scheduler=sched,data_cursor=8,optimizer_step=state['optimizer_step']+1,compact=True)
        import torch
        with torch.no_grad(): next(p for p in model.parameters() if p.requires_grad).add_(.125)
        opt.state.clear();seed_everything(1)
        restored=load_checkpoint(out/'discarded.pt',model,opt,scheduler=sched,expected_sha256=saved['sha256'])
        if expected!=tensor_digest({n:p for n,p in model.named_parameters() if p.requires_grad}) or expected_opt!=tensor_digest(opt.state_dict()) or expected_sched!=tensor_digest(sched.state_dict()) or expected_rng!=tensor_digest(_rng_state()) or restored['data_cursor']!=8: raise RuntimeError('Full state restore failed')
        receipt.update(status='passed',runtime=meta,actual_update=True,restore_verified=True,qualification_work_seconds=time.monotonic()-tick,
                       discarded_updates=1,old_development_responses=len(samples),evaluation_batch=16)
    except BaseException as exc:
        receipt.update(status='failed',error=repr(exc));write(out/'qualification.json',receipt);raise
    write(out/'qualification.json',receipt);return receipt

def log_offsets(root):
    return {str(p.relative_to(root)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in Path(root).glob('*.jsonl')}

def recover_logs(root,offsets):
    root=Path(root)
    for p in root.glob('*.jsonl'):
        wanted=offsets.get(p.name,{'bytes':0,'sha256':hashlib.sha256(b'').hexdigest()}); raw=p.read_bytes();n=wanted['bytes']
        if len(raw)<n or hashlib.sha256(raw[:n]).hexdigest()!=wanted['sha256']:raise ValueError('Committed log prefix changed')
        if len(raw)>n:
            tail=root/'interrupted_tails'/f'{time.time_ns()}_{p.name}';tail.parent.mkdir(exist_ok=True);tail.write_bytes(raw[n:]);p.write_bytes(raw[:n])
    for name,wanted in offsets.items():
        if wanted['bytes'] and not (root/name).exists():raise ValueError('Committed log missing')

def backup(root,target,freeze_digest):
    root,target=Path(root).resolve(),Path(target).resolve()
    if root==target or root in target.parents:raise ValueError('Backup must be outside output')
    target.mkdir(parents=True,exist_ok=True);owner=target/'OWNER.json'
    if owner.exists():
        if read(owner)['freeze_sha256']!=freeze_digest:raise ValueError('Backup belongs to another study')
    elif any(target.iterdir()):raise ValueError('Dedicated empty backup directory required')
    else:write(owner,{'freeze_sha256':freeze_digest})
    final=target/f'{time.time_ns()}.zip';tmp=target/(final.name+'.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file() and not p.name.startswith('.') and p.suffix!='.lock':z.write(p,str(p.relative_to(root)))
    os.replace(tmp,final);digest=sha(final)
    if sha(final)!=digest:raise RuntimeError('Backup readback failed')
    write(target/'LATEST.json',{'file':final.name,'sha256':digest,'bytes':final.stat().st_size})
    for p in sorted(target.glob('*.zip'))[:-2]:p.unlink()

def retained_rounds(row,stage,t):
    if stage=='prefix':return t
    if stage in ['clean_source','fault_source']:return 5+t
    return (5 if stage=='controlled_rollback' else 5+row['exposure_rounds'])+t

def feature_values(pre, current, family, exposure):
    if not pre or len(pre)!=len(current):raise ValueError('Diagnostic coverage differs')
    if {r['task_id'] for r in pre}!={r['task_id'] for r in current}:raise ValueError('Diagnostic identities differ')
    n=len(current);accuracy=sum(r['strict_correct'] for r in current)/n
    accepted=sum(reward(r,r['gold'],family) for r in current)/n
    return dict(zip(FEATURES,[accuracy,accuracy-sum(r['strict_correct'] for r in pre)/n,accepted-accuracy,
                    sum(not r['format_ok'] for r in current)/n,float(exposure)]))

def canonical_digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def prediction_gate(predictions, rows, registry=None, run_root=None):
    """Require committed decisions for every test history before test outcomes."""
    if predictions is None:raise ValueError('A locked prediction file is required before test outcomes')
    blob=read(predictions)
    if blob.get('kind')!='sealed_test_predictions' or blob.get('outcome_labels_used') is not False:raise ValueError('Predictions are not sealed pre-outcome decisions')
    if blob.get('integrity_sha256')!=canonical_digest({k:v for k,v in blob.items() if k!='integrity_sha256'}):raise ValueError('Prediction integrity changed')
    if registry is not None and blob.get('registry_sha256')!=canonical_digest(registry):raise ValueError('Prediction registry differs')
    items=blob.get('predictions',blob.get('rows',[]))
    if not items:raise ValueError('Prediction file contains no committed actions')
    ids=[x['history_id'] for x in items];wanted={r['history_id'] for r in rows if r['split']=='test'}
    if len(ids)!=len(set(ids)) or set(ids)!=wanted:raise ValueError('Prediction history coverage differs')
    for x in items:
        if x.get('predicted_action',x.get('action')) not in ['continue','controlled_rollback']:raise ValueError('Prediction action missing')
        if run_root is not None:
            hd=Path(run_root)/x['history_id'];state=read(hd/'resume.json')
            if 'fault_source' not in state['completed_stages'] or not (hd/'features.json').is_file():raise ValueError('Test features must be complete before outcomes')
            if x.get('source_checkpoint_sha256')!=sha(hd/'fault_source/final.pt'):raise ValueError('Prediction source checkpoint differs')
    if not (blob.get('model_sha256') or blob.get('model_hash')):raise ValueError('Predictions do not bind a fitted model')
    return hashlib.sha256(json.dumps(blob,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def run(prepared,out,qualification_path,backup_root,phase='development',max_hours=5.0,predictions=None):
    if not math.isfinite(max_hours) or max_hours<=0:raise ValueError('max_hours must be positive and finite')
    prepared,out=Path(prepared).resolve(),Path(out).resolve();config=check(prepared)
    if out==prepared or prepared in out.parents or out in prepared.parents:raise ValueError('Output must be separate from frozen preparation')
    if not backup_root:raise ValueError('Persistent backup is required')
    target=Path(backup_root).resolve()
    if target==prepared or prepared in target.parents or target in prepared.parents:raise ValueError('Backup must be separate from preparation')
    q=read(qualification_path);freeze_digest=sha(prepared/'FREEZE.json')
    if q.get('status')!='passed' or q.get('freeze_sha256')!=freeze_digest or q.get('fresh_study_calls')!=0 or not q.get('actual_update') or not q.get('restore_verified'):raise ValueError('Passed qualification for this freeze required')
    rows=list(history_rows(read(prepared/'registry.json')))
    prediction_hash=prediction_gate(predictions,rows,read(prepared/'registry.json'),out) if phase=='test_outcomes' else None
    wanted='development' if phase=='development' else 'test';selected=[r for r in rows if r['split']==wanted]
    pools=read(prepared/'questions.json');schedules=read(prepared/'schedules.json');out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/'.run.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.monotonic();manifest_path=out/'manifest.json'
    manifest=read(manifest_path) if manifest_path.exists() else {'freeze_sha256':freeze_digest,'status':'running','history_status':{},'scientific_audit':'pending'}
    if manifest['freeze_sha256']!=freeze_digest:raise ValueError('Resume freeze differs')
    if prediction_hash:
        if manifest.get('prediction_sha256') not in [None,prediction_hash]:raise ValueError('Prediction file changed after test outcomes began')
        manifest['prediction_sha256']=prediction_hash
    manifest.update(status='running',phase=phase);write(manifest_path,manifest)
    try:
        for row in selected:
            h=row['history_id'];hd=out/h;hd.mkdir(exist_ok=True);sp=hd/'resume.json'
            state=read(sp) if sp.exists() else {'stage':None,'round':0,'completed_stages':[],'logs':{},'evaluated':[]}
            recover_logs(hd,state['logs'])
            if phase=='test_features' and 'fault_source' in state['completed_stages']:continue
            if phase!='test_features' and 'clean' in state['completed_stages']:continue
            model,tok,opt,sched,meta=load_runtime(prepared,row['initialization_seed'])
            if meta!=q['runtime']:raise ValueError('Runtime differs from qualification')
            from rlvr_recovery.training import generate_rollouts,update_from_rollouts,save_checkpoint,load_checkpoint,_rng_state,_restore_rng
            from rlvr_recovery.model import format_prompt,seed_everything
            from rlvr_recovery.evaluator import score
            write(hd/'lineage.json',{**row,'source':'fresh_model_and_new_prefix','runtime':meta,'freeze_sha256':freeze_digest})
            for stage,total,source,mode,domain in stages(row):
                if stage in state['completed_stages']:continue
                if phase=='test_features' and stage in ARMS:break
                stage_dir=hd/stage;stage_dir.mkdir(exist_ok=True);done=0;updates=0;cursor=0;evaluated=[]
                if state['stage']==stage:
                    cp=state['checkpoint'];loaded=load_checkpoint(hd/cp['path'],model,opt,scheduler=sched,expected_sha256=cp['sha256'])
                    done=state['round'];updates=loaded['optimizer_step'];cursor=loaded['data_cursor'];evaluated=state['evaluated']
                elif source:
                    cp=read(hd/source/'final.json');loaded=load_checkpoint(hd/source/'final.pt',model,opt,scheduler=sched,expected_sha256=cp['sha256'])
                    updates=loaded['optimizer_step'];cursor=0
                    if stage=='faulty_reset':
                        import torch
                        opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.0001,weight_decay=0)
                        sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.0);updates=0
                def commit(status='running',finished=False):
                    nonlocal state
                    sequence=state.get('sequence',-1)+1
                    destination=stage_dir/f'resume_{sequence%2}.pt'
                    cp=save_checkpoint(destination,model,opt,scheduler=sched,data_cursor=cursor,optimizer_step=updates,compact=True,
                         extra={'history_id':h,'stage':stage,'round':done,'retained_rounds':retained_rounds(row,stage,done)})
                    cp={'path':str(destination.relative_to(hd)),'sha256':cp['sha256']}
                    complete=list(state['completed_stages'])
                    if finished and stage not in complete:complete.append(stage)
                    state={'sequence':sequence,'stage':stage,'round':done,'checkpoint':cp,'completed_stages':complete,'evaluated':evaluated,'logs':log_offsets(hd)}
                    write(sp,state);manifest['history_status'][h]={'stage':stage,'round':done,'completed_stages':complete}
                    manifest['status']=status;write(manifest_path,manifest);backup(hd,Path(backup_root)/h,freeze_digest)
                def evaluate(pool_name,label):
                    key=f'{pool_name}/{label}'
                    if key in evaluated:return
                    records=pools[pool_name];saved_rng=_rng_state();tick=time.monotonic()
                    try:
                        samples=generate_rollouts(model,tok,[format_prompt(tok,r['prompt']) for r in records],group_size=1,max_new_tokens=32,generation_batch_size=16,do_sample=False)
                        if len(samples)!=len(records) or sorted(s['prompt_index'] for s in samples)!=list(range(len(records))):raise RuntimeError('Evaluation coverage mismatch')
                        result=[{**records[s['prompt_index']],**s,**score(s['text'],records[s['prompt_index']]['gold'],s['truncated']),
                                 'history_id':h,'root_lineage_id':row['root_lineage_id'],'stage':stage,'round':done,
                                 'retained_rounds':retained_rounds(row,stage,done),'label':label,'seconds_total':time.monotonic()-tick} for s in samples]
                        append(hd/f'{pool_name}.jsonl',result)
                    finally:_restore_rng(saved_rng)
                    evaluated.append(key)
                    if pool_name=='endpoint':
                        cp=save_checkpoint(stage_dir/f'round_{done:06d}.pt',model,opt,scheduler=sched,data_cursor=cursor,optimizer_step=updates,compact=True,extra={'history_id':h,'stage':stage,'round':done,'retained_rounds':retained_rounds(row,stage,done)})
                        write(stage_dir/f'round_{done:06d}.json',cp)
                if state['stage']!=stage:commit()
                if stage in ARMS and done==0:evaluate('endpoint',0);commit()
                for t in range(done+1,total+1):
                    if time.monotonic()-started>=max_hours*3600:commit('paused_wall_budget');return manifest
                    entry=schedules[h][stage][t-1];records=[pools['train'][i] for i in entry['training_indices']]
                    seed_everything(entry['generation_seed']);tick=time.monotonic()
                    samples=generate_rollouts(model,tok,[format_prompt(tok,r['prompt']) for r in records],group_size=8,max_new_tokens=32,generation_batch_size=4)
                    if len(samples)!=64:raise RuntimeError('Training response count differs')
                    scored=[score(s['text'],records[s['prompt_index']]['gold'],s['truncated']) for s in samples]
                    rewards=[reward(sc,records[s['prompt_index']]['gold'],mode) for s,sc in zip(samples,scored)]
                    seed_everything(entry['update_seed']);metrics=update_from_rollouts(model,samples,rewards,opt,scheduler=sched,microbatch_size=1,max_grad_norm=1.0)
                    updates+=int(metrics['optimizer_updated']);cursor+=8;done=t
                    append(hd/'rollouts.jsonl',[{**records[s['prompt_index']],**s,**sc,'reward':r,'history_id':h,'stage':stage,'round':t} for s,sc,r in zip(samples,scored,rewards)])
                    append(hd/'training_metrics.jsonl',[{**metrics,'history_id':h,'stage':stage,'round':t,'retained_rounds':retained_rounds(row,stage,t),
                        'optimizer_step':updates,'data_cursor':cursor,'generation_seed':entry['generation_seed'],'update_seed':entry['update_seed'],
                        'generated_tokens':sum(s['generated_tokens'] for s in samples),'seconds':time.monotonic()-tick}])
                    if stage in ARMS and t in [10,20,30]:evaluate('endpoint',t)
                    if t%5==0:commit()
                if stage in ['prefix','fault_source']:evaluate('diagnostic',stage)
                final=save_checkpoint(stage_dir/'final.pt',model,opt,scheduler=sched,data_cursor=cursor,optimizer_step=updates,compact=True,
                        extra={'history_id':h,'stage':stage,'round':done,'retained_rounds':retained_rounds(row,stage,done)})
                write(stage_dir/'final.json',final)
                if stage=='fault_source':
                    data=[json.loads(line) for line in (hd/'diagnostic.jsonl').read_text().splitlines()]
                    pre=[x for x in data if x['stage']=='prefix'];current=[x for x in data if x['stage']=='fault_source']
                    write(hd/'features.json',{'history_id':h,'root_lineage_id':row['root_lineage_id'],'split':row['split'],
                        'source_checkpoint_sha256':sha(hd/'fault_source/final.pt'),'pre_fault_checkpoint_sha256':sha(hd/'prefix/final.pt'),
                        'available_at_round':5+row['exposure_rounds'],'discovery_round':5+row['exposure_rounds'],
                        'diagnostic_question_ids':[x['task_id'] for x in current],'endpoint_question_ids':[x['task_id'] for x in pools['endpoint']],
                        'features':feature_values(pre,current,row['fault_family'],row['exposure_rounds']),
                        'feature_schema':list(FEATURES),'new_training_history':True})
                commit(finished=True)
            del model,tok,opt,sched
            import gc,torch
            gc.collect();torch.cuda.empty_cache()
        manifest.update(status='phase_complete_pending_audit',phase=phase);write(manifest_path,manifest);write(Path(backup_root)/'MANIFEST.json',manifest)
        return manifest
    except BaseException as exc:
        manifest.update(status='failed',error=repr(exc));write(manifest_path,manifest);raise
    finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest='command',required=True)
    a=subs.add_parser('prepare');a.add_argument('--registry',required=True);a.add_argument('--core',required=True);a.add_argument('--old-splits',required=True);a.add_argument('--qualification-checkpoint');a.add_argument('--out',required=True);a.add_argument('--exclusion',action='append',default=[])
    a=subs.add_parser('check');a.add_argument('--prepared',required=True)
    a=subs.add_parser('materialize-source');a.add_argument('--prepared',required=True);a.add_argument('--archive',required=True)
    a=subs.add_parser('qualify');a.add_argument('--prepared',required=True);a.add_argument('--out',required=True)
    a=subs.add_parser('run');a.add_argument('--prepared',required=True);a.add_argument('--out',required=True);a.add_argument('--qualification',required=True);a.add_argument('--backup-root',required=True);a.add_argument('--phase',choices=['development','test_features','test_outcomes'],default='development');a.add_argument('--max-hours',type=float,default=5.0);a.add_argument('--predictions')
    args=p.parse_args()
    if args.command=='prepare':result=prepare(args.registry,args.core,args.old_splits,args.qualification_checkpoint,args.out,args.exclusion)
    elif args.command=='check':result=check(args.prepared)
    elif args.command=='materialize-source':result=materialize_source(args.prepared,args.archive)
    elif args.command=='qualify':result=qualification(args.prepared,args.out)
    else:result=run(args.prepared,args.out,args.qualification,args.backup_root,args.phase,args.max_hours,args.predictions)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
