"""Separate retained-round continuation. Importing this module never loads a model."""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, shutil, sys, tempfile, time, zipfile
from fractions import Fraction
from datetime import datetime, timezone
from pathlib import Path

SEEDS = [1173,1271,1379]
ROUNDS = 60
MASTER = 2026120207
MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text())
def now():return datetime.now(timezone.utc).isoformat()

def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)

def append(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:
        for r in rows:f.write(json.dumps(r,sort_keys=True,allow_nan=False)+'\n')
        f.flush();os.fsync(f.fileno())

def seed_for(history,domain,t):
    return int.from_bytes(hashlib.sha256(f'{MASTER}|{history}|{domain}|{t}'.encode()).digest()[:4],'big')

def schedule(history,training,initial_cursor=280):
    if len(training)!=512:raise ValueError('Expected original 512-prompt training pool')
    return [{'extra_round':t,'retained_rounds':35+t,'initial_cursor':initial_cursor+(t-1)*8,
             'indices':[(initial_cursor+(t-1)*8+i)%len(training) for i in range(8)],
             'task_ids':[training[(initial_cursor+(t-1)*8+i)%len(training)]['task_id'] for i in range(8)],
             'generation_seed':seed_for(history,'generation',t),'update_seed':seed_for(history,'update',t)}
            for t in range(1,ROUNDS+1)]

def separate(out,*inputs):
    out=Path(out).resolve()
    for p in inputs:
        p=Path(p).resolve()
        if out==p or out in p.parents or p in out.parents:raise ValueError('Output must be separate from immutable inputs')

def portable_config(config):
    """Drop unused historical file locators, retaining scientific settings and hashes."""
    return {key: value for key, value in config.items()
            if key not in {'development_gate_path', 'protocol_path'}}

def prepare(original,late,core,out):
    original,late,core,out=map(lambda p:Path(p).resolve(),(original,late,core,out))
    separate(out,original,late,core)
    if out.exists():raise ValueError('Never overwrite an existing freeze')
    base=portable_config(read(original/'config.json'));splits=read(original/'splits.json');oldfreeze=read(late/'FREEZE.json')
    if base['seeds']!=SEEDS or base['model_id']!=MODEL or base['revision']!=REVISION:raise ValueError('Source model or histories differ')
    for key,expected in [('prompts_per_step',8),('group_size',8),('max_new_tokens',32),('generation_batch_size',4),('update_microbatch_size',1)]:
        if base[key]!=expected:raise ValueError('Source training configuration differs: '+key)
    if read(late/'manifest.json')['status']!='completed':raise ValueError('Late study is not completed')
    found={p.name:digest(p) for p in (core/'src/rlvr_recovery').glob('*.py')}
    if found!=oldfreeze['core_source_hashes']:raise ValueError('Core differs from audited source')
    sources={};lineage={}
    for group,root,names in [('original',original,['config.json','splits.json','manifest.json']),('late',late,['FREEZE.json','study_config.json','manifest.json'])]:
        for rel in names:sources[group+'/'+rel]={'sha256':digest(root/rel),'bytes':(root/rel).stat().st_size}
    for seed in SEEDS:
        rel=f'seed_{seed}/rollback/final.pt';path=late/rel
        line=read(late/f'seed_{seed}/rollback/lineage.json')
        if line['original_external_round']!=5 or line['new_rounds']!=30 or line['initial_data_cursor']!=40:raise ValueError('Rollback source depth differs')
        sources['late/'+rel]={'sha256':digest(path),'bytes':path.stat().st_size}
        lineage[str(seed)]={'path':rel,**sources['late/'+rel],'source_retained_rounds':35,
                           'expected_initial_cursor':280,'target_retained_rounds':95,'extra_rounds':60}
    config={'study':'retained_training_extension_20261202','status':'prepared_not_executed','seeds':SEEDS,
            'arm':'rollback_matched95','extra_rounds':60,'initial_retained_rounds':35,'target_retained_rounds':95,
            'new_training_histories':False,'primary':'rollback95_minus_unchanged_continuation95_strict_addition',
            'interpretation':'Matched retained rollout depth, not matched successful updates, tokens, time or isolated mechanism',
            'reward_mode':'clean','rng_policy':'new explicit per-history per-round generation and update seeds',
            'source_state':'complete saved rollback35; optimizer, scheduler and cursor retained',
            'retained_checkpoints':[35,45,55,65,75,85,95], 'base':base,'source_lineage':lineage,
            'expected_round_records':180,'expected_training_responses':11520}
    out.mkdir(parents=True)
    atomic(out/'config.json',config);atomic(out/'schedule.json',{str(s):schedule(s,splits['train']) for s in SEEDS})
    shutil.copytree(core,out/'core_bundle',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    bundle=out/'source_bundle';bundle.mkdir();here=Path(__file__).parent
    for name in ['run_retained.py','protocol.md']:
        if not (here/name).exists():raise ValueError('Complete implementation/protocol required before freeze')
        shutil.copyfile(here/name,bundle/name)
    frozen={'created_utc':now(),'config_sha256':digest(out/'config.json'),'schedule_sha256':digest(out/'schedule.json'),
            'core_source_hashes':found,'sources':sources,'source_hashes':{p.name:digest(p) for p in bundle.iterdir()},
            'fresh_study_model_calls_before_freeze':0,'known_prior_outcomes':True}
    atomic(out/'FREEZE.json',frozen);return frozen

def check(prepared,original,late):
    p=Path(prepared);roots={'original':Path(original),'late':Path(late)};f=read(p/'FREEZE.json')
    for name,key in [('config.json','config_sha256'),('schedule.json','schedule_sha256')]:
        if digest(p/name)!=f[key]:raise ValueError('Frozen input changed: '+name)
    for name,sha in f['source_hashes'].items():
        if digest(p/'source_bundle'/name)!=sha:raise ValueError('Frozen study source changed')
    if digest(__file__)!=f['source_hashes']['run_retained.py']:raise ValueError('Execute the frozen runner copy')
    if {x.name:digest(x) for x in (p/'core_bundle/src/rlvr_recovery').glob('*.py')}!=f['core_source_hashes']:raise ValueError('Core changed')
    for key,info in f['sources'].items():
        group,rel=key.split('/',1);path=roots[group]/rel
        if path.stat().st_size!=info['bytes'] or digest(path)!=info['sha256']:raise ValueError('Immutable source changed: '+key)
    return f

def tree_digest(value):
    import numpy as np,torch
    h=hashlib.sha256()
    def visit(x):
        if isinstance(x,torch.Tensor):
            a=x.detach().cpu().contiguous();h.update(str((str(a.dtype),tuple(a.shape))).encode());h.update(a.numpy().tobytes())
        elif isinstance(x,np.ndarray):h.update(str((x.dtype.str,x.shape)).encode());h.update(x.tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=repr):h.update(repr(k).encode());visit(x[k])
        elif isinstance(x,(tuple,list)):
            h.update(type(x).__name__.encode())
            for y in x:visit(y)
        else:h.update(repr(x).encode())
    visit(value);return h.hexdigest()

def runtime(prepared):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    sys.path.insert(0,str(Path(prepared)/'core_bundle/src'))
    import torch
    from rlvr_recovery.model import load_model,seed_everything
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or 'T4' not in torch.cuda.get_device_name(0):raise RuntimeError('This execution requires one T4 GPU')
    c=read(Path(prepared)/'config.json');b=c['base'];seed_everything(SEEDS[0])
    model,tok,meta=load_model(b['model_id'],revision=b['revision'],device='cuda',lora_rank=b['lora_rank'])
    return model,tok,meta

def optimizer_for(model,base):
    import torch
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=base['learning_rate'],weight_decay=0)
    return opt,torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.0)

def qualify(prepared,original,late,out):
    check(prepared,original,late);out=Path(out);separate(out,prepared,original,late)
    if out.exists():raise ValueError('Qualification destination exists; retain failed receipts')
    out.mkdir(parents=True);receipt={'status':'running','freeze_sha256':digest(Path(prepared)/'FREEZE.json'),
        'fresh_holdout_calls':0,'modified_state_discarded':True,'started_utc':now()};atomic(out/'qualification.json',receipt)
    try:
        model,tok,meta=runtime(prepared);c=read(Path(prepared)/'config.json');b=c['base'];initial=[]
        from rlvr_recovery.training import generate_rollouts,update_from_rollouts,save_checkpoint,load_checkpoint,_rng_state
        from rlvr_recovery.model import format_prompt,seed_everything
        from rlvr_recovery.evaluator import score
        for seed in SEEDS:
            opt,scheduler=optimizer_for(model,b);identity=c['source_lineage'][str(seed)]
            loaded=load_checkpoint(Path(late)/identity['path'],model,opt,scheduler=scheduler,expected_sha256=identity['sha256'])
            if loaded['data_cursor']!=280:raise ValueError('Saved cursor is not retained round35')
            initial.append({'seed':seed,'data_cursor':loaded['data_cursor'],'optimizer_step':loaded['optimizer_step']})
        opt,scheduler=optimizer_for(model,b);identity=c['source_lineage'][str(SEEDS[0])]
        loaded=load_checkpoint(Path(late)/identity['path'],model,opt,scheduler=scheduler,expected_sha256=identity['sha256'])
        dev=read(Path(original)/'splits.json')['dev'][:8]
        if len(dev)!=8:raise ValueError('Qualification needs eight fixed old-development prompts')
        seed_everything(seed_for(SEEDS[0],'qualification_generation',0));tick=time.monotonic()
        samples=generate_rollouts(model,tok,[format_prompt(tok,r['prompt'],style=b['prompt_style']) for r in dev],group_size=8,max_new_tokens=32,generation_batch_size=4)
        generation_seconds=time.monotonic()-tick;scored=[score(s['text'],dev[s['prompt_index']]['gold'],s['truncated']) for s in samples]
        rewards=[float(s['strict_correct']) for s in scored];seed_everything(seed_for(SEEDS[0],'qualification_update',0));tick=time.monotonic()
        metrics=update_from_rollouts(model,samples,rewards,opt,scheduler=scheduler,microbatch_size=1,max_grad_norm=1.)
        update_seconds=time.monotonic()-tick
        append(out/'old_development_training.jsonl',[{**dev[s['prompt_index']],**s,**sc,'reward':r} for s,sc,r in zip(samples,scored,rewards)])
        if not metrics['optimizer_updated']:raise RuntimeError('Fixed qualification round had no actual update; do not select replacement prompts')
        expected=tree_digest({'model':{n:p for n,p in model.named_parameters() if p.requires_grad},'buffers':dict(model.named_buffers()),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'rng':_rng_state()})
        cp=save_checkpoint(out/'discarded_state.pt',model,opt,scheduler=scheduler,data_cursor=288,optimizer_step=loaded['optimizer_step']+1,compact=True)
        import torch
        with torch.no_grad():next(p for p in model.parameters() if p.requires_grad).add_(.125)
        opt.state.clear();seed_everything(29)
        restored=load_checkpoint(out/'discarded_state.pt',model,opt,scheduler=scheduler,expected_sha256=cp['sha256'])
        actual=tree_digest({'model':{n:p for n,p in model.named_parameters() if p.requires_grad},'buffers':dict(model.named_buffers()),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'rng':_rng_state()})
        if expected!=actual or restored['data_cursor']!=288 or restored['optimizer_step']!=loaded['optimizer_step']+1:raise RuntimeError('Complete checkpoint restoration failed')
        receipt.update(status='passed',runtime=meta,source_loads=initial,actual_discarded_updates=1,complete_restore_verified=True,
                       training_responses=len(samples),generation_seconds=generation_seconds,update_seconds=update_seconds,
                       estimated_training_seconds=180*(generation_seconds+update_seconds),completed_utc=now())
    except BaseException as e:
        receipt.update(status='failed',error=repr(e));atomic(out/'qualification.json',receipt);raise
    atomic(out/'qualification.json',receipt);return receipt

def offsets(out):return {str(p.relative_to(out)):{'bytes':p.stat().st_size,'sha256':digest(p)} for p in Path(out).glob('seed_*/*.jsonl')}

def recover(out,wanted):
    out=Path(out)
    for name,info in wanted.items():
        if not (out/name).exists() and info['bytes']:raise ValueError('Missing committed log')
    for p in out.glob('seed_*/*.jsonl'):
        rel=str(p.relative_to(out));info=wanted.get(rel,{'bytes':0,'sha256':hashlib.sha256(b'').hexdigest()});data=p.read_bytes();n=info['bytes']
        if len(data)<n or hashlib.sha256(data[:n]).hexdigest()!=info['sha256']:raise ValueError('Committed log prefix changed')
        if len(data)>n:
            target=out/'interrupted_attempts'/str(time.time_ns())/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data[n:]);p.write_bytes(data[:n])

def backup(out,target):
    out,target=Path(out).resolve(),Path(target).resolve();separate(target,out)
    target.mkdir(parents=True,exist_ok=True);owner=target/'BACKUP_OWNER.json';freeze=digest(out/'FREEZE.json')
    if owner.exists():
        if read(owner)['freeze_sha256']!=freeze:raise ValueError('Backup folder belongs to another study')
    elif any(target.iterdir()):raise ValueError('Backup folder must initially be empty')
    else:atomic(owner,{'freeze_sha256':freeze})
    path=target/f'{time.time_ns()}.zip';temp=path.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and not p.name.startswith('.'):z.write(p,str(p.relative_to(out)))
    os.replace(temp,path);sha=digest(path)
    if digest(path)!=sha:raise RuntimeError('Backup readback changed')
    atomic(target/'LATEST.json',{'snapshot':path.name,'sha256':sha,'bytes':path.stat().st_size})
    for p in sorted(target.glob('*.zip'))[:-2]:p.unlink()

def next_resume_name(state, seed):
    current=(state or {}).get('checkpoint',{}).get('relative_path','')
    return 'resume_1.pt' if current==f'seed_{seed}/resume_0.pt' else 'resume_0.pt'

def independent_decimal(raw):
    if not raw:return None
    sign=-1 if raw.startswith('-') else 1
    unsigned=raw[1:] if raw[0] in '+-' else raw
    if unsigned.count('.')>1:return None
    pieces=unsigned.split('.');whole=pieces[0];fraction=pieces[1] if len(pieces)==2 else ''
    if whole:
        if ',' in whole:
            if re.fullmatch(r'[0-9]{1,3}(?:,[0-9]{3})+',whole) is None:return None
        elif re.fullmatch(r'[0-9]+',whole) is None:return None
    elif len(pieces)!=2 or not fraction:return None
    if re.fullmatch(r'[0-9]*',fraction) is None:return None
    d=10**len(fraction)
    return Fraction(sign*(int(whole.replace(',','') or '0')*d+int(fraction or '0')),d)

def independent_score(text,gold,truncated):
    full=str(text);lines=full.strip().splitlines();last=lines[-1].strip() if lines else ''
    marked=independent_decimal(last[4:].lstrip(' \t')) if last.startswith('####') else None
    value=marked if marked is not None else independent_decimal(last)
    formatted=marked is not None and full.count('####')==1
    numeric=value is not None and value==Fraction(str(gold)) and not truncated
    return {'format_ok':bool(formatted),'numeric_correct':bool(numeric),'strict_correct':bool(formatted and numeric)}

def build_checkpoint_index(out,seeds=SEEDS):
    out=Path(out);rows=[]
    for seed in seeds:
        for t in range(0,61,10):
            rel=f'seed_{seed}/extra_{t:06d}.pt';path=out/rel;meta=read(out/f'seed_{seed}/extra_{t:06d}.json')
            if digest(path)!=meta['source_sha256']:raise ValueError('Immutable checkpoint changed')
            rows.append({'checkpoint_id':f'{seed}/rollback_matched95/{t}','history_id':seed,'arm':'rollback_matched95',
                'path':rel,'source_checkpoint_path':rel,'sha256':digest(path),'source_sha256':digest(path),
                'bytes':path.stat().st_size,'retained_rounds':35+t,'intervention_round':t})
    atomic(out/'checkpoint_index.json',rows);return rows

def validate_rounds(out,config,schedules,training):
    all_metrics=[];all_rollouts=[]
    for seed in config['seeds']:
        root=Path(out)/f'seed_{seed}'
        metrics=[json.loads(x) for x in (root/'training_metrics.jsonl').read_text().splitlines()]
        rows=[json.loads(x) for x in (root/'training_rollouts.jsonl').read_text().splitlines()]
        if [r['extra_round'] for r in metrics]!=list(range(1,61)):raise ValueError('Missing or duplicate round metrics')
        if len(rows)!=3840:raise ValueError('Missing or duplicate rollout coverage')
        for t in range(1,61):
            part=[r for r in rows if r['extra_round']==t];entry=schedules[str(seed)][t-1];m=metrics[t-1]
            if {(r['prompt_index'],r['sample_index']) for r in part}!={(i,j) for i in range(8) for j in range(8)} or len(part)!=64:raise ValueError('Rollout identity coverage differs')
            if any(r['task_id']!=entry['task_ids'][r['prompt_index']] or r['reward']!=float(r['strict_correct']) or r['seed']!=seed for r in part):raise ValueError('Training identity or exact reward differs')
            for row in part:
                reference=training[entry['indices'][row['prompt_index']]]
                if any(row.get(k)!=reference[k] for k in ['task_id','prompt','gold','operands_cents']):raise ValueError('Training question/gold differs from frozen source')
                if type(row.get('truncated')) is not bool:raise ValueError('Nonboolean truncation flag')
                fresh=independent_score(row['text'],row['gold'],row['truncated'])
                if any(type(row.get(k)) is not bool or row[k]!=v for k,v in fresh.items()):raise ValueError('Independent raw-text scoring mismatch')
                if row['reward']!=float(fresh['strict_correct']):raise ValueError('Independent exact reward mismatch')
            expected_update=any(len({r['reward'] for r in part if r['prompt_index']==i})>1 for i in range(8))
            if type(m.get('optimizer_updated')) is not bool or m['optimizer_updated']!=expected_update:raise ValueError('Update flag differs from reward advantages')
            if m['task_ids']!=entry['task_ids'] or m['data_cursor']!=280+t*8 or m['retained_rounds']!=35+t:raise ValueError('Training depth/cursor differs')
            if m['generation_seed']!=entry['generation_seed'] or m['update_seed']!=entry['update_seed']:raise ValueError('RNG schedule differs')
        all_metrics+=metrics;all_rollouts+=rows
    return {'round_records':len(all_metrics),'training_responses':len(all_rollouts),'actual_updates':sum(int(r['optimizer_updated']) for r in all_metrics),
            'generated_tokens':sum(r['generated_tokens'] for r in all_metrics),'status':'passed','independent_raw_text_scoring':True,'input_sha256':{str(p.relative_to(Path(out))):digest(p) for p in Path(out).glob('seed_*/*.jsonl')}}

def completion_verified(out):
    out=Path(out)
    try:
        m=read(out/'manifest.json')
        if m.get('status')!='training_completed_pending_evaluation':return False
        if m.get('training_audit_sha256')!=digest(out/'training_audit.json') or m.get('checkpoint_index_sha256')!=digest(out/'checkpoint_index.json'):return False
        a=read(out/'training_audit.json')
        return a.get('status')=='passed' and a.get('freeze_sha256')==digest(out/'FREEZE.json') and all(digest(out/name)==sha for name,sha in a['input_sha256'].items())
    except (OSError,KeyError,ValueError):return False

def run(prepared,original,late,out,qualification,backup_root,max_hours=6.):
    if not math.isfinite(max_hours) or max_hours<=0:raise ValueError('Positive finite per-invocation wall budget required')
    prepared,original,late,out=map(lambda p:Path(p).resolve(),(prepared,original,late,out));separate(out,prepared,original,late,Path(qualification).parent)
    check(prepared,original,late);q=read(qualification);freeze=digest(prepared/'FREEZE.json')
    if q.get('status')!='passed' or q.get('freeze_sha256')!=freeze or q.get('fresh_holdout_calls')!=0 or q.get('actual_discarded_updates')!=1 or q.get('complete_restore_verified') is not True:raise ValueError('Passed qualification for this exact freeze required')
    if not backup_root:raise ValueError('Dedicated persistent backup required')
    out.mkdir(parents=True,exist_ok=True);import fcntl
    lock=(out/'.run.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        state=read(out/'resume.json') if (out/'resume.json').exists() else None
        if state:
            if state['freeze_sha256']!=freeze:raise ValueError('Resume freeze differs')
            recover(out,state['logs'])
            if state['status']=='training_completed_pending_evaluation' and completion_verified(out):
                backup(out,backup_root);return read(out/'manifest.json')
        else:
            if any(p.name!='.run.lock' for p in out.iterdir()):raise ValueError('Output has no committed resume state')
            for name in ['FREEZE.json','config.json','schedule.json']:shutil.copyfile(prepared/name,out/name)
            shutil.copyfile(qualification,out/'qualification.json')
        c=read(prepared/'config.json');b=c['base'];schedules=read(prepared/'schedule.json');training=read(original/'splits.json')['train']
        model,tok,meta=runtime(prepared)
        if meta!=q['runtime']:raise ValueError('Runtime differs from qualification')
        if state and (out/'manifest.json').exists() and read(out/'manifest.json').get('runtime')!=meta:raise ValueError('Resume runtime differs from committed execution')
        from rlvr_recovery.training import generate_rollouts,update_from_rollouts,save_checkpoint,load_checkpoint
        from rlvr_recovery.model import format_prompt,seed_everything
        from rlvr_recovery.evaluator import score
        completed=list(state.get('completed_histories',[])) if state else [];tick_all=time.monotonic()
        manifest={'status':'training_running','scientific_result_status':'not_evaluated','study':c['study'],'freeze_sha256':freeze,'runtime':meta,'completed_histories':completed,'new_training_histories':False}
        atomic(out/'manifest.json',manifest)
        for seed in c['seeds']:
            if seed in completed:continue
            sd=out/f'seed_{seed}';sd.mkdir(exist_ok=True);identity=c['source_lineage'][str(seed)];opt,scheduler=optimizer_for(model,b)
            continuing=state and state.get('active_history')==seed
            if continuing:
                cp=state['checkpoint'];loaded=load_checkpoint(out/cp['relative_path'],model,opt,scheduler=scheduler,expected_sha256=cp['sha256']);done=state['extra_round']
            else:loaded=load_checkpoint(late/identity['path'],model,opt,scheduler=scheduler,expected_sha256=identity['sha256']);done=0
            cursor=loaded['data_cursor'];count=loaded['optimizer_step']
            if cursor!=280+8*done:raise ValueError('Restored depth/cursor does not match declared round')
            def commit(status='training_running',immutable=False):
                nonlocal state
                name=f'extra_{done:06d}.pt' if immutable else next_resume_name(state,seed);dest=sd/name
                if immutable and dest.exists():
                    archive=out/'interrupted_attempts'/str(time.time_ns())/f'seed_{seed}'/name;archive.parent.mkdir(parents=True,exist_ok=True);shutil.move(dest,archive)
                cp=save_checkpoint(dest,model,opt,scheduler=scheduler,data_cursor=cursor,optimizer_step=count,compact=True,
                    extra={'study':c['study'],'seed':seed,'arm':c['arm'],'extra_round':done,'retained_rounds':35+done,'source_sha256':identity['sha256']})
                cp['relative_path']=str(dest.relative_to(out));cp.pop('path',None)
                if immutable:
                    atomic(sd/f'extra_{done:06d}.json',{'history_id':str(seed),'arm':c['arm'],'source_checkpoint_path':cp['relative_path'],
                        'source_sha256':cp['sha256'],'retained_rounds':35+done,'extra_round':done,'optimizer_step':count,'data_cursor':cursor})
                state={'status':status,'freeze_sha256':freeze,'active_history':seed,'extra_round':done,'checkpoint':cp,
                       'completed_histories':list(completed),'logs':offsets(out)}
                atomic(out/'resume.json',state);manifest.update(status=status,active_history=seed,extra_round=done,completed_histories=list(completed));atomic(out/'manifest.json',manifest);backup(out,backup_root)
            if not continuing:commit(immutable=True)
            for t in range(done+1,61):
                if time.monotonic()-tick_all>=max_hours*3600:commit(status='training_paused_wall_budget');return manifest
                entry=schedules[str(seed)][t-1];records=[training[i] for i in entry['indices']]
                if cursor!=entry['initial_cursor'] or [r['task_id'] for r in records]!=entry['task_ids']:raise ValueError('Frozen schedule mismatch')
                seed_everything(entry['generation_seed']);tick=time.monotonic()
                samples=generate_rollouts(model,tok,[format_prompt(tok,r['prompt'],style=b['prompt_style']) for r in records],group_size=8,max_new_tokens=32,generation_batch_size=4)
                generated=time.monotonic()-tick;scores=[score(s['text'],records[s['prompt_index']]['gold'],s['truncated']) for s in samples];rewards=[float(x['strict_correct']) for x in scores]
                seed_everything(entry['update_seed']);tick_update=time.monotonic();metrics=update_from_rollouts(model,samples,rewards,opt,scheduler=scheduler,microbatch_size=1,max_grad_norm=1.)
                update_seconds=time.monotonic()-tick_update;count+=int(metrics['optimizer_updated']);cursor+=8;done=t
                append(sd/'training_rollouts.jsonl',[{**records[s['prompt_index']],**s,**sc,'reward':r,'seed':seed,'arm':c['arm'],'extra_round':t,'retained_rounds':35+t} for s,sc,r in zip(samples,scores,rewards)])
                append(sd/'training_metrics.jsonl',[{**metrics,'seed':seed,'arm':c['arm'],'extra_round':t,'retained_rounds':35+t,'data_cursor':cursor,'optimizer_step':count,'task_ids':entry['task_ids'],
                    'generation_seed':entry['generation_seed'],'update_seed':entry['update_seed'],'generated_tokens':sum(s['generated_tokens'] for s in samples),'generation_seconds':generated,'update_seconds':update_seconds}])
                print(json.dumps({'status':'training_round','history':seed,'extra_round':t,'retained_rounds':35+t,'optimizer_step':count}),flush=True)
                if t==60:completed.append(seed);commit(immutable=True)
                elif t%5==0:commit(immutable=t%10==0)
            state=None
        summary=validate_rounds(out,c,schedules,training);summary.update(audit_source_sha256=digest(__file__),freeze_sha256=freeze);atomic(out/'training_audit.json',summary);index=build_checkpoint_index(out);check(prepared,original,late)
        state=read(out/'resume.json');state['status']='training_completed_pending_evaluation';atomic(out/'resume.json',state)
        manifest.update(status='training_completed_pending_evaluation',training_audit_sha256=digest(out/'training_audit.json'),checkpoint_index_sha256=digest(out/'checkpoint_index.json'),training_audit=summary,completed_utc=now(),checksums={str(p.relative_to(out)):digest(p) for p in out.glob('seed_*/*.jsonl')})
        atomic(out/'manifest.json',manifest);backup(out,backup_root);return manifest
    finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','check','qualify','run'])
    for name in ['original','late','prepared','core','out','qualification','backup-root']:p.add_argument('--'+name,type=Path)
    p.add_argument('--max-hours',type=float,default=6.);a=p.parse_args()
    required=['original','late']+(['core','out'] if a.mode=='prepare' else ['prepared'])+(['out'] if a.mode=='qualify' else [])+(['out','qualification','backup_root'] if a.mode=='run' else [])
    for key in required:
        if getattr(a,key) is None:p.error('--'+key.replace('_','-')+' is required')
    if a.mode=='prepare':result=prepare(a.original,a.late,a.core,a.out)
    elif a.mode=='check':result={'status':'inputs_verified','freeze':check(a.prepared,a.original,a.late)}
    elif a.mode=='qualify':result=qualify(a.prepared,a.original,a.late,a.out)
    else:result=run(a.prepared,a.original,a.late,a.out,a.qualification,a.backup_root,a.max_hours)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
