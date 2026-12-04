# Adapted from the separately frozen 0.5B v2 implementation. New 1.5B inputs and receipts are mandatory.
"""Run the frozen five-arm component study. Importing this file makes no model calls."""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, sys, tempfile, time, zipfile
from datetime import datetime, timezone
from pathlib import Path
from prepare_component_repair import sha, read_json, MODEL, REVISION, SEEDS, expected_source_config, safe_rel, private_output

def atomic_json(path, obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)

def append(path,row):
    append_many(path,[row])

def append_many(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:
        for row in rows:f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
        f.flush();os.fsync(f.fileno())

def backup(root,target):
    root,target=Path(root).resolve(),Path(target).resolve()
    if root==target or root in target.parents:raise ValueError('Backup must be outside the run')
    target.mkdir(parents=True,exist_ok=True);identity=sha(root/'FREEZE.json');marker=target/'BACKUP_OWNER.json'
    if marker.exists():
        if read_json(marker).get('freeze_sha256')!=identity:raise ValueError('Backup belongs to another freeze')
    elif any(target.iterdir()):raise ValueError('New backup folder must be empty')
    else:atomic_json(marker,{'freeze_sha256':identity})
    current=read_json(root/'resume.json');active=current.get('checkpoint',{}).get('relative_path')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');final=target/(stamp+'.zip')
    temp=target/('.'+stamp+'.zip.tmp')
    try:
        with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for p in sorted(root.rglob('*')):
                if not p.is_file() or p.name.startswith('.'):continue
                rel=str(p.relative_to(root))
                if p.suffix=='.pt' and p.name!='final.pt' and rel!=active:continue
                z.write(p,rel)
        digest=sha(temp);size=temp.stat().st_size;os.replace(temp,final)
        if sha(final)!=digest:raise RuntimeError('Persistent backup readback mismatch')
        receipt={'snapshot':final.name,'bytes':size,'sha256':digest,'committed_sequence':current['sequence'],
                 'completed_branches':current['completed_branches'],'status':current['status']}
        atomic_json(target/'LATEST.json',receipt)
        for old in sorted(target.glob('*.zip'))[:-2]:old.unlink()
        return receipt
    finally:
        if temp.exists():temp.unlink()

def check_frozen(prepared,source_run):
    prepared,source_run=Path(prepared),Path(source_run);f=read_json(prepared/'FREEZE.json')
    if f.get('stage')!='source_bound_repair' or f.get('model_id')!=MODEL or f.get('revision')!=REVISION:
        raise ValueError('Wrong 1.5B repair freeze')
    if sha(prepared/'DESIGN_FREEZE.json')!=f['design_freeze_sha256']:raise ValueError('Pre-source design binding changed')
    for name,digest in read_json(prepared/'DESIGN_FREEZE.json')['files'].items():
        if sha(prepared/safe_rel(name))!=digest:raise ValueError('Pre-source design changed: '+name)
    config=read_json(prepared/'study_config.json');base=config['original_training_config']
    for name,value in expected_source_config().items():
        if base.get(name)!=value:raise ValueError('Wrong fresh-source setting: '+name)
    if config.get('seeds')!=SEEDS or config.get('eval_generation_batch_size')!=16:raise ValueError('Wrong fixed repair settings')
    audit=read_json(source_run/'source_collection_audit.json')
    if (audit.get('status')!='passed' or audit.get('error_count')!=0 or
        audit.get('model_id')!=MODEL or audit.get('revision')!=REVISION or audit.get('seeds')!=SEEDS or
        audit.get('actual_rounds')!=375 or audit.get('actual_training_responses')!=24000 or audit.get('actual_monitoring_responses')!=576 or
        audit.get('repair_design_freeze_sha256')!=f['design_freeze_sha256']):raise ValueError('Fresh source audit is incompatible')
    for name,field in [('study_config.json','config_sha256'),('holdout.json','holdout_sha256'),
                       ('future_schedule.json','schedule_sha256'),('excluded_operand_pairs.json','exclusions_sha256'),
                       ('source_checkpoint_identity.json','identity_sha256')]:
        if sha(prepared/name)!=f[field]:raise ValueError(f'Frozen input changed: {name}')
    for name,digest in f['source_hashes'].items():
        if sha(prepared/'source_bundle'/name)!=digest:raise ValueError(f'Frozen source changed: {name}')
        active=Path(__file__).parent/name
        if name.endswith('.py') and (not active.is_file() or sha(active)!=digest):raise ValueError(f'Active source differs: {name}')
    for name,digest in f['core_source_hashes'].items():
        if sha(prepared/'core_bundle/src/rlvr_recovery'/name)!=digest:raise ValueError(f'Core changed: {name}')
    for name,info in f['source_files'].items():
        p=source_run/name
        if not p.is_file() or p.stat().st_size!=info['bytes'] or sha(p)!=info['sha256']:
            raise ValueError(f'Immutable source input changed: {name}')
    return f

def offsets(out):return {str(p.relative_to(out)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in out.glob('seed_*/*.jsonl')}

def recover_logs(out,wanted):
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    for p in out.glob('seed_*/*.jsonl'):
        name=str(p.relative_to(out));info=wanted.get(name,{'bytes':0,'sha256':hashlib.sha256(b'').hexdigest()})
        data=p.read_bytes();n=info['bytes']
        if len(data)<n or hashlib.sha256(data[:n]).hexdigest()!=info['sha256']:raise ValueError('Committed log prefix changed')
        if len(data)>n:
            dest=out/'interrupted_attempts'/stamp/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data[n:])
            with p.open('r+b') as f:f.truncate(n)
    for name,info in wanted.items():
        if info['bytes'] and not (out/name).is_file():raise ValueError('Committed log is missing')

def trainable_digest(model):
    import torch
    h=hashlib.sha256()
    for name,p in sorted(model.named_parameters()):
        if p.requires_grad:
            h.update(name.encode()+b'\0');h.update(str((tuple(p.shape),p.dtype)).encode()+b'\0')
            h.update(p.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def tensor_tree_digest(value):
    import torch
    h=hashlib.sha256()
    def visit(v):
        if torch.is_tensor(v):
            h.update(str((tuple(v.shape),v.dtype)).encode()+b'\0')
            h.update(v.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v,dict):
            for key in sorted(v,key=repr):h.update(repr(key).encode()+b'\0');visit(v[key])
        elif isinstance(v,(tuple,list)):
            h.update(type(v).__name__.encode()+b'\0')
            for item in v:visit(item)
        else:h.update(repr(v).encode()+b'\0')
    visit(value);return h.hexdigest()

def initialize_arm(model,source,expected,mode,base):
    import torch
    from rlvr_recovery.training import load_checkpoint
    def fresh():return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=base['learning_rate'],weight_decay=0)
    if sha(source)!=expected:raise ValueError('Checkpoint hash differs before deserialization')
    payload=torch.load(source,map_location='cpu',weights_only=False)
    names=[name for name,p in model.named_parameters() if p.requires_grad]
    if payload.get('model_format')!='compact_lora' or list(payload['model']['trainable_parameters'])!=names:
        raise ValueError('Optimizer parameter-name ordering is not the saved model ordering')
    groups=payload['optimizer']['param_groups']
    if len(groups)!=1 or groups[0]['params']!=list(range(len(names))):
        raise ValueError('Unexpected optimizer parameter identity layout')
    for index,state in payload['optimizer']['state'].items():
        parameter=payload['model']['trainable_parameters'][names[index]]
        for field in ['exp_avg','exp_avg_sq']:
            if state[field].shape!=parameter.shape or state[field].dtype!=parameter.dtype:
                raise ValueError('Adam moments do not match the parameter layout')
    optimizer=fresh()
    for key in ['betas','eps','weight_decay','amsgrad','maximize']:
        if optimizer.param_groups[0][key]!=groups[0][key]:raise ValueError(f'Adam hyperparameter differs: {key}')
    del payload
    old_scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.0)
    loaded=load_checkpoint(source,model,optimizer,scheduler=old_scheduler,expected_sha256=expected)
    source_step=int(loaded['optimizer_step'])
    if mode=='reset':optimizer=fresh();optimizer_step=0
    elif mode=='keep':optimizer_step=source_step
    else:raise ValueError('Unknown optimizer policy')
    for group in optimizer.param_groups:group['lr']=base['learning_rate'];group['initial_lr']=base['learning_rate']
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.0)
    if mode=='reset' and optimizer.state:raise ValueError('Fresh optimizer contains inherited moments')
    info={'source_optimizer_step':source_step,'initial_optimizer_step':optimizer_step,
          'source_data_cursor':int(loaded['data_cursor']),'future_data_cursor':0,
          'optimizer_state_entries':len(optimizer.state),'optimizer_policy':mode,
          'scheduler_policy':'new_constant_1.0','trainable_parameters_sha256':trainable_digest(model)}
    return optimizer,scheduler,optimizer_step,info

def setup_model(prepared,source_run):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    sys.path.insert(0,str(Path(prepared)/'core_bundle/src'))
    import torch
    from rlvr_recovery.model import load_model,seed_everything
    config=read_json(Path(prepared)/'study_config.json');base=config['original_training_config']
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or 'T4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('The frozen study requires one T4 GPU')
    original=read_json(Path(source_run)/'manifest.json')
    torch.set_num_threads(original.get('runtime',{}).get('torch_num_threads',torch.get_num_threads()))
    seed_everything(config['seeds'][0])
    model,tokenizer,metadata=load_model(base['model_id'],revision=base['revision'],device='cuda',lora_rank=base['lora_rank'])
    if metadata.get('model_id')!=MODEL or metadata.get('revision')!=REVISION or metadata.get('dtype')!='float32':raise ValueError('Resolved model differs')
    return model,tokenizer,metadata

def qualify(prepared,source_run,out):
    """Measure frozen technical work on old development questions; discard all updates."""
    prepared,source_run,out=map(lambda p:Path(p).resolve(),(prepared,source_run,out))
    check_frozen(prepared,source_run)
    private_output(out)
    if out.exists():raise ValueError('Qualification output already exists; do not overwrite a failed receipt')
    out.mkdir(parents=True);receipt={'status':'running','freeze_sha256':sha(prepared/'FREEZE.json'),
        'fresh_holdout_calls':0,'qualification_updates_discarded':True,'started_utc':datetime.now(timezone.utc).isoformat()}
    atomic_json(out/'qualification.json',receipt)
    try:
        model,tokenizer,metadata=setup_model(prepared,source_run)
        from rlvr_recovery.model import format_prompt,seed_everything
        from rlvr_recovery.training import generate_rollouts,update_from_rollouts,save_checkpoint,load_checkpoint,_rng_state
        from rlvr_recovery.evaluator import score
        config=read_json(prepared/'study_config.json');base=config['original_training_config']
        lineage=read_json(prepared/'source_checkpoint_identity.json');dev=read_json(source_run/'splits.json')['dev'][:32]
        if len(dev)!=32:raise ValueError('Expected 32 old development records')
        # Every declared source/optimizer combination must load successfully. No outcome selects arms.
        initializations=[];paired={}
        for seed in config['seeds']:
            for branch in config['branches']:
                item=lineage[f'{seed}/{branch}'];optimizer,scheduler,count,info=initialize_arm(model,source_run/item['path'],item['sha256'],item['optimizer'],base)
                initializations.append({'seed':seed,'branch':branch,**info})
                sourcekey=(seed,item['source']);previous=paired.setdefault(sourcekey,info['trainable_parameters_sha256'])
                if previous!=info['trainable_parameters_sha256']:raise ValueError('Keep/reset initial policy differs')
        # Timing uses the same declared branch regardless of any scores.
        item=lineage['21173/faulty_keep'];optimizer,scheduler,count,info=initialize_arm(model,source_run/item['path'],item['sha256'],'keep',base)
        prompts=[format_prompt(tokenizer,r['prompt'],style=base['prompt_style']) for r in dev]
        t=time.monotonic();rows=generate_rollouts(model,tokenizer,prompts,group_size=1,max_new_tokens=32,
                generation_batch_size=1,do_sample=False);eval_seconds=time.monotonic()-t
        for row in rows:
            r=dev[row['prompt_index']];append(out/'old_development_evaluation.jsonl',{**r,**row,**score(row['text'],r['gold'],row['truncated'])})
        t=time.monotonic();wide_rows=generate_rollouts(model,tokenizer,prompts,group_size=1,max_new_tokens=32,
                generation_batch_size=16,do_sample=False);wide_eval_seconds=time.monotonic()-t
        if len(wide_rows)!=32:raise ValueError('Batch16 qualification response count differs')
        for row in wide_rows:
            index=row['prompt_index'];reference=rows[index];r=dev[index]
            fresh_score=score(row['text'],r['gold'],row['truncated'])
            reference_score=score(reference['text'],r['gold'],reference['truncated'])
            append(out/'old_development_evaluation_batch16.jsonl',{**r,**row,**fresh_score})
            fields=['text','response_ids','input_ids','truncated','generated_tokens','finish_reason']
            if any(row[name]!=reference[name] for name in fields) or fresh_score!=reference_score:
                raise ValueError('Batch16 differs from batch1 on old development responses; no fallback or fresh evaluation is permitted')
        before_update_policy=trainable_digest(model)
        training_responses=0;generation_seconds=0.0;update_seconds=0.0;qualification_rounds=[]
        metrics={'optimizer_updated':False}
        for group_index in range(4):
            fixed_dev=dev[group_index*8:(group_index+1)*8]
            fixed_prompts=prompts[group_index*8:(group_index+1)*8]
            seed_everything(config['qualification_generation_seeds'][group_index]);t=time.monotonic()
            samples=generate_rollouts(model,tokenizer,fixed_prompts,group_size=8,max_new_tokens=32,generation_batch_size=4)
            sampled_seconds=time.monotonic()-t;generation_seconds+=sampled_seconds
            scored=[score(row['text'],fixed_dev[row['prompt_index']]['gold'],row['truncated']) for row in samples]
            rewards=[float(x['strict_correct']) for x in scored]
            seed_everything(config['qualification_update_seeds'][group_index]);t=time.monotonic()
            metrics=update_from_rollouts(model,samples,rewards,optimizer,scheduler=scheduler,microbatch_size=1)
            updated_seconds=time.monotonic()-t;update_seconds+=updated_seconds;training_responses+=len(samples)
            for row,sc,reward in zip(samples,scored,rewards):
                append(out/'old_development_training.jsonl',{**fixed_dev[row['prompt_index']],**row,**sc,'reward':reward,'qualification_group':group_index})
            qualification_rounds.append({'group':group_index,'responses':len(samples),'generation_seconds':sampled_seconds,
                'update_seconds':updated_seconds,'optimizer_updated':bool(metrics['optimizer_updated'])})
            if metrics['optimizer_updated']:break
        receipt.update({'old_development_training_responses':training_responses,'qualification_rounds':qualification_rounds})
        if not metrics['optimizer_updated']:
            raise RuntimeError('None of the four fixed development groups produced an actual update; no replacement or synthesized reward is allowed.')
        expected_policy=trainable_digest(model)
        if expected_policy==before_update_policy:raise RuntimeError('An invoked optimizer update did not change trainable tensors')
        expected_rng=_rng_state();expected_entries=len(optimizer.state)
        expected_optimizer=tensor_tree_digest(optimizer.state_dict());expected_scheduler=tensor_tree_digest(scheduler.state_dict())
        t=time.monotonic();cp=save_checkpoint(out/'discarded_qualification_state.pt',model,optimizer,scheduler=scheduler,
                data_cursor=8,optimizer_step=count+int(metrics['optimizer_updated']),extra={'technical_qualification_only':True},compact=True)
        checkpoint_seconds=time.monotonic()-t
        # Deliberately disturb this disposable state, then prove complete checkpoint restoration.
        import torch,numpy as np
        with torch.no_grad():
            next(p for p in model.parameters() if p.requires_grad).add_(0.125)
        optimizer.state.clear();scheduler.last_epoch+=7
        optimizer.param_groups[0]['lr']*=0.5
        seed_everything(2026120293)
        loaded=load_checkpoint(out/'discarded_qualification_state.pt',model,optimizer,scheduler=scheduler,expected_sha256=cp['sha256'])
        actual_rng=_rng_state()
        rng_equal=(expected_rng['python']==actual_rng['python'] and
            expected_rng['numpy'][0]==actual_rng['numpy'][0] and np.array_equal(expected_rng['numpy'][1],actual_rng['numpy'][1]) and
            expected_rng['numpy'][2:]==actual_rng['numpy'][2:] and torch.equal(expected_rng['torch'],actual_rng['torch']) and
            len(expected_rng['cuda'])==len(actual_rng['cuda']) and all(torch.equal(a,b) for a,b in zip(expected_rng['cuda'],actual_rng['cuda'])))
        if (trainable_digest(model)!=expected_policy or not rng_equal or len(optimizer.state)!=expected_entries or
                tensor_tree_digest(optimizer.state_dict())!=expected_optimizer or tensor_tree_digest(scheduler.state_dict())!=expected_scheduler or
                loaded['data_cursor']!=8 or loaded['optimizer_step']!=count+1):
            raise RuntimeError('Disposable post-update checkpoint did not restore exactly')
        estimate=450*(generation_seconds/len(qualification_rounds)+qualification_rounds[-1]['update_seconds'])+46080*wide_eval_seconds/32+105*checkpoint_seconds
        receipt.update({'status':'passed','runtime':metadata,'initializations':initializations,
            'old_development_greedy_responses':len(rows)+len(wide_rows),'old_development_training_responses':training_responses,
            'actual_discarded_optimizer_updates':int(metrics['optimizer_updated']),'trainable_policy_changed':True, 'eval_batch1_32_seconds':eval_seconds,
            'sample_64_seconds':generation_seconds/len(qualification_rounds),'update_64_seconds':qualification_rounds[-1]['update_seconds'],'qualification_rounds':qualification_rounds,
            'checkpoint_seconds':checkpoint_seconds,'discarded_checkpoint':cp,
            'eval_batch16_32_seconds':wide_eval_seconds,'batch16_equivalence_verified':True,'batch16_comparisons':32,
            'batch_equivalence_scope':'32 old development questions at batches1 and16 at faulty source21173 only; not universal invariance',
            'post_update_restore_verified':True,'qualification_optimizer_update_verified':True,
            'rough_total_seconds':estimate,'planning_seconds_with_50pct_margin':1.5*estimate,
            'timing_limit':'One old-development round; update density and completion length can differ. Load/export overhead extra.',
            'completed_utc':datetime.now(timezone.utc).isoformat()})
        import torch
        receipt['gpu_memory']={'allocated_peak_bytes':torch.cuda.max_memory_allocated(),
            'reserved_peak_bytes':torch.cuda.max_memory_reserved(),'total_bytes':torch.cuda.get_device_properties(0).total_memory}
    except BaseException as exc:
        receipt.update({'status':'failed','error':repr(exc)});atomic_json(out/'qualification.json',receipt);raise
    atomic_json(out/'qualification.json',receipt);return receipt

def run(prepared,source_run,out,qualification,max_hours=6.0,backup_root=None):
    prepared,source_run,out=map(lambda p:Path(p).resolve(),(prepared,source_run,out));qualification=Path(qualification).resolve()
    frozen=check_frozen(prepared,source_run);config=read_json(prepared/'study_config.json');base=config['original_training_config']
    q=read_json(qualification)
    private_output(out)
    if backup_root:private_output(backup_root)
    if not backup_root:raise ValueError('A dedicated persistent backup folder is required')
    if q.get('status')!='passed' or q.get('freeze_sha256')!=sha(prepared/'FREEZE.json') or q.get('fresh_holdout_calls')!=0:
        raise ValueError('A passed qualification for this exact freeze is required')
    if q.get('post_update_restore_verified') is not True or q.get('qualification_optimizer_update_verified') is not True or q.get('trainable_policy_changed') is not True:
        raise ValueError('Actual update and complete post-update restore must be qualified')
    if q.get('batch16_equivalence_verified') is not True or q.get('batch16_comparisons')!=32:
        raise ValueError('Batch16 exact old-development equivalence must be qualified')
    for p in [prepared,source_run,qualification.parent]:
        if out==p or p in out.parents or out in p.parents:raise ValueError('Run output must be separate from immutable inputs and qualification')
    out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/'.run.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=None
    if (out/'resume.json').exists():
        state=read_json(out/'resume.json')
        if state['freeze_sha256']!=sha(prepared/'FREEZE.json'):raise ValueError('Resume freeze differs')
        recover_logs(out,state['logs'])
        if state['status']=='completed':
            expected={f'{s}/{b}' for s in config['seeds'] for b in config['branches']}
            if set(state['completed_branches'])!=expected:raise ValueError('Completed marker lacks all branches')
            finished=read_json(out/'manifest.json')
            finished.update({'status':'completed','completed_branches':state['completed_branches'],
                'checksums':{str(p.relative_to(out)):sha(p) for p in out.glob('seed_*/*.jsonl')}})
            atomic_json(out/'manifest.json',finished);backup(out,backup_root);return finished
    elif any(p.name!='.run.lock' for p in out.iterdir()):raise ValueError('Nonempty output lacks committed resume state')
    else:
        for name in ['FREEZE.json','DESIGN_FREEZE.json','design_config.json','source_prompt_inventory.json','study_config.json','holdout.json','future_schedule.json','excluded_operand_pairs.json','source_checkpoint_identity.json']:
            shutil.copyfile(prepared/name,out/name)
        shutil.copytree(prepared/'source_bundle',out/'source_bundle');shutil.copytree(prepared/'core_bundle',out/'core_bundle')
        shutil.copyfile(qualification,out/'qualification.json')
        state={'status':'initializing','sequence':-1,'freeze_sha256':sha(prepared/'FREEZE.json'),
               'active_branch':None,'completed_branches':[],'logs':{},'checkpoint':None}
        atomic_json(out/'resume.json',state)
    holdout=read_json(prepared/'holdout.json');schedule=read_json(prepared/'future_schedule.json');lineage=read_json(prepared/'source_checkpoint_identity.json')
    training=read_json(source_run/'splits.json')['train'];completed=list(state.get('completed_branches',[])) if state else []
    sequence=state.get('sequence',-1) if state else -1;started=time.monotonic()
    model,tokenizer,runtime=setup_model(prepared,source_run)
    if runtime!=q['runtime']:raise ValueError('Runtime differs from passed qualification')
    from rlvr_recovery.model import format_prompt,seed_everything
    from rlvr_recovery.training import generate_rollouts,update_from_rollouts,save_checkpoint,load_checkpoint,_rng_state,_restore_rng
    from rlvr_recovery.evaluator import score
    import torch
    manifest={'status':'running','study':config['study'],'runtime':runtime,'freeze_sha256':sha(prepared/'FREEZE.json'),
              'new_training_histories':True,'new_training_histories_note':'Sources were newly generated under the pre-source design; these descendants are not additional independent histories.','completed_branches':completed,'expected_training_records':28800,
              'expected_evaluation_records':46080,'expected_round_records':450}
    atomic_json(out/'manifest.json',manifest)
    for seed in config['seeds']:
        sd=out/f'seed_{seed}';sd.mkdir(exist_ok=True)
        for branch in config['branches']:
            identity=f'{seed}/{branch}'
            if identity in completed:continue
            item=lineage[identity];bd=sd/branch;bd.mkdir(exist_ok=True)
            optimizer,scheduler,optimizer_step,info=initialize_arm(model,source_run/item['path'],item['sha256'],item['optimizer'],base)
            round_done=0;evaluated=set()
            if state and state.get('active_branch')==identity:
                cp=state['checkpoint'];loaded=load_checkpoint(out/cp['relative_path'],model,optimizer,scheduler=scheduler,expected_sha256=cp['sha256'])
                round_done=state['followup_round'];evaluated=set(state['evaluated_rounds']);optimizer_step=loaded['optimizer_step']
            else:atomic_json(bd/'initialization.json',{'seed':seed,'branch':branch,**item,**info})
            def commit(status='running',final=False):
                nonlocal sequence,state
                sequence+=1;slot=bd/('final.pt' if final else f'resume_{sequence%2}.pt')
                cp=save_checkpoint(slot,model,optimizer,scheduler=scheduler,data_cursor=round_done*8,optimizer_step=optimizer_step,
                    extra={'branch':branch,'seed':seed,'followup_round':round_done,'schedule_sha256':frozen['schedule_sha256']},compact=True)
                cp['relative_path']=str(slot.relative_to(out))
                state={'status':status,'sequence':sequence,'freeze_sha256':sha(prepared/'FREEZE.json'),
                       'active_branch':identity,'followup_round':round_done,'evaluated_rounds':sorted(evaluated),
                       'checkpoint':cp,'completed_branches':list(completed),'logs':offsets(out)}
                atomic_json(out/'resume.json',state)
                manifest.update({'status':status,'completed_branches':list(completed),'active_branch':identity,'followup_round':round_done})
                atomic_json(out/'manifest.json',manifest)
                backup(out,backup_root)
            def evaluate(t):
                records=holdout['addition']+(holdout['subtraction'] if t in [0,30] else [])
                rng=_rng_state();tick=time.monotonic()
                try:
                    prompts=[format_prompt(tokenizer,r['prompt'],style=base['prompt_style']) for r in records]
                    rows=generate_rollouts(model,tokenizer,prompts,group_size=1,max_new_tokens=32,
                        generation_batch_size=config['eval_generation_batch_size'],do_sample=False)
                    pending=[]
                    for sample in rows:
                        r=records[sample['prompt_index']];sc=score(sample['text'],r['gold'],sample['truncated'])
                        pending.append({**r,**sample,**sc,'seed':seed,'branch':branch,'followup_round':t})
                    append_many(sd/'evaluation.jsonl',pending)
                finally:_restore_rng(rng)
                evaluated.add(t);append(sd/'evaluation_timing.jsonl',{'seed':seed,'branch':branch,'followup_round':t,
                    'responses':len(records),'seconds':time.monotonic()-tick})
                print(json.dumps({'status':'evaluated','seed':seed,'branch':branch,'round':t,'responses':len(records)}),flush=True)
            if 0 not in evaluated:evaluate(0);commit()
            for t in range(round_done+1,31):
                if time.monotonic()-started>=max_hours*3600:commit(status='paused_wall_budget');return state
                entry=schedule[str(seed)][t-1];records=[training[i] for i in entry['training_indices']]
                if [r['task_id'] for r in records]!=entry['task_ids']:raise ValueError('Future prompt identity mismatch')
                tick=time.monotonic();seed_everything(entry['generation_seed'])
                prompts=[format_prompt(tokenizer,r['prompt'],style=base['prompt_style']) for r in records]
                samples=generate_rollouts(model,tokenizer,prompts,group_size=8,max_new_tokens=32,generation_batch_size=4)
                generated=time.monotonic()-tick
                scores=[score(s['text'],records[s['prompt_index']]['gold'],s['truncated']) for s in samples]
                rewards=[float(s['strict_correct']) for s in scores]
                seed_everything(entry['update_seed']);tick_update=time.monotonic()
                metrics=update_from_rollouts(model,samples,rewards,optimizer,scheduler=scheduler,microbatch_size=1,max_grad_norm=1.0)
                updated=time.monotonic()-tick_update;optimizer_step+=int(metrics['optimizer_updated']);round_done=t
                append_many(sd/'training_rollouts.jsonl',[{**records[sample['prompt_index']],**sample,**sc,
                    'seed':seed,'branch':branch,'followup_round':t,'reward':reward}
                    for sample,sc,reward in zip(samples,scores,rewards)])
                append(sd/'training_metrics.jsonl',{**metrics,'seed':seed,'branch':branch,'followup_round':t,
                    'generation_seed':entry['generation_seed'],'update_seed':entry['update_seed'],
                    'task_ids':entry['task_ids'],'optimizer_step':optimizer_step,'schedule_cursor':t*8,
                    'generated_tokens':sum(s['generated_tokens'] for s in samples),
                    'generation_seconds':generated,'update_seconds':updated,'elapsed_seconds':time.monotonic()-tick,
                    'learning_rate':optimizer.param_groups[0]['lr'],'reward_mode':'clean'})
                print(json.dumps({'status':'round','seed':seed,'branch':branch,'round':t,'optimizer_step':optimizer_step}),flush=True)
                if t in [10,20,30]:evaluate(t)
                if t==30:
                    completed.append(identity);commit(final=True)
                elif t%5==0:commit()
    state['status']='completed';state['logs']=offsets(out);atomic_json(out/'resume.json',state)
    manifest.update({'status':'completed','completed_branches':completed,'completed_utc':datetime.now(timezone.utc).isoformat(),
        'checksums':{str(p.relative_to(out)):sha(p) for p in out.glob('seed_*/*.jsonl')}})
    atomic_json(out/'manifest.json',manifest);backup(out,backup_root);return manifest

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['check','qualify','run']);ap.add_argument('--prepared',required=True)
    ap.add_argument('--source-run',required=True);ap.add_argument('--out');ap.add_argument('--qualification');ap.add_argument('--max-hours',type=float,default=6)
    ap.add_argument('--backup-root')
    args=ap.parse_args()
    if args.mode=='check':result={'status':'freeze_verified','files':len(check_frozen(args.prepared,args.source_run)['source_files'])}
    elif args.mode=='qualify':
        if not args.out:ap.error('--out required')
        result=qualify(args.prepared,args.source_run,args.out)
    else:
        if not args.out or not args.qualification:ap.error('--out and --qualification required')
        result=run(args.prepared,args.source_run,args.out,args.qualification,args.max_hours,args.backup_root)
    print(json.dumps(result,sort_keys=True))
