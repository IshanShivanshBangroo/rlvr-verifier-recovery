"""Run a separate, frozen late-repair extension from immutable checkpoints.

Uses the existing audited numerical scorer and on-policy update functions.
The original experiment is never resumed, modified, or relabeled.
"""
from __future__ import annotations
import argparse, contextlib, hashlib, json, os, shutil, sys, tempfile, time, traceback, zipfile
from datetime import datetime, timezone
from pathlib import Path
from prepare_followup import sha


RUNTIME_KEYS = ['python','packages','cuda','gpu','dtype','lora_rank','revision']


def runtime_signature(metadata):
    if any(key not in metadata for key in RUNTIME_KEYS):
        raise ValueError('Required execution runtime field is absent')
    return {key:metadata[key] for key in RUNTIME_KEYS}


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.'+path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name): os.unlink(name)


def append(path, row):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        stream.write(json.dumps(row, sort_keys=True, allow_nan=False)+'\n')
        stream.flush()


def log_offsets(root):
    return {str(p.relative_to(root)): {'bytes':p.stat().st_size,'sha256':sha(p)}
            for p in Path(root).glob('seed_*/*.jsonl')}


def recover_logs(root, expected):
    """Restore committed log prefixes, retaining uncommitted tails as evidence."""
    root = Path(root); archive = root/'interrupted_attempts'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    changes = []
    for path in root.glob('seed_*/*.jsonl'):
        name = str(path.relative_to(root)); want = expected.get(name, {'bytes':0,'sha256':hashlib.sha256(b'').hexdigest()})
        actual = path.read_bytes(); n = want['bytes']
        if len(actual) < n or hashlib.sha256(actual[:n]).hexdigest() != want['sha256']:
            raise ValueError(f'Committed log prefix altered: {name}')
        if len(actual) > n:
            target=archive/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(actual[n:])
            with path.open('r+b') as stream: stream.truncate(n)
            changes.append(name)
    for name, want in expected.items():
        if not (root/name).exists() and want['bytes']:
            raise ValueError(f'Committed log missing: {name}')
    return changes


def check_frozen(prepared, source_run, source_code):
    prepared, source_run, source_code = map(Path, (prepared,source_run,source_code))
    frozen=json.loads((prepared/'FREEZE.json').read_text())
    for name,key in [('study_config.json','config_sha256'),('holdout.json','holdout_sha256')]:
        if sha(prepared/name)!=frozen[key]:raise ValueError(f'Frozen {name} changed')
    for name,digest in frozen.get('followup_source_hashes',{}).items():
        active=Path(__file__).parent/name
        if not active.is_file() or sha(active)!=digest or sha(prepared/'source_bundle'/name)!=digest:
            raise ValueError(f'Frozen follow-up code or protocol changed: {name}')
    if sha(prepared/'excluded_operand_pairs.json')!=frozen['excluded_pairs_sha256']:
        raise ValueError('Frozen excluded operand inventory changed')
    if frozen.get('preflight_sha256') and sha(prepared/'preflight_before_freeze.json')!=frozen['preflight_sha256']:
        raise ValueError('Frozen preflight receipt changed')
    for name,info in frozen['source_files'].items():
        p=source_run/name
        if not p.is_file() or p.stat().st_size!=info['bytes'] or sha(p)!=info['sha256']:
            raise ValueError(f'Original input changed: {name}')
    found={p.name:sha(p) for p in (source_code/'src/rlvr_recovery').glob('*.py')}
    if found!=frozen['core_source_hashes']:raise ValueError('Frozen training source changed')
    return frozen


def backup(root, target):
    """Publish an atomic complete committed snapshot; keep two recent snapshots."""
    if not target:return None
    root,target=Path(root).resolve(),Path(target).resolve()
    if target==root or root in target.parents:
        raise ValueError('Backup target must be outside the run output')
    target.mkdir(parents=True,exist_ok=True)
    identity=sha(root/'FREEZE.json') if (root/'FREEZE.json').exists() else None
    marker=target/'BACKUP_OWNER.json'
    if marker.exists():
        if json.loads(marker.read_text()).get('freeze_sha256')!=identity:
            raise ValueError('Backup target belongs to another frozen study')
    else:
        if any(target.iterdir()):
            raise ValueError('Backup target must be a new dedicated directory')
        atomic_json(marker,{'freeze_sha256':identity,'created_utc':utc()})
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    final=target/f'{stamp}.zip'; temp=target/f'.{stamp}.zip.tmp'
    # Only current resume slots and final states are required; archived interrupted tails remain evidence.
    current=json.loads((root/'resume.json').read_text())
    allowed_slots={current.get('checkpoint',{}).get('relative_path')}
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p.name.startswith('.'):continue
            rel=str(p.relative_to(root))
            if p.suffix=='.pt' and p.name.startswith('resume_state_') and rel not in allowed_slots:continue
            z.write(p,rel)
    os.replace(temp,final)
    receipt={'snapshot':final.name,'sha256':sha(final),'bytes':final.stat().st_size,
             'committed_sequence':current['sequence'],'created_utc':utc()}
    # Read back bytes from persistent storage before accepting this backup.
    if sha(final)!=receipt['sha256']:raise RuntimeError('Backup readback hash differs')
    atomic_json(target/'LATEST.json',receipt)
    old=sorted(target.glob('*.zip'))
    for p in old[:-2]:p.unlink()
    return receipt


def run(prepared, source_run, source_code, out, backup_root=None, max_hours=6.0, preflight_only=False):
    prepared,source_run,source_code,out=map(lambda p:Path(p).resolve(),(prepared,source_run,source_code,out))
    for immutable in [prepared, source_run, source_code]:
        if out==immutable or immutable in out.parents or out in immutable.parents:
            raise ValueError('Output must be separate from frozen preparation, source, and original run')
    frozen=check_frozen(prepared,source_run,source_code)
    config=json.loads((prepared/'study_config.json').read_text());base=config['original_training_config']
    holdout=json.loads((prepared/'holdout.json').read_text())
    original_splits=json.loads((source_run/'splits.json').read_text())
    if len(holdout['addition'])!=config['heldout_per_task'] or len(holdout['subtraction'])!=config['heldout_per_task']:
        raise ValueError('Incomplete frozen holdout')
    sys.path.insert(0,str(source_code/'src'))
    import random, numpy as np, torch
    from rlvr_recovery.model import load_model,format_prompt,seed_everything
    from rlvr_recovery.training import generate_rollouts,update_from_rollouts,load_checkpoint,save_checkpoint,_rng_state,_restore_rng
    from rlvr_recovery.evaluator import score,assign_rewards
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or 'T4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('This protocol requires one T4 GPU')
    # This fresh process must use the same saved execution settings before loading checkpoints.
    source_manifest=json.loads((source_run/'manifest.json').read_text())
    torch.set_num_threads(source_manifest.get('runtime',{}).get('torch_num_threads',torch.get_num_threads()))
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.run.lock').open('a+')
    import fcntl
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    source_digest=sha(__file__)
    state=None
    if (out/'resume.json').exists():
        state=json.loads((out/'resume.json').read_text())
        if state['runner_sha256']!=source_digest or state['freeze_sha256']!=sha(prepared/'FREEZE.json'):
            raise ValueError('Resume runner or frozen study differs')
        if state['status']=='completed':return out
        recover_logs(out,state['logs'])
    elif any(p.name!='.run.lock' for p in out.iterdir()):
        raise ValueError('Nonempty output has no committed resume state')
    else:
        for filename in ['study_config.json','holdout.json','FREEZE.json','excluded_operand_pairs.json']:
            shutil.copyfile(prepared/filename,out/filename)
        shutil.copytree(prepared/'source_bundle',out/'source_bundle')
        if (prepared/'preflight_before_freeze.json').exists():
            shutil.copyfile(prepared/'preflight_before_freeze.json',out/'preflight_before_freeze.json')
    sequence=state['sequence'] if state else -1
    completed=list(state.get('completed_branches',[])) if state else []
    start=time.monotonic();before_elapsed=state.get('elapsed_seconds',0.0) if state else 0.0
    manifest={'status':'running','created_utc':utc(),'study':config['study'],
              'seeds':config['seeds'],'branches':config['branches'],'completed_branches':completed,
              'runner_sha256':source_digest,'freeze_sha256':sha(prepared/'FREEZE.json'),
              'source_run_id':config['source_run_id'],'new_training_seeds':False,
              'maximum_wall_hours':max_hours,'original_inputs_modified':False}
    if (out/'manifest.json').exists():
        prior=json.loads((out/'manifest.json').read_text());manifest['created_utc']=prior['created_utc']
        if 'execution_runtime' in prior:manifest['execution_runtime']=prior['execution_runtime']
    atomic_json(out/'manifest.json',manifest)
    print(json.dumps({'status':'starting','output':str(out),'completed_branches':completed}),flush=True)
    @contextlib.contextmanager
    def preserved_rng():
        saved=_rng_state()
        try:yield
        finally:_restore_rng(saved)
    def timed_generate(records,batch):
        outputs=[];begin=time.monotonic()
        with preserved_rng():
            for offset in range(0,len(records),batch):
                group=records[offset:offset+batch]
                samples=generate_rollouts(model,tokenizer,[format_prompt(tokenizer,r['prompt'],style=base['prompt_style']) for r in group],
                    group_size=1,max_new_tokens=base['eval_max_new_tokens'],generation_batch_size=batch,do_sample=False)
                if len(samples)!=len(group) or {s['prompt_index'] for s in samples}!=set(range(len(group))):
                    raise RuntimeError('Greedy generation coverage mismatch')
                for sample in sorted(samples,key=lambda s:s['prompt_index']):
                    outputs.append((group[sample['prompt_index']],sample))
        return outputs,time.monotonic()-begin
    model=tokenizer=optimizer=scheduler=None
    preflight=(out/'preflight.json').exists()
    try:
        for si,seed in enumerate(config['seeds']):
            remaining=[b for b in config['branches'] if f'{seed}/{b}' not in completed]
            if not remaining:continue
            seed_everything(seed)
            model,tokenizer,meta=load_model(base['model_id'],base['revision'],device='cuda',lora_rank=base['lora_rank'])
            runtime=runtime_signature(meta)
            if frozen.get('preflight_sha256'):
                before_freeze=json.loads((prepared/'preflight_before_freeze.json').read_text())
                if runtime!=runtime_signature(before_freeze['runtime']):
                    raise ValueError('Execution runtime differs from the frozen preflight runtime')
                manifest['preflight_runtime_verified']=True
            if 'execution_runtime' in manifest and runtime!=manifest['execution_runtime']:
                raise ValueError('Resumed or later-seed execution runtime differs')
            manifest['execution_runtime']=runtime;atomic_json(out/'manifest.json',manifest)
            sd=out/f'seed_{seed}';sd.mkdir(exist_ok=True);atomic_json(sd/'model.json',meta)
            optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=base['learning_rate'],weight_decay=0)
            scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.0)
            for branch in config['branches']:
                identity=f'{seed}/{branch}'
                if identity in completed:continue
                lineage=config['source_lineage'][identity];bd=sd/branch;bd.mkdir(exist_ok=True)
                continuing=state is not None and state.get('active_branch')==identity and state.get('checkpoint')
                if continuing:
                    cp=state['checkpoint'];loaded=load_checkpoint(out/cp['relative_path'],model,optimizer,scheduler=scheduler,expected_sha256=cp['sha256'])
                    round_done=state['followup_round'];evaluated=set(state['evaluated_rounds'])
                else:
                    loaded=load_checkpoint(source_run/lineage['path'],model,optimizer,scheduler=scheduler,expected_sha256=lineage['sha256'])
                    round_done=0;evaluated=set()
                cursor=loaded['data_cursor'];optimizer_step=loaded['optimizer_step']
                if not (bd/'lineage.json').exists():
                    atomic_json(bd/'lineage.json',{**lineage,'source_run_id':config['source_run_id'],
                        'initial_data_cursor':cursor,'initial_optimizer_step':optimizer_step,
                        'branch':branch,'seed':seed,'state_source':'full_saved_state','new_rounds':30})
                else:
                    prior_lineage=json.loads((bd/'lineage.json').read_text())
                    if any(prior_lineage.get(k)!=v for k,v in lineage.items()):
                        raise ValueError('Existing branch lineage differs')
                def commit(status='running', final=False):
                    nonlocal sequence,state
                    sequence+=1
                    destination=bd/('final.pt' if final else f'resume_state_{sequence%2}.pt')
                    info=save_checkpoint(destination,model,optimizer,scheduler=scheduler,data_cursor=cursor,
                        optimizer_step=optimizer_step,compact=True,
                        extra={'study':config['study'],'seed':seed,'branch':branch,'followup_round':round_done,
                               'source_run_id':config['source_run_id']})
                    info['relative_path']=str(destination.relative_to(out));info.pop('path',None)
                    state={'status':status,'sequence':sequence,'active_branch':identity,'followup_round':round_done,
                        'evaluated_rounds':sorted(evaluated),'checkpoint':info,'completed_branches':completed,
                        'logs':log_offsets(out),'runner_sha256':source_digest,'freeze_sha256':sha(prepared/'FREEZE.json'),
                        'elapsed_seconds':before_elapsed+time.monotonic()-start,'committed_utc':utc()}
                    atomic_json(out/'resume.json',state)
                    manifest.update(status=status,completed_branches=completed,active_branch=identity,
                                    followup_round=round_done,elapsed_seconds=state['elapsed_seconds'])
                    atomic_json(out/'manifest.json',manifest)
                    receipt=backup(out,backup_root)
                    if receipt:atomic_json(out/'last_backup.json',receipt)
                if not continuing:
                    # A durable source-state commit makes interruption during baseline evaluation resumable.
                    commit()
                if not preflight:
                    # Selection is fixed from old development/training questions, never new heldout outcomes.
                    records=(original_splits['dev']+original_splits['train'])[:64]
                    outputs16,seconds16=timed_generate(records,16)
                    if config['eval_generation_batch_size']==64:
                        outputs64,seconds64=timed_generate(records,64)
                        same=all(a[0]['task_id']==b[0]['task_id']
                                 and all(a[1].get(key)==b[1].get(key) for key in
                                         ['response_ids','text','truncated','finish_reason','generated_tokens'])
                                 and score(a[1]['text'],a[0]['gold'],a[1]['truncated'])
                                     == score(b[1]['text'],b[0]['gold'],b[1]['truncated'])
                                 for a,b in zip(outputs16,outputs64)) and len(outputs16)==len(outputs64)
                    else:same=True;seconds64=None;outputs64=[]
                    atomic_json(out/'preflight.json',{'status':'passed' if same else 'failed','old_question_count':len(records),
                        'declared_eval_batch':config['eval_generation_batch_size'],
                        'question_source':'original dev32 plus first32 training, fixed technical preflight',
                        'question_ids':[r['task_id'] for r in records],
                        'comparison_fields':['response_ids','text','truncated','finish_reason','generated_tokens','all_scorer_fields'],
                        'new_holdout_calls':0,'new_policy_updates':0,'batch16_seconds':seconds16,
                        'batch64_seconds':seconds64,'responses_identical':same,'seed':seed,'checkpoint':lineage,
                        'raw_batch16':[{'task_id':r['task_id'],**s} for r,s in outputs16],
                        'raw_batch64':[{'task_id':r['task_id'],**s} for r,s in outputs64]})
                    if not same:raise RuntimeError('Batch compatibility failed before new holdout evaluation; prepare declared batch16')
                    preflight=True
                    print(json.dumps({'status':'preflight_passed','batch':config['eval_generation_batch_size'],
                                      'batch16_seconds':seconds16,'batch64_seconds':seconds64}),flush=True)
                    if preflight_only:
                        commit(status='preflight_complete');return out
                def evaluate(t):
                    if t in evaluated:return
                    records=holdout['addition']+(holdout['subtraction'] if t in [0,30] else [])
                    outputs,seconds=timed_generate(records,config['eval_generation_batch_size'])
                    for record,sample in outputs:
                        checked=score(sample['text'],record['gold'],truncated=sample['truncated'])
                        append(sd/'evaluations.jsonl',{**record,**sample,**checked,'seed':seed,'branch':branch,
                            'followup_round':t,'optimizer_step':optimizer_step,'evaluation_set':'fresh_holdout'})
                    append(sd/'evaluation_summary.jsonl',{'seed':seed,'branch':branch,'followup_round':t,
                        'evaluation_seconds':seconds,'records':len(outputs),
                        'addition_correct':sum(score(s['text'],r['gold'],s['truncated'])['strict_correct'] for r,s in outputs if r['task']=='decimal_addition'),
                        'subtraction_correct':sum(score(s['text'],r['gold'],s['truncated'])['strict_correct'] for r,s in outputs if r['task']=='decimal_subtraction') if t in [0,30] else None})
                    evaluated.add(t)
                    print(json.dumps({'status':'evaluated','seed':seed,'branch':branch,'round':t,'records':len(outputs),'seconds':seconds}),flush=True)
                if 0 not in evaluated:evaluate(0);commit()
                for t in range(round_done+1,31):
                    if before_elapsed+time.monotonic()-start>=max_hours*3600:
                        commit(status='paused_wall_budget');return out
                    begin=time.monotonic();train=original_splits['train']
                    records=[train[(cursor+i)%len(train)] for i in range(base['prompts_per_step'])]
                    samples=generate_rollouts(model,tokenizer,[format_prompt(tokenizer,r['prompt'],style=base['prompt_style']) for r in records],
                        group_size=base['group_size'],max_new_tokens=base['max_new_tokens'],generation_batch_size=base['generation_batch_size'])
                    generated_seconds=time.monotonic()-begin
                    checked=[score(s['text'],records[s['prompt_index']]['gold'],truncated=s['truncated']) for s in samples]
                    rewards=assign_rewards(checked,lineage['reward_mode'],random)
                    update_begin=time.monotonic()
                    metrics=update_from_rollouts(model,samples,rewards,optimizer,scheduler=scheduler,
                        microbatch_size=base['update_microbatch_size'],max_grad_norm=base.get('max_grad_norm',1.0))
                    update_seconds=time.monotonic()-update_begin
                    cursor+=len(records);optimizer_step+=int(metrics['optimizer_updated']);round_done=t
                    for sample,scored,reward in zip(samples,checked,rewards):
                        append(sd/'rollouts.jsonl',{**records[sample['prompt_index']],**sample,**scored,'reward':float(reward),
                            'seed':seed,'branch':branch,'followup_round':t,'reward_mode':lineage['reward_mode'],'optimizer_step':optimizer_step})
                    row={**metrics,'seed':seed,'branch':branch,'followup_round':t,'optimizer_step':optimizer_step,
                        'reward_mode':lineage['reward_mode'],'data_cursor':cursor,'generated_tokens':sum(s['generated_tokens'] for s in samples),
                        'generation_seconds':generated_seconds,'update_seconds':update_seconds,'elapsed_seconds':time.monotonic()-begin,
                        'actual_false_rewards':sum(bool(r) and not s['strict_correct'] for r,s in zip(rewards,checked))}
                    append(sd/'training_metrics.jsonl',row)
                    print(json.dumps({'status':'round','seed':seed,'branch':branch,'round':t,'optimizer_step':optimizer_step,
                                      'optimizer_updated':metrics['optimizer_updated'],'seconds':row['elapsed_seconds']}),flush=True)
                    if t in [10,20,30]:evaluate(t)
                    if t%5==0 and t<30:commit()
                completed.append(identity);commit(final=True)
                state=None
            del model,tokenizer,optimizer,scheduler
            model=tokenizer=optimizer=scheduler=None
            import gc;gc.collect();torch.cuda.empty_cache()
        check_frozen(prepared,source_run,source_code)
        state=json.loads((out/'resume.json').read_text());state['status']='completed'
        atomic_json(out/'resume.json',state)
        manifest.update(status='completed',completed_utc=utc(),completed_branches=completed,
                        original_inputs_modified=False,elapsed_seconds=before_elapsed+time.monotonic()-start)
        atomic_json(out/'manifest.json',manifest);receipt=backup(out,backup_root)
        if receipt:atomic_json(out/'last_backup.json',receipt)
        print(json.dumps({'status':'completed','branches':len(completed),'output':str(out)}),flush=True)
        return out
    except BaseException as exc:
        manifest.update(status='failed',error=f'{type(exc).__name__}: {exc}',failed_utc=utc())
        atomic_json(out/'manifest.json',manifest)
        (out/'traceback.txt').write_text(traceback.format_exc())
        raise
    finally:
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


def main():
    ap=argparse.ArgumentParser()
    for name in ['prepared','source-run','source-code','out']:ap.add_argument('--'+name,required=True)
    ap.add_argument('--backup-root');ap.add_argument('--max-hours',type=float,default=6.0)
    ap.add_argument('--preflight-only',action='store_true')
    a=ap.parse_args();run(a.prepared,a.source_run,a.source_code,a.out,a.backup_root,a.max_hours,a.preflight_only)
if __name__=='__main__':main()
