"""Private nested counter-reset extension. Numerical loop adapted from frozen parent.
No parent files are changed; parent code and every reused record are hash-bound.
"""
from __future__ import annotations
import argparse,hashlib,json,os,shutil,sys,tempfile,time,zipfile
from datetime import datetime,timezone
from pathlib import Path
from common import *
from counter_state import reset_counters,numerical_qualification
from snapshot import backup
read_json=read
PARENT=None
COMPARATOR=None

def check_frozen(prepared,source_run):
    global PARENT
    f=verify(prepared,source_run,COMPARATOR)
    PARENT=parent_module(prepared)
    for name in ('append','append_many','offsets','recover_logs','trainable_digest','tensor_tree_digest'):
        globals()[name]=getattr(PARENT,name)
    return f

def initialize_arm(model,source,expected,mode,base):
    require(mode=='counter','Only counter arms belong in this extension')
    optimizer,scheduler,count,info=PARENT.initialize_arm(model,source,expected,'keep',base)
    policy=PARENT.trainable_digest(model)
    info['counter_reset_proof']=reset_counters(optimizer,PARENT.tensor_tree_digest)
    require(PARENT.trainable_digest(model)==policy,'Counter reset changed policy')
    info.update(optimizer_policy='counter',initial_optimizer_step=0)
    return optimizer,scheduler,0,info

def setup_model(prepared,source_run):
    expected=read(Path(COMPARATOR)/'manifest.json')['runtime']
    # Check numerical/runtime identity before loading any model weights.
    import importlib.metadata,platform,torch
    require(expected['python']==platform.python_version() and expected['platform']==platform.platform(),'Parent Python/platform differs')
    require(all(importlib.metadata.version(k)==v for k,v in expected['packages'].items()),'Parent numerical package versions differ')
    require(torch.cuda.is_available() and torch.cuda.device_count()==1 and expected['cuda']==torch.version.cuda and expected['gpu']==torch.cuda.get_device_name(0),'Parent CUDA/hardware differs')
    model,tokenizer,runtime=PARENT.setup_model(Path(prepared)/'parent_prepared',source_run)
    require(runtime==expected,'Runtime differs from the fixed comparator; no reuse allowed')
    return model,tokenizer,runtime

def baseline_check(rows,seed,branch,training=False):
    key=lambda row:(row['task_id'],row['sample_index']) if training else row['task_id']
    wanted={key(row):row for row in rows};refs={}
    for line in (Path(COMPARATOR)/f'seed_{seed}'/('training_rollouts.jsonl' if training else 'evaluation.jsonl')).read_text().splitlines():
        row=json.loads(line)
        if row['followup_round']==(1 if training else 0) and row['branch'] in [branch.replace('_counter','_keep'),branch.replace('_counter','_reset')]:
            refs[row['branch'],key(row)]=row
    fields=['text','response_ids','input_ids','truncated','generated_tokens','finish_reason','format_ok','numeric_correct','strict_correct']
    for mode in ('keep','reset'):
        name=branch.replace('_counter','_'+mode)
        require({qid for b,qid in refs if b==name}==set(wanted),'Comparator baseline coverage differs')
        for qid,row in wanted.items():require(all(row[k]==refs[name,qid][k] for k in fields),'Counter matched initial generation differs before update: '+str((seed,branch,qid)))

def qualify(prepared,source_run,out):
    """Measure frozen technical work on old development questions; discard all updates."""
    prepared,source_run,out=map(lambda p:Path(p).resolve(),(prepared,source_run,out))
    check_frozen(prepared,source_run)
    private_output(out);disjoint_output(out,[prepared,source_run,COMPARATOR])
    if out.exists():raise ValueError('Qualification output already exists; do not overwrite a failed receipt')
    out.mkdir(parents=True);receipt={'status':'running','freeze_sha256':sha(prepared/'FREEZE.json'),
        'fresh_holdout_calls':0,'qualification_updates_discarded':True,'started_utc':datetime.now(timezone.utc).isoformat()}
    atomic_json(out/'qualification.json',receipt)
    try:
        sys.path.insert(0,str(prepared/'parent_prepared/core_bundle/src'))
        native=numerical_qualification(PARENT,read(Path(COMPARATOR)/'manifest.json')['runtime'])
        atomic_json(out/'native_optimizer_qualification.json',native)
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
        item=lineage['21173/faulty_counter'];optimizer,scheduler,count,info=initialize_arm(model,source_run/item['path'],item['sha256'],'counter',base)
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
        estimate=180*(generation_seconds/len(qualification_rounds)+qualification_rounds[-1]['update_seconds'])+18432*wide_eval_seconds/32+42*checkpoint_seconds
        receipt.update({'status':'passed','runtime':metadata,'native_optimizer_qualification':native,'initializations':initializations,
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
    q=checked_qualification(prepared,qualification.parent)
    private_output(out)
    disjoint_output(out,[prepared,source_run,COMPARATOR,qualification.parent])
    if backup_root:
        private_output(backup_root);disjoint_output(backup_root,[prepared,source_run,COMPARATOR,qualification.parent,out])
    require(0<max_hours<=6,'Wall budget must be positive and at most six hours')
    require(q.get('native_optimizer_qualification',{}).get('status')=='passed','Native Adam qualification missing')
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
        for name in ['FREEZE.json','PLAN_FREEZE.json','protocol.md','study_config.json','holdout.json','future_schedule.json','excluded_operand_pairs.json','source_checkpoint_identity.json']:
            shutil.copyfile(prepared/name,out/name)
        shutil.copytree(prepared/'source_bundle',out/'source_bundle');shutil.copytree(prepared/'parent_prepared',out/'parent_prepared')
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
              'new_training_histories':False,'new_training_histories_note':'Nested intervention using the same three parent source histories; no new independent histories.','completed_branches':completed,'expected_training_records':11520,
              'expected_evaluation_records':18432,'expected_round_records':180}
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
            else:
                parent_initial=read(Path(COMPARATOR)/f'seed_{seed}'/branch.replace('_counter','_keep')/'initialization.json')
                require(info['trainable_parameters_sha256']==parent_initial['trainable_parameters_sha256'] and info['source_optimizer_step']==parent_initial['source_optimizer_step'] and info['optimizer_state_entries']==parent_initial['optimizer_state_entries'],'Counter composition differs from matched parent keep initialization')
                initial_cp=save_checkpoint(bd/'initial_counter.pt',model,optimizer,scheduler=scheduler,data_cursor=0,optimizer_step=0,extra={'seed':seed,'branch':branch,'phase':'immutable_initial_counter'},compact=True)
                atomic_json(bd/'initialization.json',{'seed':seed,'branch':branch,**item,**info,'initial_checkpoint':initial_cp})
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
                    if t==0:baseline_check(pending,seed,branch)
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
                if t==1:
                    baseline_check([{**records[row['prompt_index']],**row,**sc} for row,sc in zip(samples,scores)],seed,branch,training=True)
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
                    'learning_rate':optimizer.param_groups[0]['lr'],'reward_mode':'clean','first_training_batch_match_verified':t==1})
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
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['check','qualify','run'])
    for k in ('prepared','source-run','comparator-run'):ap.add_argument('--'+k,required=True)
    ap.add_argument('--out');ap.add_argument('--qualification');ap.add_argument('--max-hours',type=float,default=6);ap.add_argument('--backup-root')
    args=ap.parse_args();COMPARATOR=Path(args.comparator_run).resolve()
    if args.mode=='check':result={'status':'freeze_verified','files':len(check_frozen(args.prepared,args.source_run)['source_files'])}
    elif args.mode=='qualify':
        require(bool(args.out),'--out required');result=qualify(args.prepared,args.source_run,args.out)
    else:
        require(bool(args.out and args.qualification),'--out and --qualification required')
        result=run(args.prepared,args.source_run,args.out,args.qualification,args.max_hours,args.backup_root)
    print(json.dumps(result,sort_keys=True))
