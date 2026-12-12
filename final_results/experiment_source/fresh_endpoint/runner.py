#!/usr/bin/env python3
"""Fixed-policy fresh-question inference. No optimizer is constructed or updated."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import uuid
import zipfile
from common import *

MAX_RECORD_BYTES=4096
BACKUP_HEADROOM=24*1024**2

class ResponseBoundError(ValueError):
    def __init__(self,rows):
        super().__init__('Response record exceeds frozen operational byte bound; no further inference permitted')
        self.rows=rows

def snapshot_committed(prepared,run,dest,max_bytes=256*1024**2):
    """Incremental immutable ZIP parts; only newly committed text plus bounded state."""
    prepared,run,dest=map(path_checked,(prepared,run,dest));verify_prepared(prepared)
    state,binding=validate_state(run,sha(prepared/'FREEZE.json'))
    require(not dest.is_relative_to(run) and not run.is_relative_to(dest) and not dest.is_relative_to(prepared) and not prepared.is_relative_to(dest),'Backup and scientific inputs/outputs overlap')
    owner={'freeze_sha256':state['freeze_sha256'],'binding_sha256':state['binding_sha256']}
    if not dest.exists():dest.mkdir(parents=True);write(dest/'BACKUP_OWNER.json',owner,True)
    require(read(dest/'BACKUP_OWNER.json')==owner,'Backup root belongs to different evidence')
    previous=read(dest/'LATEST.json') if (dest/'LATEST.json').exists() else {'parts':[],'members':{},'sequence':-1}
    require(previous['sequence']<=state['sequence'],'Backup is newer than local resume')
    for part in previous['parts']:
        p=path_checked(child(dest,part['path']),file=True)
        require(p.stat().st_size==part['bytes'] and sha(p)==part['sha256'],'Prior private backup part changed')
    state_bytes=canonical(state);state_sha=hashlib.sha256(state_bytes).hexdigest()
    if previous.get('resume_sha256')==state_sha:return previous
    bound={r['path']:r for r in [*state['chunks'],*state['artifacts']]}
    for name in ('FREEZE.json','RUN_BINDING.json'):bound[name]=file_record(run,run/name)
    require(all(k in bound and bound[k]['sha256']==v['sha256'] for k,v in previous['members'].items()),'Backup history differs from current committed prefix')
    new={k:v for k,v in bound.items() if k not in previous['members']}
    used=sum(p['bytes'] for p in previous['parts']);require(used<max_bytes,'Backup byte ceiling reached')
    # Build locally, so private storage never temporarily exceeds the approved cap.
    fd,tmp=tempfile.mkstemp(prefix='fresh_endpoint_backup_',suffix='.zip');os.close(fd)
    try:
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for name,rec in sorted(new.items()):
                data=path_checked(child(run,name),file=True).read_bytes()
                require(len(data)==rec['bytes'] and hashlib.sha256(data).hexdigest()==rec['sha256'],'Snapshot member changed')
                z.writestr(name,data)
            z.writestr('resume.json',state_bytes)
            z.writestr('manifest.json',canonical(dict(status=state['status'],freeze_sha256=state['freeze_sha256'],sequence=state['sequence'],fresh_records=state['fresh_records'],completed_chunks=len(state['chunks']),training_updates=0,model=MODEL)))
        size=Path(tmp).stat().st_size;digest=sha(tmp)
        require(used+size<=max_bytes,'Backup would exceed cumulative byte ceiling')
        name=f'part_{len(previous["parts"]):05d}_{digest}.zip';target=dest/name
        require(not target.exists(),'Unexpected existing immutable backup part')
        part={'path':name,'sha256':digest,'bytes':size,'new_members':len(new),'sequence':state['sequence']}
        index={'status':'committed_incremental_text_backup','run_status':state['status'],'fresh_records':state['fresh_records'],'completed_chunks':len(state['chunks']),'freeze_sha256':state['freeze_sha256'],'binding_sha256':state['binding_sha256'],
               'sequence':state['sequence'],'resume_sha256':state_sha,'parts':[*previous['parts'],part],'members':bound,
               'checkpoint_payloads_included':False,'verification_scope':'mounted_filesystem_readback_only','bytes_total':used+size}
        metadata_allowance=2*len(canonical(index))+8192
        existing_storage=sum(p.stat().st_size for p in dest.iterdir() if p.is_file())
        require(existing_storage+size+metadata_allowance<=max_bytes,'Backup metadata would exceed cumulative byte ceiling')
        with Path(tmp).open('rb') as src,target.open('xb') as dst:
            while block:=src.read(1048576):dst.write(block)
            dst.flush();os.fsync(dst.fileno())
        require(target.stat().st_size==size and sha(target)==digest,'Private backup readback failed')
        index_path=dest/f'index_{len(previous["parts"]):05d}_{state_sha}.json';write(index_path,index,True)
        require(read(index_path)==index,'Private index readback failed');write(dest/'LATEST.json',index)
        require(read(dest/'LATEST.json')==index,'Private latest-index readback failed')
        return index
    finally:Path(tmp).unlink(missing_ok=True)

def backup_preflight(root,state,max_bytes):
    used=0
    if root and (root/'LATEST.json').exists():used=read(root/'LATEST.json')['bytes_total']
    # A hard per-record byte limit makes this upper bound checkable before calls.
    bound=used+(49152-state['fresh_records']+192)*MAX_RECORD_BYTES+BACKUP_HEADROOM
    require(bound<=max_bytes,'Insufficient approved backup byte budget before inference')
    return {'used_bytes':used,'remaining_worst_case_bytes_including_headroom':bound-used,'maximum_bytes':max_bytes,'record_bytes_limit':MAX_RECORD_BYTES,'headroom_bytes':BACKUP_HEADROOM}

def tensor_digest(model):
    import torch
    h=hashlib.sha256()
    values=[('parameter/'+n,v) for n,v in model.named_parameters() if v.requires_grad]+[('buffer/'+n,v) for n,v in model.named_buffers()]
    for name,value in sorted(values):
        h.update(canonical({'name':name,'shape':list(value.shape),'dtype':str(value.dtype)}))
        h.update(value.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def load_policy(model,checkpoint,rec):
    import torch
    from rlvr_recovery.training import _restore_compact_model
    checkpoint=path_checked(checkpoint,file=True)
    require(sha(checkpoint)==rec['sha256'] and checkpoint.stat().st_size==rec['bytes'],'Checkpoint changed before trusted load')
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    require(saved.get('checkpoint_version')==1 and saved.get('model_format')=='compact_lora','Unsupported trusted checkpoint format')
    require(saved['extra']['seed']==rec['seed'] and saved['extra']['branch']==rec['branch'] and saved['extra']['followup_round']==30,'Checkpoint is not the frozen final policy')
    _restore_compact_model(model,saved['model'])
    require(sha(checkpoint)==rec['sha256'],'Checkpoint changed during load')
    model.eval();return tensor_digest(model)

def response_rows(model,tokenizer,questions,seed,branch,start,phase,attempt):
    from rlvr_recovery.model import format_prompt
    from rlvr_recovery.training import generate_rollouts
    from rlvr_recovery.evaluator import score
    prompts=[format_prompt(tokenizer,q['prompt'],style='fewshot') for q in questions]
    generated=generate_rollouts(model,tokenizer,prompts,group_size=1,max_new_tokens=32,generation_batch_size=16,do_sample=False)
    require(len(generated)==len(questions),'Generation coverage differs')
    rows=[]
    for i,(q,sample) in enumerate(zip(questions,generated)):
        require(sample['prompt_index']==i and sample['sample_index']==0,'Generation mapping differs')
        row={**q,**sample,**score(sample['text'],q['gold'],sample['truncated']),'seed':seed,'branch':branch,
             'followup_round':30,'question_index':start+i,'phase':phase,'attempt_id':attempt}
        rows.append(row)
    if any(len((json.dumps(row,sort_keys=True,allow_nan=False)+'\n').encode())>MAX_RECORD_BYTES for row in rows):raise ResponseBoundError(rows)
    return rows

def run(a):
    prepared,root,cas,out=map(path_checked,(a.prepared,a.checkpoint_root,a.parent_cas_manifest,a.out))
    require(a.wall_hours>0 and math.isfinite(a.wall_hours) and a.backup_minutes>=10,'Invalid operational bounds')
    require(not out.is_relative_to(prepared) and not prepared.is_relative_to(out) and not out.is_relative_to(root) and not root.is_relative_to(out),'Scientific inputs and outputs overlap')
    f,questions,qual,refs,cps=verify_prepared(prepared);checkpoint_gate(cps,root,cas)
    freeze_sha=sha(prepared/'FREEZE.json')
    binding={'schema_version':1,'study_id':STUDY,'freeze_sha256':freeze_sha,'parent_final_commit_sha256':PARENT_CAS,
             'checkpoint_manifest_sha256':sha(prepared/'checkpoint_manifest.json'),'code_sha256':{n:sha(Path(__file__).parent/n) for n in CODE_FILES},
             'question_count':N,'policies':6,'training_updates':0,'created_utc':now()}
    if not out.exists():
        out.mkdir(parents=True);(out/'chunks').mkdir();atomic(out/'FREEZE.json',(prepared/'FREEZE.json').read_bytes(),True)
        write(out/'RUN_BINDING.json',binding,True)
        state={'schema_version':1,'status':'initialized','freeze_sha256':freeze_sha,'binding_sha256':sha(out/'RUN_BINDING.json'),
               'sequence':0,'chunks':[],'artifacts':[],'fresh_records':0,'attempts':[],'latest_passed_qualification':None}
        commit(out,state)
    with (out/'.runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state,saved_binding=validate_state(out,freeze_sha)
        require(all(saved_binding[k]==v for k,v in binding.items() if k!='created_utc'),'Resume identity differs')
        require(state['status']!='failed','Failed attempt requires review; no automatic scientific retry')
        backup_root=path_checked(a.backup_root) if a.backup_root else None
        require(backup_root is not None,'A dedicated private incremental backup root is required')
        if state['status']=='completed_inference':
            # A crash can occur between the authoritative state commit and its
            # derived manifest/backup. Repair only those operational records.
            write(out/'manifest.json',dict(status=state['status'],freeze_sha256=state['freeze_sha256'],sequence=state['sequence'],fresh_records=state['fresh_records'],completed_chunks=len(state['chunks']),training_updates=0,model=MODEL))
            snapshot_committed(prepared,out,backup_root,a.max_backup_bytes)
            return {'status':state['status'],'fresh_records':49152,'freeze_sha256':freeze_sha,'training_updates':0}
        capacity=backup_preflight(backup_root,state,a.max_backup_bytes)
        attempt=uuid.uuid4().hex;attempt_dir=out/'qualification'/attempt;attempt_dir.mkdir(parents=True)
        record={'attempt_id':attempt,'started_utc':now(),'starting_chunks':len(state['chunks']),'wall_hours':a.wall_hours,'backup_preflight':capacity}
        write(attempt_dir/'ATTEMPT.json',record,True);state['artifacts'].append(file_record(out,attempt_dir/'ATTEMPT.json'))
        state['attempts'].append(attempt);state['status']='qualifying';commit(out,state)
        last_backup=0;started=time.monotonic();deadline=started+a.wall_hours*3600
        def backup(force=False):
            nonlocal last_backup
            if force or time.monotonic()-last_backup>=a.backup_minutes*60:
                snapshot_committed(prepared,out,backup_root,a.max_backup_bytes);last_backup=time.monotonic()
        def stopped():return time.monotonic()>=deadline or (a.stop_request and path_checked(a.stop_request).exists())
        def pause():
            state['status']='paused_wall_budget';commit(out,state);backup(True)
            return {'status':state['status'],'fresh_records':state['fresh_records']}
        try:
            backup(True)
            # Heavy imports and model loading occur only inside the explicitly invoked run.
            sys.path.insert(0,str(prepared/'core_bundle/src'))
            import torch
            from rlvr_recovery.model import load_model,seed_everything
            for name in ('model','training','evaluator'):
                module=importlib.import_module('rlvr_recovery.'+name)
                require(sha(module.__file__)==CORE[name+'.py'],'Imported parent core differs')
            require(torch.cuda.is_available() and torch.cuda.device_count()==1,'One qualified CUDA device required')
            torch.set_num_threads(4);seed_everything(SEEDS[0])
            model,tokenizer,runtime=load_model(MODEL,REVISION,device='cuda',lora_rank=8)
            expected=read(prepared/'config.json')['expected_runtime']
            require(all(runtime.get(k)==v for k,v in expected.items()),'Runtime differs from frozen parent')
            write(attempt_dir/'runtime.json',runtime,True);state['artifacts'].append(file_record(out,attempt_dir/'runtime.json'));commit(out,state)
            replay_records=[]
            for seed in SEEDS:
                for branch in ARMS:
                    if stopped():return pause()
                    rec=cps[seed,branch];before=load_policy(model,child(root,rec['relative_path']),rec);tick=time.monotonic()
                    rows=response_rows(model,tokenizer,qual,seed,branch,0,'qualification',attempt)
                    path=attempt_dir/f'{seed}_{branch}.jsonl';jsonlines(path,rows)
                    evidence=file_record(out,path,rows=32,seed=seed,branch=branch,seconds=time.monotonic()-tick)
                    state['artifacts'].append(evidence);commit(out,state)
                    require(tensor_digest(model)==before,'Policy changed during qualification')
                    for row in rows:
                        reference=refs[seed,branch,qid(row)]
                        require(all(row[k]==reference[k] for k in REPLAY_FIELDS),'Qualification replay mismatch: '+str((seed,branch,qid(row))))
                    replay_records.append(evidence)
            passed={'status':'passed_original_final_policy_replay','attempt_id':attempt,'freeze_sha256':freeze_sha,'policies':6,'responses':192,'fields':list(REPLAY_FIELDS),'records':replay_records,'runtime_sha256':sha(attempt_dir/'runtime.json'),'training_updates':0}
            write(attempt_dir/'QUALIFICATION.json',passed,True);state['artifacts'].append(file_record(out,attempt_dir/'QUALIFICATION.json'))
            state['latest_passed_qualification']=str((attempt_dir/'QUALIFICATION.json').relative_to(out));state['status']='running';commit(out,state);backup(True)
            current=None;before=None
            for index in range(len(state['chunks']),384):
                if stopped():return pause()
                seed,branch,start=tasks()[index]
                if current!=(seed,branch):
                    rec=cps[seed,branch];before=load_policy(model,child(root,rec['relative_path']),rec);current=(seed,branch)
                tick=time.monotonic();rows=response_rows(model,tokenizer,questions[start:start+CHUNK],seed,branch,start,'fresh',attempt)
                path=out/f'chunks/{index:06d}_{seed}_{branch}_{start:05d}.jsonl';jsonlines(path,rows)
                require(tensor_digest(model)==before,'Fixed policy changed during fresh inference')
                state['chunks'].append(file_record(out,path,rows=CHUNK,seed=seed,branch=branch,start=start,seconds=time.monotonic()-tick,attempt_id=attempt,qualification_sha256=sha(out/state['latest_passed_qualification']),checkpoint_sha256=cps[seed,branch]['sha256']))
                state['fresh_records']+=CHUNK;commit(out,state);backup()
                print(json.dumps({'status':'running','committed_chunks':len(state['chunks']),'fresh_records':state['fresh_records'],'elapsed_seconds':time.monotonic()-started}),flush=True)
            verify_prepared(prepared);checkpoint_gate(cps,root,cas);validate_state(out,freeze_sha)
            state['status']='completed_inference';commit(out,state);backup(True)
            return {'status':'completed_inference','fresh_records':49152,'freeze_sha256':freeze_sha,'training_updates':0}
        except BaseException as exc:
            state['status']='failed';failure={'attempt_id':attempt,'error_type':type(exc).__name__,'message':str(exc),'time_utc':now(),'fresh_records':state['fresh_records']}
            if isinstance(exc,ResponseBoundError):
                path=attempt_dir/'FAILED_UNCOMMITTED_RESPONSES.jsonl';jsonlines(path,exc.rows)
                state['artifacts'].append(file_record(out,path,rows=len(exc.rows),evidence_status='failed_attempt_not_committed_fresh_coverage'))
            write(attempt_dir/'FAILURE.json',failure,True);state['artifacts'].append(file_record(out,attempt_dir/'FAILURE.json'));commit(out,state)
            try:backup(True)
            except Exception:pass
            raise

def main():
    parser=argparse.ArgumentParser(description=__doc__);subs=parser.add_subparsers(dest='mode',required=True)
    r=subs.add_parser('run')
    for key in ('prepared','checkpoint-root','parent-cas-manifest','out','backup-root'):r.add_argument('--'+key,type=Path,required=True)
    r.add_argument('--wall-hours',type=float,default=3);r.add_argument('--backup-minutes',type=float,default=10)
    r.add_argument('--max-backup-bytes',type=int,default=256*1024**2);r.add_argument('--stop-request',type=Path)
    b=subs.add_parser('backup')
    for key in ('prepared','run','out'):b.add_argument('--'+key,type=Path,required=True)
    b.add_argument('--max-backup-bytes',type=int,default=256*1024**2)
    a=parser.parse_args()
    if a.mode=='backup':require(not a.out.exists(),'One-shot backup output must be fresh')
    result=run(a) if a.mode=='run' else snapshot_committed(a.prepared,a.run,a.out,a.max_backup_bytes)
    print(json.dumps(result,sort_keys=True))

if __name__=='__main__':main()
