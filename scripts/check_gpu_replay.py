"""Replay the archived one-update GPU check after qualification has finished.

This is an implementation/determinism audit, not a capability experiment.
Original evidence is read-only. Only locally produced, hash-checked checkpoints
from the specified integration check are loaded with pickle support.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import struct
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
MODEL_ID='Qwen/Qwen2.5-0.5B-Instruct'
REVISION='7ae557604adf67be50417f59c2c2f167def9a775'
SCIENCE=('__init__.py','data.py','evaluator.py','experiment.py','model.py','training.py')


def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):result.update(block)
    return result.hexdigest()


def write_json(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def read_json(path):return json.loads(Path(path).read_text())
def rows(path):return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def compare_nested(expected,actual,max_examples=40):
    """Compare complete logical state, including exact tensor and scalar bytes."""
    examples=[];count=0
    def mismatch(path,reason,detail=None):
        nonlocal count
        count+=1
        if len(examples)<max_examples:examples.append({'path':path,'reason':reason,'detail':detail})
    def visit(left,right,path):
        if type(left) is not type(right):
            mismatch(path,'type',{'expected':type(left).__name__,'actual':type(right).__name__});return
        if isinstance(left,torch.Tensor):
            if left.dtype!=right.dtype or left.shape!=right.shape or left.layout!=right.layout:
                mismatch(path,'tensor_metadata');return
            if left.layout!=torch.strided:raise ValueError('Only dense checkpoint tensors are supported')
            a=left.detach().contiguous().cpu().reshape(-1).view(torch.uint8)
            b=right.detach().contiguous().cpu().reshape(-1).view(torch.uint8)
            if not torch.equal(a,b):mismatch(path,'tensor_bytes')
        elif isinstance(left,np.ndarray):
            if left.dtype!=right.dtype or left.shape!=right.shape:mismatch(path,'array_metadata')
            elif left.dtype.hasobject:raise ValueError('Object arrays are not supported in RNG state')
            elif left.tobytes(order='C')!=right.tobytes(order='C'):mismatch(path,'array_bytes')
        elif isinstance(left,dict):
            left_keys={(type(k).__name__,repr(k)):k for k in left}
            right_keys={(type(k).__name__,repr(k)):k for k in right}
            if left_keys.keys()!=right_keys.keys():mismatch(path,'dictionary_keys')
            for signature in sorted(left_keys.keys()&right_keys.keys()):
                key=left_keys[signature];visit(left[key],right[right_keys[signature]],f'{path}.{key}')
        elif isinstance(left,(list,tuple)):
            if len(left)!=len(right):mismatch(path,'sequence_length')
            for i,(a,b) in enumerate(zip(left,right)):visit(a,b,f'{path}[{i}]')
        elif isinstance(left,float):
            if struct.pack('!d',left)!=struct.pack('!d',right):mismatch(path,'float_bytes')
        elif isinstance(left,(str,int,bool,bytes,type(None))):
            if left!=right:mismatch(path,'value')
        elif isinstance(left,np.generic):
            if left.dtype!=right.dtype or left.tobytes()!=right.tobytes():mismatch(path,'numpy_scalar_bytes')
        else:raise TypeError(f'Unsupported checkpoint value at {path}: {type(left).__name__}')
    visit(expected,actual,'state')
    return {'equal':count==0,'mismatch_count':count,'examples':examples,
            'examples_truncated':count>len(examples),
            'scope':'Logical values; tensor/array bytes and float sign bits are compared. Serialized checkpoint container bytes need not match.'}


def compare_response_records(saved,new):
    def indexed(records):
        result={}
        for row in records:
            identity=(row['prompt_index'],row['sample_index'])
            if identity in result:raise ValueError('Duplicate response identity')
            result[identity]=row
        return result
    return compare_nested(indexed(saved),indexed(new))


def capture_rng():
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def validate_inputs(integration,tasks_path,package_path,project_root=ROOT):
    integration=Path(integration).resolve();tasks_path=Path(tasks_path).resolve();package_path=Path(package_path).resolve()
    manifest=read_json(integration/'manifest.json');checksums=read_json(integration/'checksums.json')
    if manifest.get('status')!='completed' or manifest.get('stage')!='gpu_integration_check':
        raise ValueError('A completed original GPU integration check is required')
    model=manifest.get('model',{})
    if (model.get('model_id')!=MODEL_ID or model.get('revision')!=REVISION
        or model.get('device')!='cuda' or model.get('dtype')!='float32' or model.get('lora_rank')!=8):
        raise ValueError('Original integration model settings differ from this replay specification')
    required={'manifest.json','before.pt','after.pt','responses.jsonl','evaluations.jsonl'}
    if not required<=checksums.keys():raise ValueError('Original checksum index is incomplete')
    input_hashes={}
    for name in required:
        path=integration/name
        if not path.is_file() or sha(path)!=checksums[name]:raise ValueError(f'Original evidence hash differs: {name}')
        input_hashes[str(path)]=sha(path)
    for name in ('before','after'):
        if manifest.get(f'checkpoint_{name}_sha256')!=checksums[f'{name}.pt']:
            raise ValueError('Checkpoint identity fields disagree')
    if sha(tasks_path)!=manifest.get('tasks_sha256'):raise ValueError('Development question file differs')
    package=read_json(package_path)
    if package['files'].get('scripts/check_gpu_feasibility.py')!=manifest.get('script_sha256'):
        raise ValueError('Original integration script is not bound to the supplied package')
    integration_script=Path(project_root)/'scripts/check_gpu_feasibility.py'
    if sha(integration_script)!=manifest['script_sha256']:
        raise ValueError('Original integration script differs from the archived version')
    input_hashes[str(integration_script.resolve())]=sha(integration_script)
    source_hashes={}
    for name in SCIENCE:
        relative=f'src/rlvr_recovery/{name}';path=Path(project_root)/relative
        if sha(path)!=package['files'].get(relative):raise ValueError(f'Scientific source differs: {name}')
        source_hashes[name]=sha(path);input_hashes[str(path.resolve())]=sha(path)
    tasks=read_json(tasks_path)
    if not isinstance(tasks,list) or len(tasks)<16:raise ValueError('At least 16 original development questions are required')
    original_training=rows(integration/'responses.jsonl');original_eval=rows(integration/'evaluations.jsonl')
    for saved,selected,k in ((original_training,tasks[:8],8),(original_eval,tasks[:16],1)):
        if len(saved)!=len(selected)*k:raise ValueError('Original response count differs')
        indices={(r['prompt_index'],r['sample_index']) for r in saved}
        if indices!={(i,j) for i in range(len(selected)) for j in range(k)}:raise ValueError('Original response identities are incomplete')
        for row in saved:
            task=selected[row['prompt_index']]
            if any(row.get(key)!=value for key,value in task.items()):raise ValueError('Original response task identity differs')
    if manifest.get('responses')!=64 or manifest.get('evaluation_responses')!=16:
        raise ValueError('Original recorded response totals differ')
    input_hashes.update({str(integration/'checksums.json'):sha(integration/'checksums.json'),
                         str(tasks_path):sha(tasks_path),str(package_path):sha(package_path)})
    return {'manifest':manifest,'tasks':tasks,'training':original_training,'evaluation':original_eval,
            'input_sha256':input_hashes,'source_sha256':source_hashes}


def runtime_differences(recorded):
    current={'python':platform.python_version(),'platform':platform.platform(),
             'packages':{name:importlib.metadata.version(name) for name in recorded['packages']},
             'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    expected={key:recorded[key] for key in current}
    return current,compare_nested(expected,current)


def check_originals(hashes):return all(Path(path).is_file() and sha(path)==value for path,value in hashes.items())


def validate_qualification_complete(run):
    path=Path(run);manifest=read_json(path/'manifest.json');config=read_json(path/'config.json')
    if (manifest.get('status')!='completed' or config.get('seeds')!=[173,271]
        or manifest.get('completed_seeds')!=[173,271]):
        raise ValueError('The full two-seed qualification must finish before this optional GPU replay audit')
    return {str((path/name).resolve()):sha(path/name) for name in ('manifest.json','config.json')}


def replay(integration,tasks_path,package_path,out_path,qualification_run):
    integration=Path(integration).resolve();out=Path(out_path).resolve()
    if out.exists():raise FileExistsError('Use a new audit destination; existing evidence is never overwritten')
    if integration==out or integration in out.parents:raise ValueError('Audit output must be outside original integration evidence')
    out.mkdir(parents=True,exist_ok=False);started=time.perf_counter();inputs=None
    report={'stage':'gpu_one_update_replay_audit','status':'running','started_utc':datetime.now(timezone.utc).isoformat(),
            'scope':'Real replay of one development update; implementation and determinism evidence, not a capability or recovery finding.',
            'audit_script_sha256':sha(__file__),'model_calls_started':False,'new_policy_updates':0}
    def save():
        report['elapsed_seconds']=time.perf_counter()-started;write_json(out/'manifest.json',report)
    save()
    try:
        qualification_hashes=validate_qualification_complete(qualification_run)
        inputs=validate_inputs(integration,tasks_path,package_path)
        inputs['input_sha256'].update(qualification_hashes)
        report['input_sha256']=inputs['input_sha256'];report['scientific_source_sha256']=inputs['source_sha256']
        environment,comparison=runtime_differences(inputs['manifest']['model'])
        report['runtime']=environment;report['runtime_comparison']=comparison
        if not torch.cuda.is_available() or not comparison['equal']:
            report.update(status='blocked_environment_mismatch',passed=False);save();return report
        from rlvr_recovery.model import load_model,format_prompt,seed_everything
        from rlvr_recovery.evaluator import score,assign_rewards
        from rlvr_recovery.training import generate_rollouts,update_from_rollouts,save_checkpoint,load_checkpoint
        torch.set_num_threads(4);seed_everything(951031);torch.cuda.reset_peak_memory_stats()
        report['measured_backend_settings']={
            'CUBLAS_WORKSPACE_CONFIG':os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
            'cuda_device_count':torch.cuda.device_count(),
            'matmul_allow_tf32':getattr(torch.backends.cuda.matmul,'allow_tf32',None),
            'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,
            'cudnn_deterministic':torch.backends.cudnn.deterministic,
            'cudnn_benchmark':torch.backends.cudnn.benchmark,
            'limit':'The original manifest did not record every backend flag, so those flags cannot all be independently matched retrospectively.'}
        report['model_calls_started']=True;save()
        model,tok,meta=load_model(MODEL_ID,REVISION,device='cuda',lora_rank=8)
        report['model_metadata_comparison']=compare_nested(inputs['manifest']['model'],meta)
        if not report['model_metadata_comparison']['equal']:raise ValueError('Loaded model metadata differs')
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=0)
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.0)
        # Copy verified trusted inputs into the fresh audit directory before
        # deserialization, closing the gap between checking and later loading.
        copies=out/'checkpoint_input_copies';copies.mkdir()
        for name in ('before.pt','after.pt'):
            with (integration/name).open('rb') as source,(copies/name).open('xb') as target:
                shutil.copyfileobj(source,target)
            if sha(copies/name)!=inputs['input_sha256'][str(integration/name)]:
                raise ValueError('Checkpoint changed while creating audit-owned copy')
        before=torch.load(copies/'before.pt',map_location='cpu',weights_only=False)
        archived_after=torch.load(copies/'after.pt',map_location='cpu',weights_only=False)
        restored=load_checkpoint(copies/'before.pt',model,optimizer,scheduler=scheduler,
                                 expected_sha256=inputs['manifest']['checkpoint_before_sha256'])
        # Do not reseed after restoration. The following inspection consumes no RNG.
        actual_before={'adapters':{n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},
                       'buffers':{n:p.detach().cpu() for n,p in model.named_buffers()},
                       'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'rng':capture_rng(),
                       'data_cursor':restored['data_cursor'],'optimizer_step':restored['optimizer_step']}
        expected_before={'adapters':before['model']['trainable_parameters'],'buffers':before['model']['buffers'],
                         'optimizer':before['optimizer'],'scheduler':before['scheduler'],'rng':before['rng'],
                         'data_cursor':before['data_cursor'],'optimizer_step':before['optimizer_step']}
        report['restored_before_comparison']=compare_nested(expected_before,actual_before)
        if not report['restored_before_comparison']['equal']:raise ValueError('Restored full pre-update state differs')
        tasks=inputs['tasks'][:8];tick=time.perf_counter()
        generated=generate_rollouts(model,tok,[format_prompt(tok,t['prompt'],'fewshot') for t in tasks],
                                    group_size=8,max_new_tokens=32,generation_batch_size=4)
        torch.cuda.synchronize();report['generation_seconds']=time.perf_counter()-tick
        scored=[score(r['text'],tasks[r['prompt_index']]['gold'],r['truncated']) for r in generated]
        rewards=assign_rewards(scored,'clean')
        actual_rows=[{**tasks[r['prompt_index']],**r,**s,'assigned_reward':reward} for r,s,reward in zip(generated,scored,rewards)]
        (out/'responses.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in actual_rows))
        report['training_response_comparison']=compare_response_records(inputs['training'],actual_rows)
        tick=time.perf_counter()
        metrics=update_from_rollouts(model,generated,rewards,optimizer,scheduler=scheduler,microbatch_size=1,max_grad_norm=1.0)
        torch.cuda.synchronize();report['update_seconds']=time.perf_counter()-tick
        report['new_policy_updates']=int(metrics['optimizer_updated']);report['update']=metrics
        report['update_metrics_comparison']=compare_nested(inputs['manifest']['update'],metrics)
        # Save and compare complete post-update state BEFORE any greedy evaluation.
        saved=save_checkpoint(out/'replayed_after.pt',model,optimizer,scheduler=scheduler,
                              data_cursor=restored['data_cursor']+len(tasks),
                              optimizer_step=restored['optimizer_step']+int(metrics['optimizer_updated']),compact=True)
        reproduced=torch.load(out/'replayed_after.pt',map_location='cpu',weights_only=False)
        report['post_update_component_comparisons']={key:compare_nested(archived_after[key],reproduced[key])
            for key in ('model','optimizer','scheduler','rng','data_cursor','optimizer_step')}
        report['post_update_full_state_comparison']=compare_nested(archived_after,reproduced)
        report['archived_after_sha256']=inputs['manifest']['checkpoint_after_sha256'];report['replayed_after_sha256']=saved['sha256']
        # Mirror the archived check's load-before/load-after sequence before eval.
        load_checkpoint(copies/'before.pt',model,optimizer,scheduler=scheduler,
                        expected_sha256=inputs['manifest']['checkpoint_before_sha256'])
        load_checkpoint(out/'replayed_after.pt',model,optimizer,scheduler=scheduler,expected_sha256=saved['sha256'])
        eval_tasks=inputs['tasks'][:16];tick=time.perf_counter()
        evaluation=generate_rollouts(model,tok,[format_prompt(tok,t['prompt'],'fewshot') for t in eval_tasks],
                                     group_size=1,max_new_tokens=32,generation_batch_size=16,do_sample=False)
        torch.cuda.synchronize();report['evaluation_seconds']=time.perf_counter()-tick
        actual_eval=[{**eval_tasks[r['prompt_index']],**r,
                      **score(r['text'],eval_tasks[r['prompt_index']]['gold'],r['truncated'])} for r in evaluation]
        (out/'evaluations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in actual_eval))
        report['greedy_evaluation_comparison']=compare_response_records(inputs['evaluation'],actual_eval)
        comparisons=('model_metadata_comparison','restored_before_comparison','training_response_comparison',
                     'update_metrics_comparison','post_update_full_state_comparison','greedy_evaluation_comparison')
        passed=all(report[name]['equal'] for name in comparisons) and report['new_policy_updates']==1
        report.update(status='passed' if passed else 'failed_replay_mismatch',passed=passed,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      completed_utc=datetime.now(timezone.utc).isoformat())
    except BaseException as exc:
        report.update(status='failed_audit_error',passed=False,error=repr(exc))
    finally:
        if inputs is not None:
            report['original_inputs_unchanged']=check_originals(inputs['input_sha256'])
            if not report['original_inputs_unchanged']:report.update(status='failed_original_evidence_changed',passed=False)
        save()
        write_json(out/'checksums.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='checksums.json'})
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('integration','tasks','package-manifest','out','qualification-run'):parser.add_argument('--'+name,required=True)
    args=parser.parse_args();report=replay(args.integration,args.tasks,args.package_manifest,args.out,args.qualification_run)
    print(json.dumps({'status':report['status'],'passed':report.get('passed',False),
                      'model_calls_started':report['model_calls_started'],'new_policy_updates':report['new_policy_updates'],
                      'output':str(Path(args.out).resolve())},indent=2))
    return 0 if report.get('passed') else 2


if __name__=='__main__':raise SystemExit(main())
