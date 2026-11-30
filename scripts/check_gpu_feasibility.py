"""Real T4 memory/update/checkpoint check on development questions only."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time
import torch
from rlvr_recovery.model import load_model,format_prompt,seed_everything
from rlvr_recovery.evaluator import score,assign_rewards
from rlvr_recovery.training import generate_rollouts,update_from_rollouts,save_checkpoint,load_checkpoint,sha256_file


def digest(model):
    h=hashlib.sha256()
    for name,p in sorted(model.named_parameters()):
        if p.requires_grad:
            h.update(name.encode()+b'\0');h.update(memoryview(p.detach().cpu().contiguous().view(torch.uint8).numpy()))
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--tasks',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    manifest={'stage':'gpu_integration_check','status':'running','started_utc':datetime.now(timezone.utc).isoformat(),
              'scope':'One real policy update and exact checkpoint restoration on development questions; not a regression estimate.',
              'tasks_sha256':sha256_file(args.tasks),'script_sha256':sha256_file(__file__)}
    started=time.perf_counter()
    def save():
        manifest['elapsed_seconds']=time.perf_counter()-started
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    save()
    try:
        if not torch.cuda.is_available():raise RuntimeError('A CUDA GPU is required')
        torch.set_num_threads(4);seed_everything(951031);torch.cuda.reset_peak_memory_stats()
        model,tok,meta=load_model('Qwen/Qwen2.5-0.5B-Instruct','7ae557604adf67be50417f59c2c2f167def9a775',device='cuda',lora_rank=8)
        manifest['model']=meta;manifest['gpu_total_bytes']=torch.cuda.get_device_properties(0).total_memory;save()
        tasks=json.loads(Path(args.tasks).read_text())[:8]
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=0)
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.0)
        before_digest=digest(model)
        before=save_checkpoint(out/'before.pt',model,optimizer,scheduler=scheduler,data_cursor=0,optimizer_step=0,compact=True)
        t=time.perf_counter()
        rows=generate_rollouts(model,tok,[format_prompt(tok,r['prompt'],'fewshot') for r in tasks],group_size=8,max_new_tokens=32,generation_batch_size=4)
        torch.cuda.synchronize();manifest['generation_seconds']=time.perf_counter()-t
        scored=[score(r['text'],tasks[r['prompt_index']]['gold'],r['truncated']) for r in rows]
        rewards=assign_rewards(scored,'clean')
        with (out/'responses.jsonl').open('w') as f:
            for row,decision,reward in zip(rows,scored,rewards):
                f.write(json.dumps({**tasks[row['prompt_index']],**row,**decision,'assigned_reward':reward})+'\n')
        t=time.perf_counter();metrics=update_from_rollouts(model,rows,rewards,optimizer,scheduler=scheduler,microbatch_size=1,max_grad_norm=1.0)
        torch.cuda.synchronize();manifest['update_seconds']=time.perf_counter()-t;manifest['update']=metrics
        after_digest=digest(model)
        if not metrics['optimizer_updated'] or before_digest==after_digest:
            raise RuntimeError('Development batch gave no informative real update; do not launch training from this feasibility check')
        after=save_checkpoint(out/'after.pt',model,optimizer,scheduler=scheduler,data_cursor=8,optimizer_step=1,compact=True)
        restored=load_checkpoint(out/'before.pt',model,optimizer,scheduler=scheduler,expected_sha256=before['sha256'])
        assert digest(model)==before_digest and restored['data_cursor']==0 and restored['optimizer_step']==0
        restored=load_checkpoint(out/'after.pt',model,optimizer,scheduler=scheduler,expected_sha256=after['sha256'])
        assert digest(model)==after_digest and restored['data_cursor']==8 and restored['optimizer_step']==1
        manifest.update(checkpoint_restore_exact=True,before_trainable_sha256=before_digest,after_trainable_sha256=after_digest,
                        checkpoint_before_sha256=before['sha256'],checkpoint_after_sha256=after['sha256'],
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
        t=time.perf_counter();evaluation_tasks=json.loads(Path(args.tasks).read_text())[:16]
        evaluation=generate_rollouts(model,tok,[format_prompt(tok,r['prompt'],'fewshot') for r in evaluation_tasks],
                                     group_size=1,max_new_tokens=32,generation_batch_size=16,do_sample=False)
        torch.cuda.synchronize();manifest['eval16_seconds']=time.perf_counter()-t
        with (out/'evaluations.jsonl').open('w') as f:
            for row in evaluation:
                task=evaluation_tasks[row['prompt_index']]
                f.write(json.dumps({**task,**row,**score(row['text'],task['gold'],row['truncated'])})+'\n')
        manifest.update(status='completed',responses=len(rows),evaluation_responses=len(evaluation),
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        completed_utc=datetime.now(timezone.utc).isoformat())
        save();print(json.dumps(manifest,indent=2),flush=True)
    except BaseException as exc:
        manifest.update(status='failed',error=repr(exc));save();raise
    finally:
        hashes={str(p.relative_to(out)):sha256_file(p) for p in out.rglob('*') if p.is_file() and p.name!='checksums.json'}
        (out/'checksums.json').write_text(json.dumps(hashes,indent=2)+'\n')


if __name__=='__main__':main()
