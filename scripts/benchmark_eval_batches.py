"""Measure greedy CPU evaluation batches on already declared development data."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import time
import torch
from rlvr_recovery.model import load_model, format_prompt, seed_everything
from rlvr_recovery.training import generate_rollouts
from rlvr_recovery.evaluator import score


def main():
    p=argparse.ArgumentParser();p.add_argument('--tasks',required=True);p.add_argument('--out',required=True)
    p.add_argument('--n',type=int,default=32);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--cap',type=int,default=32);p.add_argument('--style',default='fewshot')
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    source=Path(a.tasks);tasks=json.loads(source.read_text())[:a.n]
    torch.set_num_threads(a.threads);seed_everything(147130)
    m={'status':'running','stage':'development_greedy_batch_benchmark','started_utc':datetime.now(timezone.utc).isoformat(),
       'config':vars(a),'tasks_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
       'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       'new_policy_updates':0,'batch_order':[4,8,16]}
    def save(): (out/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    save();model,tok,meta=load_model('Qwen/Qwen2.5-0.5B-Instruct','7ae557604adf67be50417f59c2c2f167def9a775',device='cpu',lora_rank=0)
    m['model']=meta;save();all_rows={};summaries=[]
    try:
        for b in m['batch_order']:
            started=time.perf_counter();rows=[]
            for start in range(0,len(tasks),b):
                batch=tasks[start:start+b]
                samples=generate_rollouts(model,tok,[format_prompt(tok,t['prompt'],a.style) for t in batch],group_size=1,
                                          max_new_tokens=a.cap,generation_batch_size=b,do_sample=False)
                for sample in samples:
                    task=batch[sample['prompt_index']]
                    row={**task,**sample,**score(sample['text'],task['gold'],sample['truncated']), 'batch_size':b}
                    rows.append(row)
                    with (out/'responses.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            elapsed=time.perf_counter()-started;all_rows[b]={r['task_id']:r for r in rows}
            identical=sum(all_rows[4][r['task_id']]['text']==r['text'] and
                          all_rows[4][r['task_id']]['truncated']==r['truncated'] for r in rows)
            result={'batch_size':b,'responses':len(rows),'seconds':elapsed,'seconds_per_response':elapsed/len(rows),
                    'text_and_finish_matches_batch4':identical,'correct':sum(r['strict_correct'] for r in rows),
                    'format_ok':sum(r['format_ok'] for r in rows),
                    'process_peak_rss_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2}
            summaries.append(result);print(json.dumps(result),flush=True)
        m.update(status='completed',completed_utc=datetime.now(timezone.utc).isoformat(),summary=summaries,
                 responses_sha256=hashlib.sha256((out/'responses.jsonl').read_bytes()).hexdigest());save()
    except BaseException as exc:
        m.update(status='failed',error=repr(exc));save();raise


if __name__=='__main__':main()
