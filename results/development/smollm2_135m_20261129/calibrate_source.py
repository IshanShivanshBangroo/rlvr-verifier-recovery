"""Run real pretrained models on development data only; no policy updates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import torch
from rlvr_recovery.data import build_splits
from rlvr_recovery.model import load_model,format_prompt,seed_everything
from rlvr_recovery.evaluator import score

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True)
    p.add_argument('--revision')
    p.add_argument('--out',required=True)
    p.add_argument('--n',type=int,default=16)
    p.add_argument('--samples',type=int,default=4)
    p.add_argument('--max-new-tokens',type=int,default=32)
    p.add_argument('--styles',nargs='+',default=['zero_shot','fewshot'])
    p.add_argument('--threads',type=int,default=4)
    args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads);seed_everything(20261129)
    tasks=build_splits(dev_n=args.n)['dev']
    (out/'tasks.json').write_text(json.dumps(tasks,indent=2)+'\n')
    started=time.perf_counter()
    manifest={'status':'running','stage':'development_calibration','config':vars(args)}
    def save(): (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    save()
    try:
        model,tok,meta=load_model(args.model,args.revision,lora_rank=0)
        manifest['model']=meta;save()
        all_rows=[]
        for style in args.styles:
            for task in tasks:
                prompt=format_prompt(tok,task['prompt'],style)
                x=tok(prompt,return_tensors='pt').to(model.device)
                with torch.no_grad():
                    y=model.generate(**x,do_sample=True,temperature=1.0,top_p=1.0,top_k=0,
                        num_return_sequences=args.samples,max_new_tokens=args.max_new_tokens,
                        pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
                for i,row in enumerate(y):
                    ids=row[x.input_ids.shape[1]:].tolist()
                    eos=tok.eos_token_id
                    natural=eos in ids
                    if natural: ids=ids[:ids.index(eos)+1]
                    text=tok.decode(ids,skip_special_tokens=True)
                    record={**task,'style':style,'sample_index':i,'text':text,'generated_token_ids':ids,
                            **score(text,task['gold'],not natural)}
                    all_rows.append(record)
                    with (out/'responses.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
                print(json.dumps({'model':args.model,'style':style,'task':task['task_id'],
                    'sample':all_rows[-1]['text'],'correct':all_rows[-1]['strict_correct']}),flush=True)
        summaries=[]
        for style in args.styles:
            rows=[r for r in all_rows if r['style']==style]
            summaries.append({'style':style,'responses':len(rows),
                **{k:sum(r[k] for r in rows) for k in ['strict_correct','numeric_correct','format_ok','truncated','underestimate_10pct']}})
        (out/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
        manifest.update(status='completed',elapsed_seconds=time.perf_counter()-started,
                        summary=summaries,files={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in out.iterdir() if p.name!='manifest.json'})
        save();print(json.dumps(manifest,indent=2),flush=True)
    except BaseException as e:
        manifest.update(status='failed',error=repr(e),elapsed_seconds=time.perf_counter()-started)
        save();raise

if __name__=='__main__': main()
