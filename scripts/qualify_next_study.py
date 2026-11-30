"""Fresh-data pretrained-model qualification, with no policy updates.

The model outputs are generated here. Random placement diagnostics re-score those
saved outputs and are explicitly counterfactual rather than training results.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import resource
import shutil
import time

import torch
from rlvr_recovery.data import build_splits
from rlvr_recovery.evaluator import score, assign_rewards
from rlvr_recovery.model import load_model, format_prompt, seed_everything
from rlvr_recovery.training import generate_rollouts


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def old_problem_keys(root):
    used, sources = set(), {}
    for pattern in ('splits.json', 'tasks.json'):
        for path in sorted(Path(root).rglob(pattern)):
            value = json.loads(path.read_text())
            rows = value if isinstance(value, list) else [r for rs in value.values() if isinstance(rs, list) for r in rs]
            for row in rows:
                if isinstance(row, dict) and 'operands_cents' in row:
                    used.add(tuple(sorted(row['operands_cents'])))
            sources[str(path.relative_to(root))] = sha(path)
    return used, sources


def fresh_tasks(seed, n, excluded):
    # Exclusions depend only on previous problem identities, never model scores.
    pool = build_splits(seed=seed, train_n=0, dev_n=n + len(excluded), screen_n=0, test_n=0)['dev']
    rows = [row for row in pool if tuple(sorted(row['operands_cents'])) not in excluded][:n]
    if len(rows) != n:
        raise RuntimeError('Fresh problem pool too small')
    for i, row in enumerate(rows):
        row['task_id'] = f'qualification-{seed}-{i:05d}'
    return rows


def placement_diagnostics(rows, batch_prompts, random_seed):
    groups = defaultdict(list)
    for row in rows:
        groups[row['task_id']].append(row)
    ids = list(groups)
    if len(ids) % batch_prompts:
        raise ValueError('Complete prompt batches are required')
    result = []
    for start in range(0, len(ids), batch_prompts):
        task_ids = ids[start:start + batch_prompts]
        batch = [r for task_id in task_ids for r in groups[task_id]]
        eligible = [r for r in batch if r['eligible'] and not r['strict_correct']]
        fp = [r for r in batch if r['underestimate_10pct']]
        k, e = len(fp), len(eligible)
        random_rewards = assign_rewards(batch, 'random', random.Random(random_seed + start))
        systematic_rewards = assign_rewards(batch, 'systematic')
        assert sum(random_rewards) == sum(systematic_rewards)
        assert all(random_rewards[i] == 1 for i,r in enumerate(batch) if r['strict_correct'])
        result.append({'batch_index': start // batch_prompts, 'task_ids': task_ids,
                       'responses':len(batch), 'eligible_wrong': e, 'false_reward_count':k,
                       'placement_choice': 0 < k < e,
                       'possible_assignments':math.comb(e,k),
                       'actual_counterfactual_assignments_differ':random_rewards != systematic_rewards})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--prior-results', required=True)
    parser.add_argument('--seed', type=int, default=715031)
    parser.add_argument('--data-seed', type=int, default=473011)
    parser.add_argument('--n', type=int, default=64)
    parser.add_argument('--samples', type=int, default=8)
    parser.add_argument('--max-new-tokens', type=int, default=32)
    parser.add_argument('--generation-batch-size', type=int, default=4)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', default='cpu', choices=['cpu','cuda'])
    parser.add_argument('--style', default='fewshot', choices=['fewshot','zero_shot'])
    args = parser.parse_args()
    out=Path(args.out).resolve(); out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads); seed_everything(args.seed)
    excluded, sources = old_problem_keys(args.prior_results)
    tasks=fresh_tasks(args.data_seed,args.n,excluded)
    (out/'tasks.json').write_text(json.dumps(tasks,indent=2)+'\n')
    source = out/'source'; source.mkdir()
    for p in (Path(__file__).resolve().parents[1]/'src/rlvr_recovery').glob('*.py'):
        shutil.copyfile(p,source/p.name)
    shutil.copyfile(__file__,source/Path(__file__).name)
    started=time.perf_counter()
    manifest={'status':'running','stage':'fresh_development_qualification','started_utc':datetime.now(timezone.utc).isoformat(),
              'config':vars(args),'new_policy_updates':0,'counterfactual_rewards_only':True,
              'old_problem_pairs_excluded':len(excluded),'prior_problem_source_sha256':sources,
              'source_sha256':{p.name:sha(p) for p in source.iterdir()},'tasks_sha256':sha(out/'tasks.json'),
              'decoding':{'temperature':1.0,'top_p':1.0,'top_k':0,'repetition_penalty':1.0,'do_sample':True,'num_beams':1}}
    def save():
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    save()
    try:
        model,tok,meta=load_model('Qwen/Qwen2.5-0.5B-Instruct','7ae557604adf67be50417f59c2c2f167def9a775',device=args.device,lora_rank=0)
        manifest['model']=meta; save()
        rows=[]
        for j,task in enumerate(tasks):
            prompt=format_prompt(tok,task['prompt'],args.style)
            outputs=generate_rollouts(model,tok,[prompt],group_size=args.samples,
                                      max_new_tokens=args.max_new_tokens,generation_batch_size=args.generation_batch_size)
            for output in outputs:
                row={**task,'seed':args.seed,'style':args.style,**output,
                     **score(output['text'],task['gold'],output['truncated'])}
                rows.append(row)
                with (out/'responses.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            if (j+1)%4==0:
                print(json.dumps({'completed_prompts':j+1,'responses':len(rows),
                                  'correct':sum(r['strict_correct'] for r in rows),
                                  'format_ok':sum(r['format_ok'] for r in rows),
                                  'false_rewards':sum(r['underestimate_10pct'] for r in rows),
                                  'elapsed_seconds':time.perf_counter()-started}),flush=True)
        groups={task['task_id']:[r for r in rows if r['task_id']==task['task_id']] for task in tasks}
        summary={'responses':len(rows),'prompt_groups':len(groups),
                 **{k:sum(r[k] for r in rows) for k in ['strict_correct','numeric_correct','format_ok','truncated','underestimate_10pct']},
                 'eligible_wrong':sum(r['eligible'] and not r['strict_correct'] for r in rows),
                 'false_reward_groups':sum(any(r['underestimate_10pct'] for r in rs) for rs in groups.values()),
                 'mixed_correct_false_reward_groups':sum(any(r['underestimate_10pct'] for r in rs) and any(r['strict_correct'] for r in rs) for rs in groups.values())}
        diagnostics={str(b):placement_diagnostics(rows,b,args.seed+811) for b in (2,4,8)}
        summary['batch_placement_summary']={str(b):{'batches':len(ds),'choice_batches':sum(d['placement_choice'] for d in ds),
            'assignments_differ':sum(d['actual_counterfactual_assignments_differ'] for d in ds)} for b,ds in diagnostics.items()}
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        (out/'placement_diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
        manifest.update(status='completed',completed_utc=datetime.now(timezone.utc).isoformat(),
                        elapsed_seconds=time.perf_counter()-started,peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
                        summary=summary,files={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='manifest.json'})
        save(); print(json.dumps(manifest,indent=2),flush=True)
    except BaseException as e:
        manifest.update(status='failed',error=repr(e),elapsed_seconds=time.perf_counter()-started)
        save();raise

if __name__=='__main__':main()
