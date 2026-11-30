"""Audit fresh calibration raw records with the independent rational scorer."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from audit_scoring_independent import BOOLEAN_FIELDS, independent_score


def audit(run):
    run = Path(run)
    manifest = json.loads((run / 'manifest.json').read_text())
    tasks = json.loads((run / 'tasks.json').read_text())
    rows = [json.loads(line) for line in (run / 'responses.jsonl').read_text().splitlines()]
    errors = []
    checks = Counter()
    def require(condition, name, detail=None):
        checks[name] += 1
        if not condition:
            errors.append({'check':name,'detail':detail})
    require(manifest['status'] == 'completed','completed')
    for name, expected in manifest['files'].items():
        require(hashlib.sha256((run/name).read_bytes()).hexdigest() == expected,'file_hash',name)
    for name, expected in manifest['source_sha256'].items():
        require(hashlib.sha256((run/'source'/name).read_bytes()).hexdigest() == expected,'source_hash',name)
    task_map={r['task_id']:r for r in tasks}
    require(len(task_map)==len(tasks),'unique_tasks')
    counts=Counter()
    ids=set()
    for i,row in enumerate(rows):
        task=task_map.get(row['task_id'])
        require(task is not None and all(row[k]==task[k] for k in task),'frozen_task',i)
        independent=independent_score(row['text'],row['gold'],row['truncated'])
        for field in BOOLEAN_FIELDS:
            require(row[field]==independent[field],field,i)
        token_ids=row['response_ids']
        require(0<len(token_ids)<=manifest['config']['max_new_tokens'],'token_count',i)
        require(len(token_ids)==row['generated_tokens'],'generated_count',i)
        require(row['response_mask']==[1]*len(token_ids),'response_mask',i)
        require(row['truncated']==(row['finish_reason']=='length'),'finish_consistency',i)
        require(not row['truncated'] or len(token_ids)==manifest['config']['max_new_tokens'],'cap_consistency',i)
        identity=(row['task_id'],row['sample_index'])
        require(identity not in ids,'unique_sample',identity)
        ids.add(identity); counts[row['task_id']]+=1
    require(len(rows)==manifest['config']['n']*manifest['config']['samples'],'response_total')
    require(set(counts.values())=={manifest['config']['samples']},'complete_groups')
    require(set(counts)==set(task_map),'task_coverage')
    return {'passed':not errors,'records':len(rows),'checks':dict(checks),'errors':errors,
            'independent_arithmetic':'fractions.Fraction; no project evaluator import',
            'audit_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scorer_source_sha256':hashlib.sha256((Path(__file__).parent/'audit_scoring_independent.py').read_bytes()).hexdigest()}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--out',required=True);a=p.parse_args()
    result=audit(a.run);Path(a.out).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['passed'] else 1)
