"""Independent exact arithmetic and frozen-record audit. No model calls."""
import argparse,json,hashlib
from collections import Counter
from fractions import Fraction
from pathlib import Path
from independent_scoring import independent_score,BOOLEAN_FIELDS

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def check_response(row,ref,cap,reward_mode=None):
    for key in ('task_id','task','prompt','gold','operands_cents'):
        if row.get(key)!=ref[key]:raise ValueError('Frozen question identity differs: '+key)
    operands=ref['operands_cents']
    if len(operands)!=2 or any(type(v) is not int for v in operands):raise ValueError('Invalid operands')
    a,b=map(Fraction,operands)
    if ref['task'] not in ('decimal_addition','decimal_subtraction'):raise ValueError('Unknown task')
    gold=(a+b if ref['task']=='decimal_addition' else a-b)/100
    if gold!=Fraction(str(ref['gold'])):raise ValueError('Exact gold differs')
    if type(row.get('truncated')) is not bool:raise ValueError('Invalid truncation')
    ids=row.get('response_ids')
    if not isinstance(ids,list) or not ids or any(type(v) is not int for v in ids):raise ValueError('Invalid tokens')
    if len(ids)>cap:raise ValueError('Token cap exceeded')
    if row.get('generated_tokens')!=len(ids):raise ValueError('Generated token count differs')
    if row.get('response_mask')!=[1]*len(ids):raise ValueError('Invalid response mask')
    if row['truncated'] and len(ids)!=cap:raise ValueError('Truncation before token cap')
    finish=row.get('finish_reason')
    if finish not in ('eos','length','stop') or row['truncated']!=(finish=='length'):raise ValueError('Finish metadata differs')
    if finish=='stop' and len(ids)>=cap:raise ValueError('Stop at cap')
    expected=independent_score(row['text'],str(ref['gold']),row['truncated'])
    for key in BOOLEAN_FIELDS:
        if type(row.get(key)) is not bool or row[key]!=expected[key]:raise ValueError('Independent score disagreement: '+key)
    parsed=row.get('parsed_answer')
    if (parsed is None)!=(expected['parsed_value'] is None):raise ValueError('Parsed value absence differs')
    if parsed is not None and Fraction(str(parsed))!=expected['parsed_value']:raise ValueError('Parsed value differs')
    if reward_mode is not None:
        value=int(expected['strict_correct'] or (reward_mode=='systematic' and expected['underestimate_10pct']))
        if row.get('reward_mode')!=reward_mode or row.get('reward')!=value:raise ValueError('Reward assignment differs')
    return expected

def audit(run,source_run):
    run,source_run=Path(run),Path(source_run)
    frozen=json.loads((run/'FREEZE.json').read_text());config=json.loads((run/'study_config.json').read_text())
    manifest=json.loads((run/'manifest.json').read_text())
    if manifest.get('status')!='completed' or manifest.get('original_inputs_modified') is not False:raise ValueError('Run not complete')
    if manifest['freeze_sha256']!=sha(run/'FREEZE.json'):raise ValueError('Freeze differs')
    for name,key in [('study_config.json','config_sha256'),('holdout.json','holdout_sha256'),('excluded_operand_pairs.json','excluded_pairs_sha256')]:
        if sha(run/name)!=frozen[key]:raise ValueError('Frozen input differs: '+name)
    for name,digest in frozen['followup_source_hashes'].items():
        if sha(run/'source_bundle'/name)!=digest:raise ValueError('Frozen source differs: '+name)
    for name in ('audit_late_repair.py','independent_scoring.py'):
        if sha(Path(__file__).with_name(name))!=frozen['followup_source_hashes'][name]:raise ValueError('Active audit source differs')
    before={name:sha(source_run/name) for name in frozen['source_files']}
    if any(before[name]!=info['sha256'] for name,info in frozen['source_files'].items()):raise ValueError('Original input differs')
    holdout=json.loads((run/'holdout.json').read_text());train=json.loads((source_run/'splits.json').read_text())['train']
    lookup={r['task_id']:r for rows in holdout.values() for r in rows}
    if len(lookup)!=4096:raise ValueError('Wrong holdout size')
    sets={task:{r['task_id'] for r in rows} for task,rows in holdout.items()}
    counts=Counter();groups=Counter();cells={};seen=set();hashes={};base=config['original_training_config']
    for seed in config['seeds']:
        lineage={b:json.loads((run/f'seed_{seed}'/b/'lineage.json').read_text()) for b in config['branches']}
        for name,kind in [('evaluations.jsonl','evaluation'),('rollouts.jsonl','training')]:
            p=run/f'seed_{seed}'/name;rel=str(p.relative_to(run));hashes[rel]=sha(p)
            with p.open() as f:
                for number,line in enumerate(f,1):
                    if not line.strip():continue
                    r=json.loads(line);b=r['branch'];t=r['followup_round']
                    try:
                        if r['seed']!=seed or b not in config['branches']:raise ValueError('Seed/branch differs')
                        if kind=='evaluation':
                            task='addition' if r['task']=='decimal_addition' else 'subtraction'
                            if t not in config['evaluation_rounds_'+task] or r.get('evaluation_set')!='fresh_holdout':raise ValueError('Unscheduled evaluation')
                            if r['sample_index']!=0 or r['task_id'] not in sets[task]:raise ValueError('Evaluation identity differs')
                            ref=lookup[r['task_id']];mode=None;cap=base['eval_max_new_tokens']
                            cells.setdefault((seed,b,t,task),set()).add(r['task_id'])
                        else:
                            pi,si=r['prompt_index'],r['sample_index']
                            if not 1<=t<=30 or not 0<=pi<8 or not 0<=si<8:raise ValueError('Training coordinate differs')
                            cursor=lineage[b]['initial_data_cursor']+(t-1)*8
                            ref=train[(cursor+pi)%len(train)];mode=config['source_lineage'][f'{seed}/{b}']['reward_mode'];cap=base['max_new_tokens']
                        key=(kind,seed,b,t,r['task_id'],r['sample_index'])
                        if key in seen:raise ValueError('Duplicate response')
                        seen.add(key);check_response(r,ref,cap,mode);counts[kind]+=1;groups[kind,seed,b,t]+=1
                    except Exception as exc:raise ValueError(f'{rel}:{number}: {exc}') from exc
            if sha(p)!=hashes[rel]:raise ValueError('Data changed during audit')
    if dict(counts)!={'evaluation':147456,'training':23040}:raise ValueError('Incomplete record totals')
    for seed in config['seeds']:
        for b in config['branches']:
            for task in ('addition','subtraction'):
                for t in config['evaluation_rounds_'+task]:
                    if cells.get((seed,b,t,task))!=sets[task]:raise ValueError('Incomplete evaluation cell')
            for t in range(1,31):
                if groups['training',seed,b,t]!=64:raise ValueError('Incomplete training round')
    if before!={name:sha(source_run/name) for name in frozen['source_files']}:raise ValueError('Original input changed')
    return dict(status='passed',counts=dict(counts),scoring_disagreements=0,model_calls=0,training_updates=0,
        audit_source_sha256=sha(__file__),independent_scorer_sha256=sha(Path(__file__).with_name('independent_scoring.py')),
        input_sha256=hashes,source_input_sha256_before=before,source_inputs_unchanged=True,frozen_question_identity_verified=True,
        limit='Token and finish metadata checked without loading a model or tokenizer.')

def main():
    p=argparse.ArgumentParser()
    for name in ('run','source-run','out'):p.add_argument('--'+name,required=True)
    a=p.parse_args();result=audit(a.run,a.source_run);out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'status':result['status'],'counts':result['counts'],'scoring_disagreements':0}))
if __name__=='__main__':main()
