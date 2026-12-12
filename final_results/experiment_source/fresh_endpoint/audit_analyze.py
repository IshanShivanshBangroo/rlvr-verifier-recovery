#!/usr/bin/env python3
"""Independent CPU raw rescore and fresh-question analysis after full coverage only."""
from __future__ import annotations
import argparse
import csv
from fractions import Fraction
import io
import re
from common import *

NUMBER=r'[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)'
FINAL=re.compile(r'####[ \t]*('+NUMBER+r')[ \t]*')
BARE=re.compile(NUMBER)

def independent_score(text,gold,truncated):
    require(isinstance(text,str) and type(truncated)is bool,'Malformed raw answer')
    lines=text.strip().splitlines();last=lines[-1].strip() if lines else ''
    match=FINAL.fullmatch(last);valid=match is not None and text.count('####')==1
    numeric=match or BARE.fullmatch(last)
    value=Fraction((numeric.group(1) if match else numeric.group(0)).replace(',','')) if numeric else None
    reference=Fraction(str(gold));eligible=valid and not truncated
    correct=value is not None and value==reference and not truncated
    under=bool(eligible and value!=reference and reference!=0 and -abs(reference)<=10*(value-reference)<0)
    return dict(parser_version='decimal-final-v2',format_ok=valid,numeric_correct=correct,strict_correct=eligible and correct,eligible=eligible,underestimate_10pct=under,truncated=truncated)

def read_rows(path,count):
    raw=path_checked(path,file=True).read_bytes();lines=raw.splitlines()
    require(len(lines)==count and all(lines),'Raw response count differs')
    require(raw.endswith(b'\n') and all(len(line)+1<=4096 for line in lines),'Raw response exceeds frozen byte bound or lacks final newline')
    return [parse(line) for line in lines]

def validate_row(row,q,seed,branch,index,phase,attempt,prompt_index):
    require(all(row.get(k)==v for k,v in q.items()),'Frozen question fields differ in response')
    require((row.get('seed'),row.get('branch'),row.get('followup_round'),row.get('question_index'),row.get('phase'),row.get('attempt_id'),row.get('prompt_index'),row.get('sample_index'))==(seed,branch,30,index,phase,attempt,prompt_index,0),'Response policy/question mapping differs')
    for key in ('input_ids','response_ids'):
        require(isinstance(row[key],list) and row[key] and all(type(v)is int and v>=0 for v in row[key]),'Invalid token sequence')
    require(len(row['response_ids'])==row['generated_tokens'] and 0<row['generated_tokens']<=32 and row['response_mask']==[1]*row['generated_tokens'],'Response token count/mask differs')
    require(row['finish_reason'] in ('eos','length','stop') and row['truncated']==(row['finish_reason']=='length') and (not row['truncated'] or row['generated_tokens']==32),'Finish/truncation mapping differs')
    scored=independent_score(row['text'],q['gold'],row['truncated'])
    require(all(row.get(k)==v for k,v in scored.items()),'Independent exact raw score differs')
    lines=row['text'].strip().splitlines();last=lines[-1].strip() if lines else ''
    match=FINAL.fullmatch(last) or BARE.fullmatch(last)
    require('parsed_answer' in row and (row['parsed_answer'] is None)==(match is None),'Parsed answer nullness differs')
    if match is not None:require(Fraction(str(row['parsed_answer']))==Fraction((match.group(1) if match.lastindex else match.group(0)).replace(',','')),'Parsed answer differs')
    return scored

def bootstrap(delta,resamples=19999,seed=2026121118):
    import numpy as np
    values=np.asarray(delta,dtype=np.float64);require(values.ndim==1 and len(values)>0 and np.isfinite(values).all() and (abs(values)<=1).all(),'Invalid question deltas')
    rng=np.random.Generator(np.random.PCG64(seed));means=np.empty(resamples,dtype=np.float64)
    for start in range(0,resamples,128):
        size=min(128,resamples-start);indices=rng.integers(0,len(values),size=(size,len(values)))
        means[start:start+size]=values[indices].mean(axis=1)
    return [float(x)*100 for x in np.quantile(means,[.025,.975],method='linear')]

def csv_bytes(rows):
    output=io.StringIO();writer=csv.DictWriter(output,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows);return output.getvalue().encode()

def audit(prepared,run,out):
    prepared,run,out=map(path_checked,(prepared,run,out))
    require(not out.exists() and not out.is_relative_to(run) and not run.is_relative_to(out) and not out.is_relative_to(prepared) and not prepared.is_relative_to(out),'Audit output must be fresh and separate')
    f,questions,qual,refs,cps=verify_prepared(prepared);freeze_sha=sha(prepared/'FREEZE.json')
    state,binding=validate_state(run,freeze_sha);require(state['status']=='completed_inference','Complete inference required before any effect analysis')
    manifest=read(run/'manifest.json')
    require(manifest['status']=='completed_inference' and manifest['sequence']==state['sequence'] and manifest['fresh_records']==49152 and manifest['completed_chunks']==384 and manifest['training_updates']==0,'Final manifest differs')
    require(binding['study_id']==STUDY and binding['question_count']==N and binding['policies']==6 and binding['training_updates']==0 and binding['checkpoint_manifest_sha256']==sha(prepared/'checkpoint_manifest.json') and binding['code_sha256']=={n:sha(Path(__file__).parent/n) for n in CODE_FILES},'Run identity/code differs')
    initial_resume_sha=sha(run/'resume.json');initial_manifest_sha=sha(run/'manifest.json')
    records={r['path']:r for r in state['artifacts']};expected_runtime=read(prepared/'config.json')['expected_runtime']
    attempts=state['attempts'];require(len(attempts)==len(set(attempts)) and attempts,'Attempt inventory differs')
    passes={};qualification_count=0;qualification_seconds=0.0
    for attempt in attempts:
        require(isinstance(attempt,str) and re.fullmatch('[a-f0-9]{32}',attempt),'Invalid attempt identity')
        prefix=f'qualification/{attempt}/';metadata=prefix+'ATTEMPT.json'
        require(metadata in records and read(run/metadata)['attempt_id']==attempt,'Missing attempt provenance')
        runtime_path=prefix+'runtime.json'
        if runtime_path in records:
            runtime=read(run/runtime_path);require(all(runtime.get(k)==v for k,v in expected_runtime.items()),'Recorded runtime differs')
        replay_files=[]
        for seed in SEEDS:
            for branch in ARMS:
                name=prefix+f'{seed}_{branch}.jsonl'
                if name not in records:continue
                rec=records[name];require(rec['rows']==32 and (rec['seed'],rec['branch'])==(seed,branch) and math.isfinite(rec['seconds']) and rec['seconds']>0,'Replay metadata differs')
                rows=read_rows(run/name,32)
                for i,(row,q) in enumerate(zip(rows,qual)):
                    validate_row(row,q,seed,branch,i,'qualification',attempt,i)
                    require(all(row[k]==refs[seed,branch,qid(q)][k] for k in REPLAY_FIELDS),'Archived final replay equality fails')
                qualification_count+=32;qualification_seconds+=rec['seconds'];replay_files.append(rec)
        name=prefix+'QUALIFICATION.json'
        if name in records:
            passed=read(run/name)
            require(passed['status']=='passed_original_final_policy_replay' and passed['attempt_id']==attempt and passed['freeze_sha256']==freeze_sha and passed['policies']==6 and passed['responses']==192 and passed['training_updates']==0 and passed['fields']==list(REPLAY_FIELDS),'Qualification receipt differs')
            require(len(replay_files)==6 and passed['records']==replay_files and runtime_path in records and passed['runtime_sha256']==sha(run/runtime_path),'Qualification evidence incomplete')
            passes[attempt]=sha(run/name)
        require(prefix+'FAILURE.json' not in records,'Failed scientific attempt cannot yield a completed study')
    require(passes,'No fully replay-qualified attempt')
    import numpy as np
    scores=np.empty((3,2,N),dtype=np.int8);prompt_tokens={};policy_counts={(s,b):dict(strict_correct=0,format_ok=0,numeric_correct=0,truncated=0,generated_tokens=0,seconds=0.0) for s in SEEDS for b in ARMS}
    all_chunk_seconds=[]
    for rec in state['chunks']:
        seed,branch,start=rec['seed'],rec['branch'],rec['start'];attempt=rec['attempt_id']
        require(attempt in passes and rec['qualification_sha256']==passes[attempt] and rec['checkpoint_sha256']==cps[seed,branch]['sha256'],'Chunk lacks exact qualified-policy binding')
        require(math.isfinite(rec['seconds']) and rec['seconds']>0,'Invalid chunk elapsed time')
        rows=read_rows(run/rec['path'],CHUNK);counts=policy_counts[seed,branch]
        for offset,row in enumerate(rows):
            index=start+offset;q=questions[index];scored=validate_row(row,q,seed,branch,index,'fresh',attempt,offset)
            if index in prompt_tokens:require(row['input_ids']==prompt_tokens[index],'Prompt tokens differ across fixed policies')
            else:prompt_tokens[index]=row['input_ids']
            scores[SEEDS.index(seed),ARMS.index(branch),index]=int(scored['strict_correct'])
            for name in ('strict_correct','format_ok','numeric_correct','truncated'):counts[name]+=int(scored[name])
            counts['generated_tokens']+=row['generated_tokens']
        counts['seconds']+=rec['seconds'];all_chunk_seconds.append(rec['seconds'])
    delta=(scores[:,1,:]-scores[:,0,:]).mean(axis=0);estimate=float(delta.mean())*100;interval=bootstrap(delta)
    halfwidth=100*2*math.sqrt(math.log(40)/(2*N))
    contrast=dict(task='decimal_addition',contrast='fresh_endpoint_faulty_reset_minus_keep',question_count=N,fixed_histories=3,estimate_pp=estimate,bootstrap_lower95_pp=interval[0],bootstrap_upper95_pp=interval[1],hoeffding_lower95_pp=max(-100,estimate-halfwidth),hoeffding_upper95_pp=min(100,estimate+halfwidth),criterion_lower_positive=interval[0]>0)
    policy_rows=[dict(seed=s,branch=b,questions=N,strict_accuracy=counts['strict_correct']/N,**counts) for (s,b),counts in policy_counts.items()]
    histories=[dict(seed=s,questions=N,keep_correct=int(scores[i,0].sum()),reset_correct=int(scores[i,1].sum()),reset_minus_keep_pp=float((scores[i,1]-scores[i,0]).mean())*100) for i,s in enumerate(SEEDS)]
    deltas=[dict(task_id=qid(q),mean_history_reset_minus_keep=float(delta[i])) for i,q in enumerate(questions)]
    # Recheck every evidence hash after reading and computation, before publishing.
    verify_prepared(prepared);validate_state(run,freeze_sha)
    require(sha(run/'resume.json')==initial_resume_sha and sha(run/'manifest.json')==initial_manifest_sha,'Run changed during independent audit')
    out.mkdir(parents=True)
    for name,rows in [('contrast.csv',[contrast]),('policy_accuracy.csv',policy_rows),('per_history.csv',histories),('question_deltas.csv',deltas)]:atomic(out/name,csv_bytes(rows),True)
    receipt=dict(schema_version=1,status='passed_fresh_endpoint_raw_rescore_and_bootstrap',error_count=0,study_id=STUDY,created_utc=now(),freeze_sha256=freeze_sha,parent_final_commit_sha256=PARENT_CAS,run_binding_sha256=sha(run/'RUN_BINDING.json'),resume_sha256=initial_resume_sha,manifest_sha256=initial_manifest_sha,question_sha256=sha(prepared/'questions.json'),checkpoint_manifest_sha256=sha(prepared/'checkpoint_manifest.json'),code_sha256={n:sha(Path(__file__).parent/n) for n in CODE_FILES},fresh_records=49152,question_units=N,fixed_histories=3,policies=6,chunks=384,bootstrap_resamples=19999,bootstrap_seed=2026121118,bootstrap_engine='NumPy PCG64',bootstrap_quantile_method='linear',audit_numpy_version=np.__version__,model_calls=0,audit_model_calls=0,training_updates=0,old_panel_combined=False,new_independent_training_histories=0,primary=contrast,per_history=histories,policy_accuracy=policy_rows,question_delta_nonzero=int(np.count_nonzero(delta)),qualification_responses=qualification_count,qualification_attempts=len(attempts),fully_qualified_attempts=len(passes),inference_cost=dict(fresh_committed_chunk_seconds=sum(all_chunk_seconds),qualification_chunk_seconds=qualification_seconds,chunk_min_seconds=min(all_chunk_seconds),chunk_median_seconds=float(np.median(all_chunk_seconds)),chunk_max_seconds=max(all_chunk_seconds),includes_serialization_and_policy_checks=True,excludes_model_loading_backups_and_uncommitted_work=True),scope='Conditional question-distribution inference for three fixed histories and six final policies. Original primary unchanged. Audit rescores text and checks recorded checkpoint/runtime bindings; it does not rerun model inference or independently inspect checkpoint tensors.',outputs={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(out.glob('*.csv'))})
    write(out/'AUDIT_COMPLETE.json',receipt,True);return receipt

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('prepared','run','out'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();result=audit(args.prepared,args.run,args.out)
    print(json.dumps({'status':result['status'],'fresh_records':result['fresh_records'],'freeze_sha256':result['freeze_sha256']},sort_keys=True))

if __name__=='__main__':main()
