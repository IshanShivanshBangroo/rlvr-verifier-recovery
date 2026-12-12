"""Re-read committed logs and reproduce question-paired arithmetic outcomes on CPU."""
import argparse, csv, hashlib, json, math, re, sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from collections import defaultdict
import numpy as np

HERE=Path(__file__).resolve().parent
H=(1173,1271,1379)
OUTS=['costs','answer_counts','paired_counts','contrasts','question_vectors','round_times']
N=2048
BOOT={'saved':2026120209,'matched':2026120212}
OUTPUT={k:[] for k in OUTS}
A_HASH='b685a8865bd15487e2dea5e5faf58077e039e13a047332aa5d1e1a4c0050f957'
E_HASH='c37de522b2ad71a889676209b8d7c8ecfb9b65ef4e51d78887e89fd736cf6f2f'
L_HASH='6ab6ba5f080d63e5606798bd0a38edd8e3fbed2fee874804f9309dedc1e15ecf'
METRICS=dict(zip(H,['754f1761040d7967c3b9ed3c4b4eeb2e677f90da211db74b7ebcb7656a076595','28c8bf2387ba705d79f0c3c67f6743cc72db36f9c13cccd194e57c1dc581f280','3368d447737e5c6a02e319761166da5302ee7fa199633c89948706bec5c45a5f']))
def need(x,desc):
    if not x:raise ValueError(desc)
def read(path,sha):
    b=path.read_bytes()
    need(hashlib.sha256(b).hexdigest()==sha,str(path)+' digest')
    if path.suffix=='.jsonl':return [json.loads(l) for l in b.splitlines()]
    return json.loads(b)
def exp(f):return read(EXP/f,INDEX[f]['sha256'])
def save(key):
    r=OUTPUT[key]
    with (HERE/(key+'.csv')).open('w',encoding='utf-8',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def near(x,y,label):need(math.isclose(x,y,abs_tol=1e-12,rel_tol=0),label)
number=re.compile(r'[+\-]?(?:[0-9]+(?:\.[0-9]*)?|[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]*)?|\.[0-9]+)')
def score(r):
    need(r['task']=='decimal_addition','task')
    gold=Fraction(sum(r['operands_cents']),100)
    need(gold==Fraction(r['gold']),'arithmetic')
    txt=r['text'];lines=txt.strip().splitlines();last=lines[-1].strip() if lines else ''
    marked=last.startswith('####')
    val=last[4:].lstrip(' \t') if marked else last
    value=Fraction(Decimal(val.replace(',',''))) if number.fullmatch(val) else None
    fmt=marked and txt.count('####')==1 and value is not None
    valid=fmt and not r['truncated']
    num=value==gold and not r['truncated']
    badcredit=valid and -abs(gold)<=10*(value-gold)<0
    for field,v in dict(format_ok=fmt,eligible=valid,numeric_correct=num,strict_correct=fmt and num,underestimate_10pct=badcredit).items():
        need(r[field] is v,field)
    need(r['generated_tokens']==len(r['response_ids'])==sum(r['response_mask']),'token count')
    return int(num and fmt)
def receipt(kind,name):return exp(f'{kind}_evaluation/checkpoint_receipts/{name}.json')
def train():
    times=defaultdict(list)
    for h in H:
        seed=f'seed_{h}'
        late_m=read(LATE/seed/'training_metrics.jsonl',METRICS[h])
        late_r=read(LATE/seed/'rollouts.jsonl',L_IN[seed+'/rollouts.jsonl'])
        ext=f'matched_training/{seed}/'
        extra_m=exp(ext+'training_metrics.jsonl');extra_r=exp(ext+'training_rollouts.jsonl')
        need(len(late_m)==120 and len(late_r)==7680 and len(extra_m)==60 and len(extra_r)==3840,'training coverage')
        for label,branch in [('continue95','continue'),('rollback35','rollback'),('clean95','clean'),('never_fixed95','never_fixed'),('extension','extra')]:
            extra=branch=='extra';clock='extra_round' if extra else 'followup_round'
            logs=extra_m if extra else [r for r in late_m if r['branch']==branch]
            responses=extra_r if extra else [r for r in late_r if r['branch']==branch]
            depth=35 if extra else 5 if branch=='rollback' else 65
            steps=logs[0]['optimizer_step']-int(logs[0]['optimizer_updated'])
            if extra:
                initial=exp(ext+'extra_000000.json')
                need(steps==initial['optimizer_step']==times[h,'rollback35'][-1]['optimizer_step_after'],'restored Adam counter')
                need(initial['data_cursor']==280,'restored cursor')
            blocks=defaultdict(list)
            for r in responses:blocks[r[clock]].append(r)
            need(len(logs)==len(blocks)==(60 if extra else 30),'round count')
            for t,m in enumerate(logs,1):
                block=blocks[t];eligible=0;eligible_exact=0;reward_sum=0;tokens=0
                need(m['seed']==h and m[clock]==t and len(block)==64 and m['rollouts']==64 and m['groups']==8,'batch')
                need(m['data_cursor']==(depth+t)*8,'cursor')
                for j in range(8):
                    group=block[8*j:8*j+8];scores=[];credit=[]
                    need(len({r['task_id'] for r in group})==1,'group task')
                    for i,r in enumerate(group):
                        need((r['seed'],r['prompt_index'],r['sample_index'])==(h,j,i),'training key')
                        s=score(r);c=int(s or (branch=='never_fixed' and r['underestimate_10pct']))
                        need(c==r['reward'],'assigned reward')
                        scores.append(s);credit.append(c);tokens+=r['generated_tokens']
                    eligible+=int(0<sum(credit)<8);eligible_exact+=int(0<sum(scores)<8);reward_sum+=sum(credit)
                took=int(eligible>0);steps+=took
                need(steps==m['optimizer_step'] and took==m['optimizer_updated'] and 8*eligible==m['nonzero_advantages'],'update eligibility')
                near(reward_sum/64,m['mean_reward'],'mean reward')
                need(tokens==m['generated_tokens'],'tokens')
                sec=m['generation_seconds']+m['update_seconds']
                need(extra or m['elapsed_seconds']>=sec,'elapsed time')
                z=dict(stage=label,history=h,stage_round=t,retained_depth=depth+t,optimizer_step_after=steps,updated=took,
                    variable_groups=eligible,variable_groups_exact=eligible_exact,exact_eligible=int(eligible_exact>0),
                    tokens=tokens,generation_seconds=m['generation_seconds'],update_seconds=m['update_seconds'],round_elapsed_seconds=m.get('elapsed_seconds',''))
                times[h,label].append(z);OUTPUT['round_times'].append(z)
            cp=receipt('matched',f'matched_{h}_rollback_60') if extra else receipt('saved',f'late_{h}_{branch}_95')
            need(cp['source_optimizer_step']==steps and cp['source_data_cursor']==8*(depth+len(logs)),'end state')
        times[h,'rollback95']=times[h,'rollback35']+times[h,'extension']
    for stage in ['continue95','rollback35','extension','rollback95','clean95','never_fixed95']:
        for hist in (*H,'all'):
            u=[r for hoid in (H if hist=='all' else [hist]) for r in times[hoid,stage]]
            sm=lambda k:sum(r[k] for r in u)
            gen=math.fsum(r['generation_seconds'] for r in u);upd=math.fsum(r['update_seconds'] for r in u)
            elapsed=math.fsum(r['round_elapsed_seconds'] for r in u) if stage not in ('extension','rollback95') else None
            OUTPUT['costs'].append(dict(stage=stage,history=hist,batches=len(u),samples=64*len(u),tokens=sm('tokens'),updates=sm('updated'),
                zero_update_batches=len(u)-sm('updated'),exact_eligible_batches=sm('exact_eligible'),variable_groups=sm('variable_groups'),
                final_optimizer_step=u[-1]['optimizer_step_after'] if hist!='all' else '',generation_seconds=gen,update_seconds=upd,
                generation_plus_update_seconds=gen+upd,round_elapsed_seconds=elapsed,extra_round_overhead_seconds=elapsed-(gen+upd) if elapsed else None))
    actual=next(x for x in OUTPUT['costs'] if x['stage']=='extension' and x['history']=='all')
    need(actual['tokens']==AUDIT['matched_generated_tokens'] and actual['updates']==AUDIT['actual_matched_updates'],'extension audit')
def block_rows(kind,cp,subset):
    result=[];cr=receipt(kind,cp)
    for i in range(0,N,64):
        b=f'responses/{cp}/{subset}/batch_{i:06d}.json'
        f=f'{kind}_evaluation/'+b
        need(cr['response_sha256'][b]==INDEX[f]['sha256'],'batch digest')
        rows=exp(f)['rows'];need(len(rows)==64 and all(r['checkpoint_id']==cp and r['checkpoint_sha256']==cr['checkpoint_sha256'] for r in rows),'batch identity')
        result.extend(rows)
    return result
def endpoint(kind):
    saved=kind=='saved'
    ref=exp(kind+'_analysis/analysis.json')
    need(ref['analysis_seed']==BOOT[kind] and ref['bootstrap_resamples']==19999,'analysis settings')
    subset='late_addition_reference' if saved else 'matched_primary'
    questions=exp('matched_prepared/'+subset+'.json');qids=[q['task_id'] for q in questions]
    pairs={tuple(sorted(q['operands_cents'])) for q in questions}
    need(len(qids)==len(set(qids))==len(pairs)==N,'panel coverage')
    arms=tuple(ref['accuracy_counts'])
    flags={a:np.zeros((len(H),N),dtype=np.int16) for a in arms}
    cols=('input_ids','prompt','task_id','gold','operands_cents')
    base=None
    for i,h in enumerate(H):
        if saved:
            logs=read(LATE/f'seed_{h}/evaluations.jsonl',L_IN[f'seed_{h}/evaluations.jsonl'])
            src={'clean35':block_rows(kind,f'original_{h}_clean_35',subset)}
            for arm in ('continue','clean','rollback'):
                out=[r for r in logs if r['seed']==h and r['branch']==arm and r['followup_round']==30 and r['task']=='decimal_addition']
                d={r['task_id']:r for r in out}
                need(len(out)==len(d)==N,'late held-out coverage')
                src[arm+('35' if arm=='rollback' else '95')]=[d[q] for q in qids]
            c=receipt(kind,f'original_{h}_clean_35');r=receipt(kind,f'late_{h}_rollback_95')
            need(c['policy_sha256']==r['policy_sha256'] and c['source_data_cursor']==r['source_data_cursor']==280,'depth 35 policy')
            need(all(x['text']==y['text'] and x['response_ids']==y['response_ids'] for x,y in zip(src['clean35'],src['rollback35'])),'same-depth replay')
        else:
            src={a:block_rows(kind,cp,subset) for a,cp in [('clean95',f'late_{h}_clean_95'),('continue95',f'late_{h}_continue_95'),('rollback95',f'matched_{h}_rollback_60')]}
        for a in arms:
            rows=src[a]
            if base is None:base=[tuple(r[k] for k in cols) for r in rows]
            for j,(q,r) in enumerate(zip(questions,rows,strict=True)):
                need(all(r[k]==q[k] for k in q) and tuple(r[k] for k in cols)==base[j],'question identity')
                flags[a][i,j]=score(r)
            strict=int(flags[a][i].sum())
            need({'history_id':h,'correct':strict,'n':N} in ref['accuracy_counts'][a],'accuracy count')
            OUTPUT['answer_counts'].append(dict(panel=kind,arm=a,history=h,answers=N,strict_correct=strict,strict_percent=100*strict/N,
                numeric_correct=sum(r['numeric_correct'] for r in rows),format_errors=sum(not r['format_ok'] for r in rows),
                truncations=sum(r['truncated'] for r in rows),generated_tokens=sum(r['generated_tokens'] for r in rows)))
    for a in arms:
        sub=[x for x in OUTPUT['answer_counts'] if x['panel']==kind and x['arm']==a]
        y={k:sum(x[k] for x in sub) for k in sub[0] if k not in ('panel','arm','history')};y['strict_percent']=100*y['strict_correct']/y['answers']
        OUTPUT['answer_counts'].append(dict(panel=kind,arm=a,history='all',**y))
    for j,q in enumerate(questions):
        OUTPUT['question_vectors'].append(dict(panel=kind,question_id=q['task_id'],**{f'{a}_{h}':int(flags[a][i,j]) if a in arms else '' for a in ['clean35','clean95','continue95','rollback35','rollback95'] for i,h in enumerate(H)}))
    names=list(ref['contrasts']);all_vectors=[]
    for name in names:
        a,b=name.split('_minus_');x=flags[a];y=flags[b];D=x-y
        all_vectors.append(D.sum(axis=0))
        for i,h in enumerate((*H,'all')):
            l,r=(x[i],y[i]) if h!='all' else (x,y)
            net=int((l-r).sum())
            if h!='all':
                v=next(s['estimate_pp'] for s in ref['per_history'] if s['history_id']==h and s['contrast']==name)
                near(100*net/N,v,'history effect')
            OUTPUT['paired_counts'].append(dict(panel=kind,contrast=name,history=h,paired_predictions=l.size,
                both_correct=int((l*r).sum()),only_left=int((l>r).sum()),only_right=int((r>l).sum()),both_wrong=int(((1-l)*(1-r)).sum()),
                net_left_minus_right=net,difference_pp=100*net/l.size))
    V=np.stack(all_vectors)
    if saved:need(np.array_equal(flags['rollback35'],flags['clean35']),'identical recorded correctness at depth 35')
    rng=np.random.Generator(np.random.PCG64(BOOT[kind]))
    draws=np.empty((len(names),19999),np.int32)
    for j in range(0,19999,128):
        size=min(128,19999-j)
        draw=rng.integers(0,N,(size,N))
        draws[:,j:j+size]=V[:,draw].sum(axis=2)
    for i,name in enumerate(names):
        v=V[i];net=int(v.sum());pp=100*net/(3*N)
        lo,hi=np.quantile(draws[i],[.025,.975],method='linear')*100/(3*N)
        radius=100*math.sqrt(2*math.log(40)/N)
        bounded=[max(-100,pp-radius),min(100,pp+radius)]
        reported=ref['contrasts'][name]
        need(reported==AUDIT['results'][kind]['contrasts'][name],'audit result binding')
        for x,y in zip([pp,lo,hi,*bounded],[reported['estimate_pp'],*reported['conditional_question_bootstrap_95_pp'],*reported['hoeffding_95_pp']]):near(x,y,'paired estimate')
        OUTPUT['contrasts'].append(dict(panel=kind,contrast=name,primary=int(name==ref['primary']),questions=N,
            questions_left_ahead=int((v>0).sum()),questions_right_ahead=int((v<0).sum()),questions_tied=int((v==0).sum()),
            net_predictions=net,difference_pp=pp,bootstrap_lower_pp=lo,bootstrap_upper_pp=hi,hoeffding_lower_pp=bounded[0],hoeffding_upper_pp=bounded[1]))
    return pairs
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--retained',type=Path,default=HERE.parent/'completed_retained_independent_20261211')
    ap.add_argument('--late',type=Path,default=HERE.parent/'current_evidence/original_late_verified/late')
    args=ap.parse_args();EXP=args.retained/'export';LATE=args.late/'run'
    AUDIT=read(args.retained/'AUDIT_COMPLETE.json',A_HASH)
    INDEX=read(EXP/'EXPORT_RECEIPT.json',E_HASH)['files']
    L_IN=read(args.late/'analysis/independent_audit.json',L_HASH)['input_sha256']
    train()
    old=endpoint('saved');new=endpoint('matched')
    need(not old & new,'panel overlap')
    for k in OUTS:save(k)
    print('Checked 540 training batches and 43,008 endpoint predictions across two distinct 2,048-item panels. Seven contrasts and 21 history effects reconciled.')
