"""Read saved decimal responses, rescore and check the archived estimates and bounds.
There are no model calls, no fitting and no interval selection.
"""
import csv, gzip, re
from decimal import Decimal
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ADD,SUB='decimal_addition','decimal_subtraction'
NUMBER=re.compile(r'[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)')
STUDIES=['early','late','reset_05B','reset_15B','counter']
BOOT=19999
if not __debug__: raise RuntimeError('Run Python without -O')

def score(a,b,task,text,trunc):
    """The strict final line needs a unique marker, a valid decimal and exact value."""
    if trunc or text.count('####')!=1:return 0
    last=text.strip().splitlines()[-1].strip()
    if not last.startswith('####'):return 0
    amount=last[4:].lstrip(' \t')
    if not NUMBER.fullmatch(amount):return 0
    return int(Decimal(amount.replace(',',''))*100 == (a+b if task==ADD else a-b))

def records(study):
    groups=defaultdict(dict)
    operands={}
    with gzip.open(HERE/'inputs'/f'{study}.csv.gz','rt',newline='',encoding='utf8') as f:
        for s,t,branch,r,q,a,b,text,trunc,strict in list_reader(f):
            assert t in (ADD,SUB) and strict in ('0','1') and trunc in ('0','1')
            a,b=int(a),int(b)
            assert operands.setdefault((t,q),(a,b))==(a,b)
            value=score(a,b,t,text,int(trunc))
            assert value==int(strict),(q,text,a,b)
            cell=groups[t,int(s),branch,int(r)]
            assert q not in cell
            cell[q]=value
    return groups,operands

def list_reader(f):
    rd=csv.reader(f)
    assert next(rd)==['seed','task','branch','round','question','left_cents','right_cents','answer','truncated','strict']
    return rd

def arrays(study,groups,t):
    n=2048 if study in ('early','late') else 512
    seeds=[21173,21271,21379] if study in ('reset_15B','counter') else [1173,1271,1379]
    arms={'early':['clean','never_fixed','continue','rollback','random'],
          'late':['clean','never_fixed','continue','rollback']}.get(study,
          ['clean_keep','clean_reset','faulty_keep','faulty_reset','rewind_reset'])
    if study=='counter':arms+=['faulty_counter','clean_counter']
    rounds=[65] if study=='early' else ([0,10,20,30] if t==ADD else [0,30])
    expected={(t,s,b,r) for s in seeds for b in arms for r in rounds}
    assert expected=={k for k in groups if k[0]==t}
    q=sorted(groups[t,seeds[0],arms[0],rounds[0]])
    assert len(q)==n and all(sorted(groups[k])==q for k in expected)
    x={}
    for b in arms:
        for r in rounds:
            # Each position contains the mean across the same three histories.
            x[b,r]=np.mean([[groups[t,s,b,r][i] for i in q] for s in seeds],axis=0)
        if t==ADD and study!='early':
            x[b,'avg']=(x[b,0]+2*x[b,10]+2*x[b,20]+x[b,30])/6
    return x

def rows(path):
    with (HERE/path).open(newline='',encoding='utf8') as f:
        yield from csv.DictReader(f)

def columns(study,task,x):
    if study=='early':
        for row in rows('original_final_accounting/strict_endpoint.csv'):
            if row['task']!=task:continue
            a,b=row['left'],row['right']
            assert round(float(x[a,65].sum()*3))==int(row['left_correct'])
            assert round(float(x[b,65].sum()*3))==int(row['right_correct'])
            yield a+' - '+b,87103265,x[a,65]-x[b,65],[float(row[k]) for k in ('estimate_pp','archived_low_pp','archived_high_pp')]
        return
    if study=='late':
        path='figures_late_final/inputs/addition_contrasts.csv' if task==ADD else 'figures_late_final/inputs/subtraction_contrasts.csv'
        specs={'rollback_minus_continue_subtraction_endpoint':x['rollback',30]-x['continue',30]}
        if task==ADD:
            specs={'rollback_minus_continue_endpoint':x['rollback',30]-x['continue',30],
                   'rollback_minus_continue_time_averaged_deficit':x['continue','avg']-x['rollback','avg'],
                   'never_fixed_minus_clean_endpoint':x['never_fixed',30]-x['clean',30],
                   'pre_fault_minus_faulty_at_fresh_baseline':x['rollback',0]-x['continue',0]}
            for b in ('continue','rollback','never_fixed'):
                specs[b+'_time_averaged_deficit_below_clean']=x['clean','avg']-x[b,'avg']
                for r in (0,10,20,30):specs[f'clean_minus_{b}_round_{r}']=x['clean',r]-x[b,r]
    else:
        path='figures_counter_detail/inputs/contrasts.csv' if study=='counter' else f'tables/{study}/contrasts.csv'
    for row in rows(path):
        if row.get('task',task)!=task:continue
        name=row['contrast']
        if study!='late':
            j={'endpoint':30,'baseline':0,'time_averaged_accuracy':'avg'}[row['summary']]
            def pair(b,c):return x[b,j]-x[c,j]
            if study=='counter':
                specs={}
                for prefix,u,v in [('moment','reset','counter'),('counter','counter','keep')]:
                    f=pair('faulty_'+u,'faulty_'+v)
                    c=pair('clean_'+u,'clean_'+v)
                    specs.update({prefix+'_faulty':f,prefix+'_clean':c,prefix+'_interaction':f-c})
            else:
                f=pair('faulty_reset','faulty_keep')
                specs={'faulty_reset_minus_faulty_keep':f,'reset_effect_interaction':f-pair('clean_reset','clean_keep'),
                       'clean_reset_minus_faulty_reset':pair('clean_reset','faulty_reset'),
                       'faulty_reset_minus_rewind_reset':pair('faulty_reset','rewind_reset')}
        assert int(row['bootstrap_resamples'])==BOOT
        yield name+' '+row.get('summary',''),int(row['bootstrap_seed']),specs[name],[float(row[k]) for k in ('difference_pp','bootstrap_95_low_pp','bootstrap_95_high_pp')]

def bootstrap(matrix,seed,multinomial):
    n,m=matrix.shape
    rng=np.random.Generator(np.random.PCG64(seed))
    dist=np.empty((BOOT,m))
    for j in range(0,BOOT,128):
        size=min(128,BOOT-j)
        if multinomial:
            weight=rng.multinomial(n,np.full(n,1/n),size=size)
        else:
            ix=rng.integers(0,n,size=(size,n))
            weight=np.bincount((np.arange(size)[:,None]*n+ix).ravel(),minlength=size*n).reshape(size,n)
        dist[j:j+size]=(weight@matrix)/n
    return np.column_stack([matrix.mean(0),np.quantile(dist,[0.025,0.975],axis=0,method='linear').T])*100

def check_paired_flags(study,groups):
    if study not in ('counter','reset_05B','reset_15B'):return
    counter=study=='counter'
    name='figures_initial_state/inputs/paired_correct.csv' if counter else 'original_source_disagreement/paired_correct.csv'
    count=0
    for x in rows(name):
        if not counter and x.pop('scale')!=('0.5B' if study=='reset_05B' else '1.5B'):continue
        seed=int(x.pop('seed'))
        q=x.pop('question_id' if counter else 'question')
        for k,v in x.items():
            b,r=k.rsplit('_',1)
            assert groups[ADD,seed,b,int(r)][q]==int(v)
            count+=1
    assert count==(36864 if counter else 24576)

def check_clock():
    steps={(r['history'],r['source']):r for r in rows('tables/counter/source_step_counts.csv')}
    first=list(rows('clock_check/first_step.csv'))
    assert len(steps)==len(first)==6
    for row in first:
        ref=steps[row['seed'],row['source']]
        assert row['inherited_step']==ref['retained_steps'] and int(ref['counter_reset_steps'])==0
        assert int(ref['optimizer_state_entries'])==112
        assert row['initialization_sha256']==ref['initialization_record_sha256']
        assert int(row['identical_sampled_responses_per_arm'])==64*int(row['first_update_round'])
    assert sum(int(r['identical_sampled_responses_per_arm']) for r in first)==576

def main():
    check_clock()
    count=raw=0
    for study in STUDIES:
        groups,operands=records(study)
        raw+=sum(map(len,groups.values()))
        if study=='reset_05B':small=operands
        if study=='reset_15B':
            assert small==operands
            cached=groups
        if study=='counter':
            assert small==operands and not set(groups)&set(cached)
            groups.update(cached)
        check_paired_flags(study,groups)
        for task in (ADD,SUB):
            names,seeds,values,truth=zip(*columns(study,task,arrays(study,groups,task)))
            assert len(set(seeds))==1
            est=bootstrap(np.stack(values,axis=1),seeds[0],study=='late')
            np.testing.assert_allclose(est,truth,rtol=0,atol=1e-10,err_msg=study+' '+task)
            count+=len(names)
            print(f'{study:<11} {task:20} {len(names):2} effects and paired intervals matched',flush=True)
    assert (raw,count)==(319488,100),(raw,count)
    print(f'Checked {raw:,} distinct evaluation records and {count} point estimates with paired intervals.')
if __name__=='__main__':main()
