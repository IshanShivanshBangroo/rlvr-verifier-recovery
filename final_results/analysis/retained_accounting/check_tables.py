"""Reproduce the retained comparison summaries from the two compact CSV extracts."""
import csv, math
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
histories=['1173','1271','1379']
def data(name):
    with (root/(name+'.csv')).open(newline='', encoding='utf-8') as f:return list(csv.DictReader(f))
def compare(a,b):
    if not math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=0):raise ValueError((a,b))
def check_training():
    rows=data('round_times')
    compare(len(rows),540)
    for r in rows:
        compare(int(r['variable_groups'])>0, r['updated'])
        compare(int(r['variable_groups_exact'])>0,r['exact_eligible'])
    for v in data('costs'):
        s=v['stage']
        stages=['rollback35','extension'] if s=='rollback95' else [s]
        rr=[r for r in rows if r['stage'] in stages and v['history'] in ['all',r['history']]]
        compare(len(rr),v['batches']);compare(64*len(rr),v['samples'])
        for out,src in [('updates','updated'),('tokens','tokens'),('variable_groups','variable_groups'),('exact_eligible_batches','exact_eligible'),('generation_seconds','generation_seconds'),('update_seconds','update_seconds')]:
            compare(math.fsum(float(r[src]) for r in rr),v[out])
        compare(len(rr)-int(v['updates']),v['zero_update_batches'])
        if v['final_optimizer_step']:compare(rr[-1]['optimizer_step_after'],v['final_optimizer_step'])
        gu=float(v['generation_seconds'])+float(v['update_seconds'])
        compare(gu,v['generation_plus_update_seconds'])
        if v['round_elapsed_seconds']:
            full=math.fsum(float(r['round_elapsed_seconds']) for r in rr)
            compare(full,v['round_elapsed_seconds'])
            compare(full-gu,v['extra_round_overhead_seconds'])
def check_panel(panel,seed):
    Q=[r for r in data('question_vectors') if r['panel']==panel]
    compare(len(Q),2048);compare(len({r['question_id'] for r in Q}),2048)
    def stats(arm):
        return np.array([[int(r[f'{arm}_{h}']) for r in Q] for h in histories],dtype=np.int16)
    def select(matrix,h):
        return matrix if h=='all' else matrix[histories.index(h)]
    for v in data('answer_counts'):
        if v['panel']!=panel:continue
        x=select(stats(v['arm']),v['history'])
        compare(x.sum(),v['strict_correct']);compare(x.size,v['answers'])
        compare(x.mean()*100,v['strict_percent'])
    for v in data('paired_counts'):
        if v['panel']!=panel:continue
        a,b=[select(stats(arm),v['history']) for arm in v['contrast'].split('_minus_')]
        compare((a*b).sum(),v['both_correct']);compare(((1-a)*(1-b)).sum(),v['both_wrong'])
        compare((a>b).sum(),v['only_left']);compare((a<b).sum(),v['only_right'])
        compare((a-b).sum(),v['net_left_minus_right']);compare((a-b).mean()*100,v['difference_pp'])
    C=[r for r in data('contrasts') if r['panel']==panel]
    D=[]
    for r in C:
        a,b=[stats(arm) for arm in r['contrast'].split('_minus_')]
        d=(a-b).sum(axis=0)
        compare(d.sum(),r['net_predictions']);compare(d.mean()*100/3,r['difference_pp'])
        compare((d>0).sum(),r['questions_left_ahead']);compare((d<0).sum(),r['questions_right_ahead'])
        compare((d==0).sum(),r['questions_tied'])
        D.append(d)
    V=np.stack(D);rng=np.random.Generator(np.random.PCG64(seed))
    sums=[]
    for n in range(0,19999,128):
        ix=rng.integers(0,len(Q),size=(min(128,19999-n),len(Q)))
        sums.append(V[:,ix].sum(axis=2))
    bounds=np.quantile(np.concatenate(sums,axis=1),[.025,.975],axis=1,method='linear')*100/(3*len(Q))
    for i,r in enumerate(C):
        compare(bounds[0,i],r['bootstrap_lower_pp']);compare(bounds[1,i],r['bootstrap_upper_pp'])
        radius=100*math.sqrt(2*math.log(40)/len(Q));avg=float(r['difference_pp'])
        compare(avg-radius,r['hoeffding_lower_pp']);compare(avg+radius,r['hoeffding_upper_pp'])
        print(panel,r['contrast'],f'{avg:+.4f} pp [{bounds[0,i]:+.4f}, {bounds[1,i]:+.4f}]')
if __name__=='__main__':
    check_training()
    check_panel('saved',2026120209);check_panel('matched',2026120212)
    print('Verified training totals, strict-accuracy counts, prediction and question disagreements, and seven paired intervals.')
