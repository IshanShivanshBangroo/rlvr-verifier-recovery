"""Descriptive sensitivity using saved 1.5B records only. Python 3, standard library."""
import csv, hashlib, io, json, re, sys, zipfile
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

here = Path(__file__).resolve().parent
H = (21173, 21271, 21379)
T = (0, 10, 20, 30)
scores = {}
if len(sys.argv)==1:
    src = here.parent / 'figures_initial_state' / 'inputs' / 'paired_correct.csv'
    assert hashlib.sha256(src.read_bytes()).hexdigest() == 'e073ba05255bec764e99133325589e35235c02640665f2dbcc54911f5e985a71'
    Q = {}
    with src.open() as f:
        for r in csv.DictReader(f):
            h, q = int(r['seed']), r['question_id']
            assert h in H
            Q[q] = None
            for branch in ('faulty_reset','faulty_counter','clean_reset','clean_counter'):
                for t in T:
                    key = h,q,t,branch
                    assert key not in scores and r[f'{branch}_{t}'] in ('0','1')
                    scores[key] = int(r[f'{branch}_{t}'])
    assert len(Q)==512 and len(scores)==24576
    check = {('moment_'+k,metric):100*count/den for k,v in
             zip(('faulty','clean','interaction'), ((122,16),(-6,0),(128,16)))
             for metric,count,den in [('baseline',0,1536),('time_averaged_accuracy',v[0],9216),('endpoint',v[1],1536)]}
else:
    raw = Path(sys.argv[1]).read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if 'records/completed_counter_records.zip' in z.namelist():
            raw = z.read('records/completed_counter_records.zip')
    assert hashlib.sha256(raw).hexdigest() == '6a4c7da248365d9c78ce59f57dfa3fb4b88a587ea19b49b855a2f6b281c99ab5'
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        holdout = json.loads(z.read('counter/holdout.json'))['addition']
        assert holdout == json.loads(z.read('parent/holdout.json'))['addition']
        Q = {q['id']: q for q in holdout}
        assert len(Q) == len(holdout) == 512
        for h in H:
            for directory, intervention in [('parent','reset'), ('counter','counter')]:
                with z.open(f'{directory}/seed_{h}/evaluation.jsonl') as f:
                    for r in map(json.loads, f):
                        if r['task'] != 'decimal_addition' or r['branch'] not in ('faulty_'+intervention, 'clean_'+intervention):
                            continue
                        q, t = r['id'], r['followup_round']
                        key = h, q, t, r['branch']
                        assert r['seed'] == h and t in T and key not in scores
                        assert all(r[k] == val for k,val in Q[q].items())
                        gold = sum(r['operands_cents'])
                        assert Decimal(r['gold'])*100 == gold
                        # Every included output used this format, so no fallback parser is needed.
                        match = re.fullmatch(r'#### (\d+(?:\.\d+)?)', r['text'])
                        assert match and not r['truncated'], r['text']
                        right = Decimal(match.group(1))*100 == gold
                        assert right == r['strict_correct']
                        scores[key] = int(right)
        assert len(scores) == len(H)*len(T)*len(Q)*4
        check = {(r['contrast'], r['summary']): float(r['difference_pp']) for r in
                 csv.DictReader(io.StringIO(z.read('counter/analysis/contrasts.csv').decode()))
                 if r['task'] == 'decimal_addition'}

def delta(h,q,t,which):
    def change(s):
        return scores[h,q,t,s+'_reset'] - scores[h,q,t,s+'_counter']
    a, b = change('faulty'), change('clean')
    if t == 0:
        assert a == b == 0
    return {'faulty': a, 'clean': b, 'interaction': a-b}[which]

def pp(n,d):
    return f'{100*n/d:.9f}'

with (here/'summary.csv').open('w',newline='') as f, (here/'drop_question.csv').open('w',newline='') as g:
    sf, sg = csv.writer(f), csv.writer(g)
    sf.writerow(['contrast','subset','weighted_net','denominator','estimate_pp','questions_positive','questions_zero','questions_negative'])
    sg.writerow(['contrast','omitted_id','omitted_net','remaining_net','remaining_denominator','estimate_pp_exact','estimate_pp'])
    for which in ('faulty','clean','interaction'):
        for subset, hs, weights in [
            ('window', H, (1,2,2,1)), ('equal_post',H,(0,1,1,1)),
            *[(f'round_{t}',H,tuple(int(s==t) for s in T)) for t in T],
            *[(f'omit_{i}',[h for h in H if h!=i],(1,2,2,1)) for i in H],
            *[(f'only_{i}',[i],(1,2,2,1)) for i in H]]:
            val = {q:sum(w*delta(h,q,t,which) for h in hs for w,t in zip(weights,T)) for q in Q}
            n = sum(val.values())
            divisor = len(hs)*sum(weights)
            d = divisor*len(Q)
            sf.writerow([which,subset,n,d,pp(n,d),sum(v>0 for v in val.values()),sum(v==0 for v in val.values()),sum(v<0 for v in val.values())])
            for name, metric in [('window','time_averaged_accuracy'),('round_0','baseline'),('round_30','endpoint')]:
                if subset == name:
                    assert abs(100*n/d - check['moment_'+which,metric]) < 1e-10
            if subset == 'window':
                for q,v in val.items():
                    sg.writerow([which,q,v,n-v,d-divisor,str(Fraction(100*(n-v),d-divisor)),pp(n-v,d-divisor)])
                print(which, 'single-question deletion range (pp)',pp(n-max(val.values()),d-divisor),pp(n-min(val.values()),d-divisor))
