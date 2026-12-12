"""Descriptive decomposition of an audited contrast, using existing decodes only."""
from pathlib import Path
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
import argparse
import csv
import hashlib
import json
import re
import math

BASE = Path(__file__).resolve().parent
INPUTS = BASE / 'inputs'
SEEDS = (21173, 21271, 21379)
SOURCES = ('faulty', 'clean')
ARMS = ('keep', 'counter', 'reset')
TIMES = (0, 10, 20, 30)
NUM = (1, 2, 2, 1)
CELLS = ('WC', 'CW', 'WW', 'CC')
LABELS = dict(W='Wrong', C='Correct')
N = 512
N_ALL = N * len(SEEDS)
COLS = [(s, a, t) for s in SOURCES for a in ARMS for t in TIMES]
RAW_HASHES = [
    '98c99cef16616323b45f61299bf63786b3ca2fd9af84fb1af68446c5b79cb0ef',
    '824aa069fa20a2e3e3ec4b262c9af8e4c77a122b26935e0d849ed0ccc5d4141e',
    '6b89d815682dce5115e8d52800ed7f45ae8f78a0def12a43b89e517a15d0f273',
    '7c08fd98c80a51f251684e846a6aa108b7ec0c4a954eacd0aed476fc7aa1d7cf',
    '2ae0320455b3a980e8da2867afe0d167a5d7d75b443266142e7e07d06dbfe5ed',
    'c0fe9ea8c0aff517bedbe1610605762f11c3b533d6e528b0cf4fac136e66d6f6'
]
HASHES = {
    'AUDIT_COMPLETE.json':'5a80eeffc31504d18bc44ced64ebba029f291bef8dcf8531b79b6b0f6d9aa54b',
    'accuracy.csv':'8bdaab5e10e6a912b327b63db09bfd4b0e5e2cdf4f699ef48ba74c3a8ebf647c',
    'contrasts.csv':'998dfaa95f98b12935649e1400e4a5f18b36e8be825543b723880e75a8ebc78b',
    'per_history_contrasts.csv':'23a3141974921cc8d9776c6da5f086222b22e11893b657199b19db91eadd10df',
}
COMPACT_HASH = 'e073ba05255bec764e99133325589e35235c02640665f2dbcc54911f5e985a71'

def check(ok, why):
    if not ok:
        raise ValueError(why)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def close(a, b, why):
    check(math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-12),f'{why}, {a} vs {b}')

def write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def read(name):
    with (INPUTS/name).open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))

def field(s,a,t):
    return f'{s}_{a}_{t}'

def extract(raw_root):
    """Verify that each seed-question-source has one common round-0 decode."""
    paths = [raw_root/k/f'seed_{s}'/'evaluation.jsonl' for k in ('counter','parent') for s in SEEDS]
    rows = defaultdict(dict)
    sources = {}
    identity = {}
    for p, expected in zip(paths, RAW_HASHES):
        check(digest(p)==expected,'Raw hash mismatch '+str(p))
        with p.open() as f:
            for line in f:
                r = json.loads(line)
                if r['task']!='decimal_addition' or r['branch']=='rewind_reset':
                    continue
                src, arm = r.pop('branch').split('_')
                t = r['followup_round']
                seed,q = r['seed'],r['task_id']
                check(p.parent.name==f'seed_{seed}' and (src,arm,t) in COLS,'Unexpected source')
                key = (seed,q)
                slot = field(src,arm,t)
                check(slot not in rows[key],'Duplicate record')
                ident = {k:r[k] for k in ('id','operands_cents','prompt','input_ids','gold','split','task_id')}
                check(identity.setdefault(q,ident)==ident,'Question changed under reused ID')
                # Every retained answer has this simple format. Verify numerical equality in cents.
                check(r['finish_reason']=='eos' and r['format_ok'] and not r['truncated'],'Unexpected format')
                match = re.fullmatch(r'#### ([0-9]+[.][0-9]+)',r['text'])
                check(match is not None, 'Unexpected answer text')
                gold = Decimal(sum(r['operands_cents'])) / 100
                check(gold == Decimal(r['gold']), 'Gold mismatch')
                correct = Decimal(match.group(1)) == gold
                check(correct is r['strict_correct'], 'Strict rescore mismatch')
                if t == 0:
                    # After dropping branch, compare every field, including generated tokens.
                    check(sources.setdefault((seed,q,src),r)==r,'Unequal baseline decodes')
                rows[key][slot] = int(correct)
    check(len(identity)==N and len(sources)==2*N_ALL,'Incomplete raw coverage')
    records = []
    for (seed,q), values in sorted(rows.items()):
        records.append({'seed':seed, 'question_id':q, **{field(*k):values[field(*k)] for k in COLS}})
    write(INPUTS/'paired_correct.csv',records)

def load():
    if COMPACT_HASH:
        check(digest(INPUTS/'paired_correct.csv')==COMPACT_HASH,'Compact data changed')
    rows = {}
    for row in read('paired_correct.csv'):
        key = int(row['seed']),row['question_id']
        check(key not in rows,'Duplicate history-question pair')
        v = {k:int(row[field(*k)]) for k in COLS}
        check(set(v.values()) <= {0,1}, 'Nonbinary correctness')
        for s in SOURCES:
            check(len({v[s,a,0] for a in ARMS})==1,'Baseline mismatch')
        rows[key] = v
    qids = {q for seed,q in rows}
    check(len(qids)==N and set(rows)=={(s,q) for s in SEEDS for q in qids},'Unpaired questions')
    # Reconcile all 72 accuracy cells including retention, although retention is not in the target contrast.
    table = {(int(r['seed']),*r['branch'].split('_'),int(r['followup_round'])):r
             for r in read('accuracy.csv') if r['task']=='decimal_addition'}
    check(len(table)==72,'Unexpected accuracy table')
    for seed in SEEDS:
        for k in COLS:
            ref = table[seed,*k]
            correct = sum(rows[seed,q][k] for q in qids)
            check(correct==int(ref['correct']) and int(ref['questions'])==N,'Raw accuracy mismatch')
            close(correct*100/N,ref['strict_accuracy_pct'],'Raw accuracy percent')
    return rows

def group(v):
    return ''.join('C' if v[s,'keep',0] else 'W' for s in SOURCES)

def summarize(rows):
    windows, rounds = [], []
    for hist in (*SEEDS,'pooled'):
        eligible = {k:v for k,v in rows.items() if hist=='pooled' or k[0]==hist}
        D = len(eligible)
        for cell in (*CELLS, 'all'):
            bucket = {k:v for k,v in eligible.items() if cell=='all' or group(v)==cell}
            base = dict(history=hist,cell=cell,
                        faulty_at_start=LABELS[cell[0]] if cell!='all' else 'All',
                        clean_at_start=LABELS[cell[1]] if cell!='all' else 'All',
                        pairs=len(bucket),unique_questions=len({k[1] for k in bucket}),denominator_pairs=D)
            win = {**base,'weighted_denominator':sum(NUM)*D,'pooled_weighted_denominator':sum(NUM)*N_ALL}
            subgroup = []
            for t,w in zip(TIMES,NUM):
                rr = {**base,'round':t,'weight_numerator':w,'weight_denominator':sum(NUM)}
                for s in SOURCES:
                    outcomes = [(v[s,'reset',t],v[s,'counter',t]) for v in bucket.values()]
                    gains = outcomes.count((1,0))
                    losses = outcomes.count((0,1))
                    rr[s+'_both_right'] = outcomes.count((1,1))
                    rr[s+'_both_wrong'] = outcomes.count((0,0))
                    rr[s+'_gains'] = gains
                    rr[s+'_losses'] = losses
                    rr[s+'_net'] = gains-losses
                    check(sum(rr[s+'_'+k] for k in ('both_right','both_wrong','gains','losses'))==len(bucket),'Counts')
                rr['interaction_net'] = rr['faulty_net']-rr['clean_net']
                for name in (*SOURCES,'interaction'):
                    net = rr[name+'_net']
                    win[f'{name}_net_{t}'] = net
                    rr[name+'_round_contribution_pp'] = net*100/D
                    rr[name+'_window_contribution_pp'] = w*net*100/(sum(NUM)*D)
                    rr[name+'_pooled_window_contribution_pp'] = w*net*100/(sum(NUM)*N_ALL)
                subgroup.append(rr)
                rounds.append(rr)
            for s in (*SOURCES,'interaction'):
                num = sum(w*r[s+'_net'] for w,r in zip(NUM,subgroup))
                win[s+'_weighted_numerator'] = num
                win[s+'_contribution_pp'] = float(Fraction(num*100,sum(NUM)*D))
                win[s+'_pooled_contribution_pp'] = float(Fraction(num*100,sum(NUM)*N_ALL))
                if s!='interaction':
                    for k in ('gains','losses'):
                        x = sum(w*r[s+'_'+k] for w,r in zip(NUM,subgroup))
                        win[s+'_'+k+'_weighted_numerator'] = x
                        win[s+'_'+k+'_pp'] = x*100/(sum(NUM)*D)
            windows.append(win)
    return windows,rounds

def reconcile(windows,rounds,audit):
    W = {(r['history'],r['cell']):r for r in windows}
    R = {(r['history'],r['cell'],r['round']):r for r in rounds}
    tables = {(int(r['seed']) if 'seed' in r else 'pooled',r['contrast'],r['summary']):r
        for file in ('per_history_contrasts.csv','contrasts.csv') for r in read(file)
        if r['task']=='decimal_addition' and r['contrast'].startswith('moment_')}
    check(len(tables)==36,'Target audit count')
    for hist in (*SEEDS,'pooled'):
        tot = W[hist,'all']
        check(sum(W[hist,k]['pairs'] for k in CELLS)==tot['denominator_pairs'],'Partition failed')
        for s in (*SOURCES,'interaction'):
            for t in TIMES:
                for stat in ('net',) if s=='interaction' else ('gains','losses','net','both_right','both_wrong'):
                    key = f'{s}_{stat}'
                    check(sum(R[hist,k,t][key] for k in CELLS)==R[hist,'all',t][key],'Round partition')
            close(sum(W[hist,k][s+'_contribution_pp'] for k in CELLS),tot[s+'_contribution_pp'],'Window partition')
            for summary,val in [('baseline',0),('endpoint',tot[s+'_net_30']*100/tot['denominator_pairs']),
                                ('time_averaged_accuracy',tot[s+'_contribution_pp'])]:
                ref = tables[hist,'moment_'+s,summary]
                close(val,ref['difference_pp'],'Contrast against audit table')
                if hist=='pooled':
                    target = next(r for r in audit['contrasts'] if r['task']=='decimal_addition' and
                                  r['contrast']=='moment_'+s and r['summary']==summary)
                    close(val,target['difference_pp'],'Audit receipt')
    for cell in (*CELLS,'all'):
        for s in (*SOURCES,'interaction'):
            close(sum(W[seed,cell][s+'_pooled_contribution_pp'] for seed in SEEDS),
                  W['pooled',cell][s+'_contribution_pp'],'Pooled partition')
            for t in TIMES:
                check(sum(R[seed,cell,t][s+'_net'] for seed in SEEDS)==R['pooled',cell,t][s+'_net'],'Pool count')
    return [W['pooled',c] for c in (*CELLS,'all')]

if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw-root',type=Path)
    args = ap.parse_args()
    for name,h in HASHES.items():
        check(digest(INPUTS/name)==h,'Audit input changed '+name)
    aud = json.loads((INPUTS/'AUDIT_COMPLETE.json').read_text())
    check(aud['error_count']==0 and aud['status']=='passed_independent_counter_text_rescore_and_bootstrap_recomputation','Audit receipt')
    if args.raw_root:
        extract(args.raw_root)
    windows,rounds = summarize(load())
    pooled = reconcile(windows,rounds,aud)
    write(BASE/'window_decomposition.csv',windows)
    write(BASE/'round_counts.csv',rounds)
    keep = ['cell','pairs','unique_questions']+[s+'_net_'+str(t) for s in SOURCES for t in TIMES[1:]]+[s+'_contribution_pp' for s in (*SOURCES,'interaction')]
    write(BASE/'pooled_summary.csv',[{k:r[k] for k in keep} for r in pooled])
    receipt = {'method':'Descriptive accounting with fixed observed histories and matched question IDs',
               'source_sha256':{**HASHES,'paired_correct.csv':digest(INPUTS/'paired_correct.csv')},
               'checked_accuracy_cells':72,'checked_window_baseline_endpoint_totals':36,
               'history_question_pairs':N_ALL,'unique_questions':N,'histories':SEEDS,
               'weights_sixths':NUM,'weighted_denominator':N_ALL*sum(NUM),'inferential_tests':0,
               'raw_review':bool(args.raw_root)}
    if args.raw_root:
        receipt.update(raw_sha256_counter_then_parent_in_seed_order=RAW_HASHES,verified_decimal_text_scores=36864,
                       identical_round_zero_triplets=2*N_ALL,round_zero_records=6*N_ALL)
    receipt['outputs_sha256'] = {p.name:digest(p) for p in sorted(BASE.glob('*.csv'))}
    (BASE/('raw_validation.json' if args.raw_root else 'validation.json')).write_text(json.dumps(receipt,indent=2)+'\n')
    print((BASE/'pooled_summary.csv').read_text())
