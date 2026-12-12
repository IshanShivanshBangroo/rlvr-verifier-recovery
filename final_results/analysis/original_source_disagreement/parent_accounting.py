"""Reproduce the source-disagreement breakdown for full reset versus retain."""
import argparse, csv, hashlib, json, re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

OUT = Path(__file__).resolve().parent
SEEDS = {'0.5B': (1173,1271,1379), '1.5B': (21173,21271,21379)}
SOURCES = ('faulty','clean')
TIMES = (0,10,20,30)
ARMS = ('keep','reset')
GROUPS = ('WC','CW','WW','CC')
COLS = [f'{s}_{a}_{t}' for s in SOURCES for a in ARMS for t in TIMES]

def require(ok, context):
    if not ok: raise ValueError(context)

def save(name, data):
    with (OUT/name).open('w', newline='') as f:
        w = csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
        w.writeheader()
        w.writerows(data)

def load(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def raw(roots):
    """Check and compact the two original exports. No optimizer weights needed."""
    hashes, questions, initial, refs, scores = {}, {}, {}, [], defaultdict(dict)
    def path(f):
        p = root/f
        hashes[scale+'/'+f] = sha(p)
        return p
    for scale,root in zip(SEEDS,roots):
        for hist in SEEDS[scale]:
            for s in SOURCES:
                k, r = [json.loads(path(f'seed_{hist}/{s}_{a}/initialization.json').read_text()) for a in ARMS]
                for a,d in zip(ARMS,(k,r)):
                    require((d['seed'],d['branch'],d['optimizer_policy'],d['optimizer'])==(hist,s+'_'+a,a,a),'Arm')
                    require(d['source']==('never_fixed' if s=='faulty' else 'clean')+'/final.pt','Source')
                    require((d['source_round'],d['source_data_cursor'],d['future_data_cursor'])==(65,520,0),'Cursor')
                require(all(k[j]==r[j] for j in ('sha256','trainable_parameters_sha256','path','source_optimizer_step','scheduler_policy')),'Different source')
                require(k['initial_optimizer_step']==k['source_optimizer_step']>0 and k['optimizer_state_entries']>0,'Keep')
                require(r['initial_optimizer_step']==r['optimizer_state_entries']==0,'Reset')
            with path(f'seed_{hist}/evaluation.jsonl').open() as f:
                for ln in f:
                    v = json.loads(ln)
                    if v['task']!='decimal_addition' or v['branch']=='rewind_reset': continue
                    src, arm = v.pop('branch').split('_')
                    q,t = v['task_id'],v['followup_round']
                    key = scale,hist,q
                    field = f'{src}_{arm}_{t}'
                    require(v['seed']==hist and field in COLS and field not in scores[key],'Unexpected record')
                    ident = [v[j] for j in ('input_ids','operands_cents','prompt','gold','id')]
                    require(questions.setdefault(q,ident)==ident,'Question identity')
                    if t==0: require(initial.setdefault((key,src),v)==v,'Different round-zero decodes')
                    match = re.fullmatch(r'#### ([0-9]+[.][0-9]+)', v['text'])
                    require(match and v['format_ok'] and v['finish_reason']=='eos' and not v['truncated'],'Format')
                    gold = Decimal(sum(v['operands_cents']))/100
                    require(gold==Decimal(v['gold']) and (Decimal(match[1])==gold) is v['strict_correct'],'Score')
                    scores[key][field] = int(v['strict_correct'])
        for a in load(path('analysis/accuracy.csv')):
            if a['task']!='decimal_addition' or a['branch']=='rewind_reset': continue
            col = a['branch']+'_'+a['followup_round']
            require(sum(scores[scale,int(a['seed']),q][col] for q in questions)==int(a['correct']),'Accuracy')
        for name in ('contrasts','per_history_contrasts'):
            for a in load(path('analysis/'+name+'.csv')):
                if a['task']!='decimal_addition' or a['contrast'] not in ('faulty_reset_minus_faulty_keep','reset_effect_interaction'): continue
                refs.append(dict(scale=scale,seed=a.get('seed','pooled'),contrast=a['contrast'],summary=a['summary'],pp=a['difference_pp']))
    require((len(questions),len(scores),len(initial),len(refs))==(512,3072,6144,48),'Coverage')
    save('paired_correct.csv',[dict(scale=m,seed=h,question=q,**{c:v[c] for c in COLS}) for (m,h,q),v in sorted(scores.items())])
    save('archive_totals.csv',refs)
    audit = dict(raw_sha256=hashes,common_questions=len(questions),identical_starting_decode_pairs=len(initial),
                 checked_initialization_pairs=12,decimal_scores_rechecked=len(scores)*len(COLS),
                 compact_sha256={p:sha(OUT/p) for p in ['paired_correct.csv','archive_totals.csv']})
    (OUT/'source_checks.json').write_text(json.dumps(audit,indent=2)+'\n')

def summarize():
    for p,h in json.loads((OUT/'source_checks.json').read_text())['compact_sha256'].items():
        require(sha(OUT/p)==h,'Changed input '+p)
    rows = load(OUT/'paired_correct.csv')
    questions = {r['question'] for r in rows}
    require(len(questions)==512 and len(rows)==3072,'Question count')
    for r in rows:
        for col in COLS:
            require(r[col] in ('0','1'),'Binary score')
            r[col] = int(r[col])
        require(all(r[s+'_keep_0']==r[s+'_reset_0'] for s in SOURCES),'Start differs')
        r['cell'] = ''.join('WC'[r[s+'_keep_0']] for s in SOURCES)
    out, summary = [], {}
    for m,seeds in SEEDS.items():
        for h in list(map(str,seeds))+['pooled']:
            base = [r for r in rows if r['scale']==m and (h=='pooled' or r['seed']==h)]
            n = len(base)
            require(n==(1536 if h=='pooled' else 512) and {r['question'] for r in base}==questions,'Coverage')
            for g in (*GROUPS,'all'):
                subset = [r for r in base if g=='all' or g==r['cell']]
                rec = dict(scale=m,seed=h,group=g,pairs=len(subset),unique_questions=len({r['question'] for r in subset}),denominator=n)
                for t in TIMES:
                    for s in SOURCES:
                        diff = [r[f'{s}_reset_{t}']-r[f'{s}_keep_{t}'] for r in subset]
                        rec[f'{s}_gain_{t}'],rec[f'{s}_loss_{t}'],rec[f'{s}_net_{t}'] = diff.count(1),diff.count(-1),sum(diff)
                    rec[f'interaction_net_{t}'] = rec[f'faulty_net_{t}']-rec[f'clean_net_{t}']
                for s in (*SOURCES,'interaction'):
                    num = sum(w*rec[f'{s}_net_{t}'] for t,w in zip(TIMES,(1,2,2,1)))
                    rec[s+'_weighted_numerator'] = num
                    rec[s+'_window_pp'] = 100*num/(6*n)
                    rec[s+'_endpoint_pp'] = 100*rec[s+'_net_30']/n
                out.append(rec)
                summary[m,h,g] = rec
            for k in rec:
                if k in ('scale','seed','group','unique_questions','denominator'):continue
                require(abs(sum(summary[m,h,g][k] for g in GROUPS)-rec[k])<1e-12,'Subgroup sum '+k)
    refs = load(OUT/'archive_totals.csv')
    require(len(refs)==48,'Audit rows')
    for r in refs:
        d = summary[r['scale'],r['seed'],'all']
        s = 'faulty' if r['contrast'].startswith('faulty') else 'interaction'
        measure = {'endpoint':'endpoint_pp','baseline':'net_0','time_averaged_accuracy':'window_pp'}[r['summary']]
        require(abs(d[s+'_'+measure]-float(r['pp']))<1e-12,'Archive reconciliation')
    save('parent_decomposition.csv',out)
    print('Checked all 48 archived estimates. Pooled net counts, window contributions and endpoint discordances')
    for r in out:
        if r['seed']=='pooled':
            print(r['scale'],r['group'],r['pairs'],*[r['faulty_net_'+str(t)] for t in TIMES],r['faulty_gain_30'],r['faulty_loss_30'],
                  *[round(r[s+'_window_pp'],4) for s in (*SOURCES,'interaction')])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw',type=Path,nargs=2,metavar=('PARENT_05','PARENT_15'))
    opt=ap.parse_args()
    if opt.raw: raw(opt.raw)
    summarize()
