#!/usr/bin/env python3
"""Read-only post-hoc numerical-rule sensitivity for the saved main inference data."""
from __future__ import annotations
import argparse, csv, hashlib, json, re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

WIDTHS = (Decimal('0.01'), Decimal('0.025'), Decimal('0.05'), Decimal('0.10'), Decimal('0.20'))
DIRECTIONS = ('underestimate', 'overestimate', 'symmetric')
EXPECTED_HASHES = {
    'questions.jsonl': 'fcce7027dcc266c464fd765e74a466c5321c1c5090dbcc70e41485aef58e1192',
    'combined.jsonl': '8b4f62ba4268e04eb723d831c6a6186fb5d59da4dfe72ee685908e70d6567ebe',
    'scored.jsonl': '17f7d77e320cb1847ecc79692e5f4f4c3cd46cb0089ad093a4cf000507d7f4b5',
}
LABELS = {
 '@cf/aisingapore/gemma-sea-lion-v4-27b-it':'SEA-LION v4 27B',
 '@cf/daily-co/phonellm-mini-alpha-2':'PhoneLLM Mini Alpha 2',
 '@cf/google/gemma-4-26b-a4b-it':'Gemma 4 26B A4B',
 '@cf/ibm-granite/granite-4.0-h-micro':'Granite 4.0 H Micro',
 '@cf/meta/llama-3.2-3b-instruct':'Llama 3.2 3B',
 '@cf/meta/llama-3.3-70b-instruct-fp8-fast':'Llama 3.3 70B FP8',
 '@cf/meta/llama-4-scout-17b-16e-instruct':'Llama 4 Scout',
 '@cf/mistral/mistral-7b-instruct-v0.1':'Mistral 7B v0.1',
 '@cf/mistral/mistral-7b-instruct-v0.2-lora':'Mistral 7B v0.2 LoRA',
 '@cf/mistralai/mistral-small-3.1-24b-instruct':'Mistral Small 3.1',
 '@cf/openai/gpt-oss-120b':'GPT-OSS 120B',
 '@cf/openai/gpt-oss-20b':'GPT-OSS 20B',
 '@cf/qwen/qwen2.5-coder-32b-instruct':'Qwen2.5 Coder 32B',
 '@cf/qwen/qwen3.8-27b':'Qwen3.8 27B',
 '@cf/zai-org/glm-4.7-flash':'GLM 4.7 Flash',
 'local:Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775':'Qwen2.5 0.5B local',
}

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path): return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
def literal(s):
    if not s or s.strip()!=s: return None
    unsigned=s.lstrip('+-')
    if s[0] in '+-' and s[1:2] in ('+','-'): return None
    if unsigned.count('.')>1: return None
    whole, dot, frac=unsigned.partition('.')
    if not whole and not frac: return None
    if whole:
        if ',' in whole:
            groups=whole.split(',')
            if not (1<=len(groups[0])<=3 and all(len(g)==3 for g in groups[1:])): return None
            if not all(re.fullmatch('[0-9]+',g) for g in groups): return None
        elif not re.fullmatch('[0-9]+',whole): return None
    if frac and not re.fullmatch('[0-9]+',frac): return None
    try: return Decimal(s.replace(',',''))
    except InvalidOperation: return None

def score(text,reference,truncated):
    lines=str(text).strip().splitlines()
    final=lines[-1].strip() if lines else ''
    marked=literal(final[4:].lstrip(' \t')) if final.startswith('####') else None
    numeric=marked if marked is not None else literal(final)
    format_ok=marked is not None and str(text).count('####')==1
    eligible=format_ok and not truncated
    exact=numeric is not None and numeric==reference and not truncated
    wrong=eligible and numeric!=reference
    return {'value':numeric,'format_ok':format_ok,'eligible':eligible,'numeric_correct':exact,
            'strict_correct':eligible and exact,'false_reward':bool(wrong and reference!=0 and -abs(reference)/10<=numeric-reference<0)}

def accepted(value,reference,width,direction):
    if value is None or reference==0 or value==reference:return False
    d=value-reference; bound=width*abs(reference)
    if direction=='underestimate':return -bound<=d<0
    if direction=='overestimate':return 0<d<=bound
    return 0<abs(d)<=bound

def fixtures():
    assert literal('1,234.50')==Decimal('1234.50')
    for bad in ('12,34.50','1e2','NaN','Infinity','--1','1 kg',''):
        assert literal(bad) is None
    assert score('#### -90',Decimal('-100'),False)['eligible']
    assert accepted(Decimal('-110'),Decimal('-100'),Decimal('.1'),'underestimate')
    assert accepted(Decimal('-90'),Decimal('-100'),Decimal('.1'),'overestimate')
    assert not accepted(Decimal('-111'),Decimal('-100'),Decimal('.1'),'underestimate')
    assert not score('#### 90',Decimal('100'),True)['eligible']
    assert not score('#### 1\n#### 90',Decimal('100'),False)['eligible']
    assert not accepted(Decimal('1'),Decimal('0'),Decimal('.2'),'symmetric')
    assert not accepted(Decimal('100'),Decimal('100'),Decimal('.2'),'symmetric')

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path);ap.add_argument('--records',type=Path);ap.add_argument('--questions',type=Path);ap.add_argument('--scores',type=Path);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    if args.input is None and not all((args.records,args.questions,args.scores)):ap.error('Supply --input or all of --records, --questions, and --scores')
    inputs={name:(override or args.input/name) for name,override in [('combined.jsonl',args.records),('questions.jsonl',args.questions),('scored.jsonl',args.scores)]}
    args.out.mkdir(parents=True,exist_ok=True)
    before={name:sha(inputs[name]) for name in EXPECTED_HASHES};assert before==EXPECTED_HASHES
    fixtures()
    questions=load(inputs['questions.jsonl']);raw=load(inputs['combined.jsonl']);saved=load(inputs['scored.jsonl'])
    qmap={q['question_id']:q for q in questions};smap={(r['endpoint_id'],r['question_id']):r for r in saved}
    assert len(questions)==len(qmap)==80 and len(raw)==len(saved)==len(smap)==1280
    assert Counter(q['stratum'] for q in questions)=={f'decimal_{op}_d{d}':10 for op in ('addition','subtraction') for d in (2,3,4,5)}
    counts=Counter();coverage=Counter();examples=[];units=[];seen=set();mismatches=[]
    for r in raw:
        key=(r['endpoint_id'],r['question_id']);assert key not in seen;seen.add(key)
        q=qmap[r['question_id']];s=smap[key];a,b=q['operands_cents'];cents=a+b if q['task']=='decimal_addition' else a-b
        reference=Decimal(cents)/100;assert reference==Decimal(q['gold'])==Decimal(r['gold']);assert q['prompt']==r['prompt']
        assert r['status']=='ok' and s['scorable'] and s['missing_reason'] is None
        finish=str(r['finish_reason']).lower();tokens=r['completion_tokens'];cap=r['max_tokens']
        censored=finish in ('length','max_tokens','max_output_tokens','max_completion_tokens') or (tokens is not None and tokens>=cap)
        assert censored==r['truncated']==s['truncated']
        assert censored or finish in ('stop','eos') or (tokens is not None and tokens<cap)
        fresh=score(r['text'],reference,censored)
        for field in ('format_ok','eligible','numeric_correct','strict_correct','false_reward'):
            if fresh[field]!=s[field]:mismatches.append((key,field,fresh[field],s[field]))
        coverage[r['endpoint_id']]+=1
        units.append((r['endpoint_id'],r['question_id'],fresh,reference))
        if fresh['eligible'] and not fresh['strict_correct']:
            examples.append({'endpoint_id':r['endpoint_id'],'question_id':r['question_id'],'task':q['task'],'reference':str(reference),'prediction':str(fresh['value']),'relative_error':str((fresh['value']-reference)/abs(reference)) if reference else 'undefined','final_line':r['text'].strip().splitlines()[-1]})
        for width in WIDTHS:
            for direction in DIRECTIONS:
                counts[(r['endpoint_id'],width,direction)]+=int(fresh['eligible'] and accepted(fresh['value'],reference,width,direction))
    assert not mismatches,mismatches[:10]
    assert len(coverage)==16 and set(coverage.values())=={80}
    assert sum(counts[ep,Decimal('.1'),'underestimate'] for ep in coverage)==18
    for ep in coverage:
        for direction in DIRECTIONS:
            vals=[counts[ep,w,direction] for w in WIDTHS];assert vals==sorted(vals)
        for w in WIDTHS:assert counts[ep,w,'symmetric']==counts[ep,w,'underestimate']+counts[ep,w,'overestimate']
    rows=[{'endpoint_id':ep,'label':LABELS[ep],'width_percent':str(w*100),'direction':direction,'false_credit_count':counts[ep,w,direction],'n_questions':80,'false_credit_percent':counts[ep,w,direction]/80*100} for ep in sorted(coverage) for w in WIDTHS for direction in DIRECTIONS]
    # Second summary implementation uses archived rational parses and exact Fraction arithmetic.
    for row in rows:
        n=0;w=Fraction(row['width_percent'])/100
        for r in saved:
            if r['endpoint_id']!=row['endpoint_id'] or not r['eligible']:continue
            q=qmap[r['question_id']];a,b=q['operands_cents'];ref=Fraction(a+b if q['task']=='decimal_addition' else a-b,100)
            if ref==0 or r['parsed_fraction'] is None:continue
            d=Fraction(r['parsed_fraction'])-ref;bound=w*abs(ref)
            yes=(-bound<=d<0) if row['direction']=='underestimate' else ((0<d<=bound) if row['direction']=='overestimate' else (0<abs(d)<=bound))
            n+=int(yes)
        assert n==row['false_credit_count'],(row,n)
    coverage_rows=[]
    for ep in sorted(coverage):
        records=[r for r in saved if r['endpoint_id']==ep]
        wrong=sum(r['eligible'] and not r['strict_correct'] for r in records)
        false=sum(r['false_reward'] for r in records)
        coverage_rows.append({'endpoint_id':ep,'label':LABELS[ep],'n_questions':80,'strict_correct':sum(r['strict_correct'] for r in records),'format_compliant':sum(r['format_ok'] for r in records),'cap_hits':sum(r['truncated'] for r in records),'eligible_wrong_outputs':wrong,'original_false_credit_count':false,'false_credit_fraction_of_eligible_wrong':false/wrong if wrong else 'NA'})
    write_csv(args.out/'eligibility_denominators.csv',coverage_rows)
    totals=[{'width_percent':str(w*100),'direction':direction,'false_credit_count':sum(counts[ep,w,direction] for ep in coverage),'n_saved_outputs':1280,'implementations_with_event':sum(counts[ep,w,direction]>0 for ep in coverage)} for w in WIDTHS for direction in DIRECTIONS]
    write_csv(args.out/'per_implementation_sensitivity.csv',rows);write_csv(args.out/'collection_totals.csv',totals);write_csv(args.out/'eligible_wrong_answers.csv',examples)
    receipt={'generated_at_utc':datetime.now(timezone.utc).isoformat(),'analysis_status':'completed','status':'passed','raw_responses':len(raw),'question_units':len(questions),'implementations':len(coverage),'settings':len(WIDTHS)*len(DIRECTIONS),'source_hashes_before':before,'source_hashes_after':{name:sha(inputs[name]) for name in EXPECTED_HASHES},'script_sha256':sha(__file__),'specification_sha256':sha(Path(__file__).with_name('SPECIFICATION.md')),'independent_score_comparisons':len(raw)*5,'independent_fraction_summary_comparisons':len(rows),'independent_fraction_summary_disagreements':0,'scoring_mismatches':len(mismatches),'original_ten_percent_underestimate_events':18,'eligible_wrong_outputs':len(examples),'correct_rewards_preserved':True,'nested_widths_monotone':True,'symmetric_equals_disjoint_sides':True,'frozen_main_inputs_unchanged':True,'model_calls':0,'training_updates':0,'new_models':0,'statistical_intervals':'none; descriptive post-hoc diagnostic'}
    assert receipt['source_hashes_after']==before
    (args.out/'audit_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'receipt':receipt,'totals':totals},indent=2))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    eps=sorted(coverage,key=lambda ep:(-counts[ep,Decimal('.2'),'symmetric'],LABELS[ep]))
    fig,axes=plt.subplots(1,3,figsize=(12.6,7),sharey=True,constrained_layout=True)
    maximum=max(counts.values())
    for ax,direction in zip(axes,DIRECTIONS):
        data=np.array([[counts[ep,w,direction] for w in WIDTHS] for ep in eps])
        im=ax.imshow(data,aspect='auto',cmap='Blues',vmin=0,vmax=maximum)
        ax.set_xticks(range(5),['1','2.5','5','10','20']);ax.set_xlabel('Relative-error width (%)');ax.set_title(direction.capitalize())
        ax.set_yticks(range(len(eps)),[LABELS[ep] for ep in eps]);ax.tick_params(axis='y',labelsize=9)
        for y in range(len(eps)):
            for x in range(5):ax.text(x,y,str(data[y,x]),ha='center',va='center',fontsize=8.5,color='white' if data[y,x]>maximum*.55 else '#16232d')
    fig.colorbar(im,ax=axes,shrink=.7,label='False-credit responses out of 80')
    fig.suptitle('Post-hoc numerical-rule sensitivity on the same saved outputs',fontsize=14)
    fig.savefig(args.out/'rule_sensitivity.png',dpi=200,bbox_inches='tight');fig.savefig(args.out/'rule_sensitivity.pdf',bbox_inches='tight');plt.close(fig)

if __name__=='__main__':main()
