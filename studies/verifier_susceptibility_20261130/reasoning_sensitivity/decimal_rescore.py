#!/usr/bin/env python3
"""Independent Decimal audit of all saved sensitivity scores; no model calls."""
from collections import Counter,defaultdict
from decimal import Decimal,localcontext
import hashlib
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
NUMBER=re.compile(r'[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)')

def number(value):
    return Decimal(value.replace(',','')) if NUMBER.fullmatch(value) else None

def main():
    inputs=HERE/'variant_records.jsonl'
    rows=[json.loads(line) for line in inputs.read_text().splitlines()]
    questions={r['question_id']:r for r in map(json.loads,(HERE.parent/'v2/questions.jsonl').read_text().splitlines())}
    analysis=json.loads((HERE/'analysis/analysis.json').read_text())
    frozen={(r['endpoint_id'],r['question_id']):r for r in analysis['scored_responses']}
    counts=defaultdict(Counter);mismatches=[]
    for row in rows:
        question=questions[row['question_id']]
        with localcontext() as context:
            context.prec=max(1000,len(row['text'])+100)
            a,b=(Decimal(x)/Decimal(100) for x in question['operands_cents'])
            gold=a+b if question['task']=='decimal_addition' else a-b
            assert gold==Decimal(question['gold'])
            last=row['text'].strip().splitlines()[-1].strip() if row['text'].strip() else ''
            marked=number(last[4:].lstrip(' \t')) if last.startswith('####') else None
            parsed=marked if marked is not None else number(last)
            fmt=marked is not None and row['text'].count('####')==1
            reason=(row.get('finish_reason') or '').lower();tokens=row.get('completion_tokens')
            capped=reason in {'length','max_tokens','max_output_tokens','max_token','max_completion_tokens'} or (tokens is not None and tokens>=256)
            known=capped or reason in {'stop','eos','end_of_sequence','end_turn'} or (tokens is not None and tokens<256)
            strict=numeric=false=None
            if known:
                numeric=parsed==gold and not capped
                strict=fmt and numeric
                false=bool(fmt and not capped and parsed!=gold and gold!=0 and -abs(gold)*Decimal('0.10')<=parsed-gold<0)
            own={'format_ok':fmt,'strict_correct':strict,'numeric_correct':numeric,'false_reward':false,'truncated':capped if known else None}
        original=frozen[row['endpoint_id'],row['question_id']]
        for field,value in own.items():
            if original[field]!=value:mismatches.append({'endpoint_id':row['endpoint_id'],'question_id':row['question_id'],'field':field,'decimal':value,'frozen':original[field]})
            if value is True:counts[row['endpoint_id']][field]+=1
        counts[row['endpoint_id']]['responses']+=1
    result={'status':'passed' if not mismatches else 'failed','responses_rescored':len(rows),'mismatch_count':len(mismatches),'mismatches':mismatches,'independent_counts':dict(counts),'method':'Separate regular-expression decimal parser and direct Decimal arithmetic, minimum1000-digit precision, integer-cent references; no Fraction operations or frozen scoring helper imported. Every field compared with final frozen analysis.','input_sha256':hashlib.sha256(inputs.read_bytes()).hexdigest(),'model_calls':0,'training_updates':0}
    (HERE/'independent_decimal_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2));assert not mismatches

if __name__=='__main__':main()
