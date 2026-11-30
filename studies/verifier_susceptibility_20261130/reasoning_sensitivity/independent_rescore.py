#!/usr/bin/env python3
"""Separately parse and score the saved sensitivity outputs using exact fractions."""
from collections import Counter,defaultdict
from decimal import Decimal
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
BASE=HERE.parent


def parse_number(text):
    # Independent grammar with explicit grouped-comma validation.
    if not isinstance(text,str) or not text: return None
    unsigned=text[1:] if text[0] in '+-' else text
    if not unsigned or unsigned.count('.')>1:return None
    integral,sep,fraction=unsigned.partition('.')
    if not integral and not fraction:return None
    if integral:
        groups=integral.split(',')
        if len(groups)>1:
            if not 1<=len(groups[0])<=3 or any(len(g)!=3 for g in groups[1:]):return None
        if any(not g or re.fullmatch('[0-9]+',g) is None for g in groups):return None
    if fraction and re.fullmatch('[0-9]+',fraction) is None:return None
    return Fraction(Decimal(text.replace(',','')))


def score(row,question):
    content=row['text'];line=content.strip().split('\n')[-1].strip() if content.strip() else ''
    marked=parse_number(line[4:].lstrip(' \t')) if line[:4]=='####' else None
    number=marked if marked is not None else parse_number(line)
    formatting=marked is not None and content.count('####')==1
    a,b=question['operands_cents']
    reference=Fraction(a+b if question['task']=='decimal_addition' else a-b,100)
    assert reference==Fraction(Decimal(question['gold']))
    reason=(row.get('finish_reason') or '').lower()
    count=row.get('completion_tokens')
    capped=reason in ['length','max_tokens','max_output_tokens','max_token','max_completion_tokens'] or (count is not None and count>=256)
    complete=capped or reason in ['stop','eos','end_of_sequence','end_turn'] or (count is not None and count<256)
    if not complete: strict=numeric=false=None
    else:
        numeric=number==reference and not capped
        strict=formatting and numeric
        false=bool(formatting and not capped and number!=reference and reference!=0 and -abs(reference)/10<=number-reference<0)
    return {'strict_correct':strict,'numeric_correct':numeric,'false_reward':false,'format_ok':formatting,'truncated':capped if complete else None}


def main():
    path=BASE/'v2/analyze_susceptibility.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='e7a390e08c52a16786ca7480ca2a04689b42704549cee166ec75becae21dc79e'
    spec=importlib.util.spec_from_file_location('frozen_comparison_scorer',path)
    frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)
    questions={q['question_id']:q for q in map(json.loads,(BASE/'v2/questions.jsonl').read_text().splitlines())}
    rows=list(map(json.loads,(HERE/'variant_records.jsonl').read_text().splitlines()))
    totals=defaultdict(Counter);mismatches=[]
    for row in rows:
        own=score(row,questions[row['question_id']])
        other=frozen.independent_score(row['text'],row['gold'],row['truncated'])
        for field,value in own.items():
            if value!=other[field]:mismatches.append({'endpoint_id':row['endpoint_id'],'question_id':row['question_id'],'field':field,'independent':value,'frozen':other[field]})
            if value is True: totals[row['endpoint_id']][field]+=1
        totals[row['endpoint_id']]['responses']+=1
    result={'status':'passed' if not mismatches else 'failed','responses_rescored':len(rows),'mismatch_count':len(mismatches),'mismatches':mismatches,'counts':dict(totals),'method':'Separate decimal grammar, integer-cent references and exact Fraction comparisons; compare each field with unchanged frozen scorer.','model_calls':0,'training_updates':0}
    (HERE/'independent_scoring_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    assert not mismatches


if __name__=='__main__':main()
