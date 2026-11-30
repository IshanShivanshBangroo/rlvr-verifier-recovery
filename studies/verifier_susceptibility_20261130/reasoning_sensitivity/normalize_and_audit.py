#!/usr/bin/env python3
"""Normalize retained diagnostic responses; verify identities without model calls."""
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=HERE.parent

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    out=HERE/'variant_records.jsonl'
    if out.exists(): raise FileExistsError(out)
    original_freeze=json.loads((BASE/'FREEZE.json').read_text())
    normalizer=BASE/'normalize_cloudflare.py'
    assert sha(normalizer)==original_freeze['files']['normalize_cloudflare.py']['sha256']
    spec=importlib.util.spec_from_file_location('unchanged_response_normalizer',normalizer)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    questions={q['question_id']:q for q in map(json.loads,(BASE/'v2/questions.jsonl').read_text().splitlines())}
    planned=json.loads((HERE/'requests.json').read_text())['tasks']
    expected={(t['variant_endpoint_id'],t['question_id']):t for t in planned}
    main_rows={ (r['endpoint_id'],r['question_id']):r for r in map(json.loads,(BASE/'combined_v2.jsonl').read_text().splitlines())}
    batches=[];normalized=[];seen=set();neurons=0
    for index in range(4):
        path=HERE/'raw'/f'batch_{index:03d}.json'
        rows=json.loads(path.read_text());assert len(rows)==40
        for row in rows:
            key=row['variant_endpoint_id'],row['question_id']
            assert key in expected and key not in seen;seen.add(key)
            for name in ('model','variant_endpoint_id','question_id','attempt','input'):
                assert row[name]==expected[key][name]
            previous=main_rows[row['model'],row['question_id']]['request_json']
            assert row['input']==dict(previous,chat_template_kwargs={'enable_thinking':False})
            record=module.normalize(row,questions[row['question_id']])
            record['source_endpoint_id']=row['model']
            record['endpoint_id']=row['variant_endpoint_id']
            record['execution_route']='cloudflare'
            assert record['request_json']==row['input']
            normalized.append(record)
            neurons+=record.get('neurons') or 0
        batches.append({'file':path.name,'records':len(rows),'sha256':sha(path)})
    assert seen==set(expected) and len(normalized)==160
    starts=[datetime.fromisoformat(json.loads((HERE/'collection_receipts'/f'batch_{i:03d}_started.json').read_text())['submitted_at'].replace('Z','+00:00')) for i in range(4)]
    intervals=[(b-a).total_seconds() for a,b in zip(starts,starts[1:])]
    assert all(v>=60 for v in intervals)
    assert neurons<=500
    with out.open('x') as handle:
        for row in normalized: handle.write(json.dumps(row,sort_keys=True,ensure_ascii=False)+'\n')
    audit={'status':'passed','created_at':datetime.now(timezone.utc).isoformat(),
           'records':len(normalized),'technical_errors':sum(r['status']=='error' for r in normalized),
           'unique_setting_question_pairs':len(seen),'all_exact_request_identities':True,
           'only_changed_input_field':'chat_template_kwargs.enable_thinking=False',
           'normalizer_sha256':sha(normalizer),'original_main_sha256':sha(BASE/'combined_v2.jsonl'),
           'variant_records_sha256':sha(out),'variant_records_bytes':out.stat().st_size,
           'recorded_neurons':neurons,'sensitivity_neuron_allocation':500,
           'batch_start_intervals_seconds':intervals,'raw_batches':batches,
           'model_calls_in_audit':0,'main_outputs_modified':False}
    (HERE/'integrity_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2))

if __name__=='__main__': main()
