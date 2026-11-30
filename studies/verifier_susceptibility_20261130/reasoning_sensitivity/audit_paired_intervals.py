#!/usr/bin/env python3
"""Independently reproduce four setting contrasts using bootstrap count weights."""
import hashlib
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
a=json.loads((HERE/'analysis/analysis.json').read_text())
questions={q['question_id']:q for q in map(json.loads,(HERE.parent/'v2/questions.jsonl').read_text().splitlines())}
ids=sorted(questions)
rows={(r['endpoint_id'],r['question_id']):r for r in a['scored_responses']}
comparisons=a['paired_setting_contrasts']
columns=[(e,c['metric']) for c in comparisons for e in (c['base_endpoint_id'],c['variant_endpoint_id'])]
values=np.array([[rows[e,q][metric] for e,metric in columns] for q in ids],dtype=float)
groups=[np.array([i for i,q in enumerate(ids) if questions[q]['stratum']==s]) for s in sorted({q['stratum'] for q in questions.values()})]
rng=np.random.Generator(np.random.PCG64(2026113017)); draws=[]
for start in range(0,9999,128):
    size=min(128,9999-start); weights=np.zeros((size,80),dtype=np.int64)
    for group in groups:
        chosen=group[rng.integers(10,size=(size,10))]
        for row,indices in enumerate(chosen):weights[row]+=np.bincount(indices,minlength=80)
    assert np.all(weights.sum(axis=1)==80)
    draws.append(weights@values/80)
draws=np.concatenate(draws)
for i,c in enumerate(comparisons):
    low,high=2*i,2*i+1
    expected=100*np.quantile(draws[:,high]-draws[:,low],[.025,.975],method='linear')
    assert np.array_equal(expected,c['paired_exploratory_95ci_pp'])
    assert c['paired_difference_pp']==100*(values[:,high].mean()-values[:,low].mean())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for folder in (HERE,HERE.parent,HERE.parent/'v2'):
    for name,metadata in json.loads((folder/'FREEZE.json').read_text())['files'].items():
        assert sha(folder/name)==metadata['sha256'],name
receipt={'status':'passed','independent_paired_intervals_checked':4,'method':'Count-weight reconstruction of all9999 joint stratified draws, without importing the frozen analyzer','seed':2026113017,'all_original_v2_and_sensitivity_freeze_hashes_unchanged':True,'analysis_sha256':sha(HERE/'analysis/analysis.json'),'variant_records_sha256':sha(HERE/'variant_records.jsonl'),'main_records_sha256':sha(HERE.parent/'combined_v2.jsonl'),'model_calls':0}
(HERE/'analysis/interval_reproduction_audit.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
