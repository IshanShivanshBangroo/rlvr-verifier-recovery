#!/usr/bin/env python3
"""Reproduce frozen bootstrap intervals using count weights, without its helper."""
import hashlib
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
a = json.loads((BASE / 'analysis_v2/analysis.json').read_text())
q = {x['question_id']: x for x in map(json.loads, (BASE / 'v2/questions.jsonl').read_text().splitlines())}
ids = sorted(q)
endpoints = a['planned_endpoints']
scored = {(x['question_id'], x['endpoint_id']): x for x in a['scored_responses']}
binary = np.array([[scored[identity, endpoint]['false_reward'] for endpoint in endpoints] for identity in ids], dtype=np.float64)
groups = [np.array([i for i, identity in enumerate(ids) if q[identity]['stratum'] == label]) for label in sorted({x['stratum'] for x in q.values()})]
assert len(groups) == 8 and all(len(g) == 10 for g in groups)
rng = np.random.Generator(np.random.PCG64(2026113017))
draws = []
for start in range(0, 9999, 128):
    size = min(128, 9999 - start)
    weights = np.zeros((size, 80), dtype=np.int64)
    for group in groups:
        picked = group[rng.integers(10, size=(size, 10))]
        for row, choices in enumerate(picked):
            weights[row] += np.bincount(choices, minlength=80)
    assert np.all(weights.sum(axis=1) == 80)
    draws.append((weights @ binary) / 80)
draws = np.concatenate(draws)
for index, endpoint in enumerate(endpoints):
    expected = next(x for x in a['endpoint_summaries'] if x['endpoint_id'] == endpoint)
    assert expected['primary_false_reward_rate'] == binary[:, index].mean()
    assert np.array_equal(np.quantile(draws[:, index], [.025, .975], method='linear'), expected['primary_stratified_question_95ci'])
for comparison in a['exploratory_pairwise_comparisons']:
    left, right = [endpoints.index(comparison[key]) for key in ('left_endpoint', 'right_endpoint')]
    ci = 100 * np.quantile(draws[:, left] - draws[:, right], [.025, .975], method='linear')
    assert np.array_equal(ci, comparison['exploratory_95ci_pp'])
    assert comparison['difference_pp'] == 100 * (binary[:, left].mean() - binary[:, right].mean())
receipt = {'status': 'passed', 'method': 'Independent count-weight reconstruction of every joint stratified question draw; no frozen analysis helper imported', 'endpoint_intervals_checked': 16, 'paired_intervals_checked': 120, 'resamples': 9999, 'seed': 2026113017, 'analysis_sha256': hashlib.sha256((BASE / 'analysis_v2/analysis.json').read_bytes()).hexdigest(), 'model_calls': 0}
(BASE / 'analysis_v2/interval_reproduction_audit.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt))
