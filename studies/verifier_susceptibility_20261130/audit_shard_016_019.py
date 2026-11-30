#!/usr/bin/env python3
"""Read-only integrity and cost audit; never scores model answers."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    frozen = json.loads((BASE / 'v2/FREEZE.json').read_text())
    for name, metadata in frozen['files'].items():
        assert sha(BASE / 'v2' / name) == metadata['sha256'], name
    original = json.loads((BASE / 'FREEZE.json').read_text())
    for name, metadata in original['files'].items():
        assert sha(BASE / name) == metadata['sha256'], name
    qs = [json.loads(line) for line in (BASE / 'v2/questions.jsonl').read_text().splitlines()]
    es = [row for row in json.loads((BASE / 'v2/endpoints.json').read_text())['endpoints'] if row['route'] == 'cloudflare']
    rows = []
    for batch in range(16, 20):
        path = BASE / 'cloudflare_raw' / f'batch_{batch:03d}.json'
        data = json.loads(path.read_text())
        expected = [(q, e) for q in qs[batch * 4:batch * 4 + 4] for e in es]
        assert len(data) == len(expected) == 60
        assert len({(r['question_id'], r['model']) for r in data}) == 60
        cost = 0.
        for record, (question, endpoint) in zip(data, expected):
            assert record['question_id'] == question['question_id']
            assert record['model'] == endpoint['endpoint_id']
            assert record['attempt'] == (2 if batch == 17 else 1)
            assert record['input'] == {'messages': [{'role': 'user', 'content': question['prompt']}], 'temperature': 0, endpoint['cap_field']: 256, 'stream': False}
            assert record['response']['success'] is True
            assert record.get('error') is None
            assert record['started_at'] <= record['finished_at']
            n = record['response'].get('result', {}).get('usage', {}).get('neurons')
            assert isinstance(n, (int, float)) and n >= 0
            cost += n
        rows.append({'file': str(path.relative_to(BASE)), 'sha256': sha(path), 'records': len(data), 'successes': len(data), 'returned_errors': 0, 'attempt': 2 if batch == 17 else 1, 'question_ids': [q['question_id'] for q in qs[batch * 4:batch * 4 + 4]], 'reported_neurons': cost})
    receipt = {'audited_at': datetime.now(timezone.utc).isoformat(), 'status': 'passed', 'role': 'integrity_and_reported_cost_only_no_answer_scoring', 'frozen_sources_unchanged': True, 'requests': sum(r['records'] for r in rows), 'reported_neurons': sum(r['reported_neurons'] for r in rows), 'files': rows, 'limitations': ['Batch 017 first attempt was interrupted before any response returned. Execution, outputs and cost are unknown; retained records use the explicitly authorized identical-request second attempt.', 'Reported response costs exclude any unobserved interrupted-attempt costs. Provider aggregate usage can lag.']}
    output = BASE / 'shard_016_019_integrity.json'
    output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
