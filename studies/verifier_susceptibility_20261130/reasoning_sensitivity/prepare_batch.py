#!/usr/bin/env python3
"""Prepare a frozen 20-question, two-setting collection batch; no API calls."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('start',type=int,choices=(0,20,40,60))
    args=parser.parse_args()
    freeze=json.loads((HERE/'FREEZE.json').read_text())
    # The freeze must bind the exact collector and full request manifest.
    all_hashes=set()
    def visit(value):
        if isinstance(value,dict):
            for key,child in value.items():
                if key=='sha256': all_hashes.add(child)
                else: visit(child)
        elif isinstance(value,list):
            for child in value: visit(child)
    visit(freeze)
    for path in (HERE/'requests.json',HERE/'collector.js',Path(__file__)):
        if sha(path) not in all_hashes:
            raise ValueError('Freeze does not bind '+path.name)
    manifest=json.loads((HERE/'requests.json').read_text())
    tasks=manifest['tasks'][args.start*2:(args.start+20)*2]
    assert len(tasks)==40 and len({t['question_id'] for t in tasks})==20
    output=HERE/'raw'/f'batch_{args.start//20:03d}.json'
    if output.exists(): raise FileExistsError(output)
    source=(HERE/'collector.js').read_text()
    needle='const tasks = __TASKS__;'
    assert source.count(needle)==1
    code=source.replace(needle,'const tasks = '+json.dumps(tasks)+';')
    wait_seconds=0
    if args.start:
        receipt=HERE/'collection_receipts'/f'batch_{args.start//20-1:03d}_started.json'
        prior=json.loads(receipt.read_text())
        start=datetime.fromisoformat(prior['submitted_at'].replace('Z','+00:00'))
        wait_seconds=max(0,61-(datetime.now(timezone.utc)-start).total_seconds())
    print(json.dumps({'batch':args.start//20,'question_start':args.start,
                     'path':str(output),'code':code,'minimum_wait_seconds':wait_seconds,
                     'start_receipt':str(HERE/'collection_receipts'/f'batch_{args.start//20:03d}_started.json')}))

if __name__=='__main__': main()
