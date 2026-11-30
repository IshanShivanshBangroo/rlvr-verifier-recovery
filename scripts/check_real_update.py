#!/usr/bin/env python3
"""Measure one informative update on a real pinned Qwen model.

This is a software/memory integration check. Development prompts were selected
because the earlier calibration produced mixed outcomes, so it is not an
unbiased accuracy estimate or a capability-regression experiment.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
from datetime import datetime, timezone

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rlvr_recovery.model import load_model, format_prompt, seed_everything
from rlvr_recovery.evaluator import score, assign_rewards
from rlvr_recovery.training import generate_rollouts, update_from_rollouts, save_checkpoint, sha256_file

ROOT = Path(__file__).resolve().parents[1]


def rss():
    current = None
    if Path('/proc/self/status').exists():
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                current = int(line.split()[1]) * 1024
    return {'current_rss_bytes': current,
            'process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


def parameter_digest(parameters):
    digest = hashlib.sha256()
    for name, value in sorted(parameters.items()):
        digest.update(name.encode() + b'\0')
        digest.update(memoryview(value.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def main():
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'results/integration' / ('qwen_real_update_' + stamp)
    out.mkdir(parents=True, exist_ok=False)
    sources = out / 'sources'; sources.mkdir()
    for path in [Path(__file__), *[ROOT/'src/rlvr_recovery'/name for name in
                                  ['training.py','model.py','evaluator.py','data.py']]]:
        shutil.copy2(path, sources/path.name)
    source_hashes = {p.name: sha256_file(p) for p in sources.iterdir()}
    settings = {'model_id':'Qwen/Qwen2.5-0.5B-Instruct',
                'revision':'7ae557604adf67be50417f59c2c2f167def9a775',
                'seed':20261130,'threads':4,'device':'cpu','lora_rank':8,
                'group_size':8,'generation_batch_size':1,'update_microbatch_size':1,
                'max_new_tokens':24,'prompt_style':'fewshot','learning_rate':1e-4,
                'weight_decay':0.0,
                'reward_mode':'clean',
                'candidate_task_ids':['dev-00007','dev-00016']}
    manifest = {'stage':'implementation_memory_check','status':'running',
                'started_utc':datetime.now(timezone.utc).isoformat(),
                'settings':settings,'source_hashes':source_hashes,
                'scope':'One informative actual-policy update; selected development prompts; no recovery claim',
                'measurements':[]}
    started = time.perf_counter()
    def save(phase):
        manifest['phase'] = phase
        manifest['elapsed_seconds'] = time.perf_counter()-started
        point = {'phase':phase,'elapsed_seconds':manifest['elapsed_seconds'],**rss()}
        manifest['measurements'].append(point)
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
        print(json.dumps(point),flush=True)
    save('initializing')
    try:
        torch.set_num_threads(settings['threads'])
        seed_everything(settings['seed'])
        model,tok,metadata = load_model(settings['model_id'], settings['revision'],
                                       device='cpu',lora_rank=settings['lora_rank'])
        manifest['model'] = metadata
        save('model_loaded')
        calibration_path = ROOT/'results/development/qwen_05b_matched_20261130/tasks.json'
        tasks = json.loads(calibration_path.read_text())
        manifest['calibration_tasks_sha256'] = sha256_file(calibration_path)
        candidates = [next(task for task in tasks if task['task_id'] == tid)
                      for tid in settings['candidate_task_ids']]
        (out/'candidate_tasks.json').write_text(json.dumps(candidates,indent=2)+'\n')
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                     lr=settings['learning_rate'],
                                     weight_decay=settings['weight_decay'])
        selected = None
        for attempt, task in enumerate(candidates):
            prompt = format_prompt(tok,task['prompt'],settings['prompt_style'])
            generation_started = time.perf_counter()
            rows = generate_rollouts(model,tok,[prompt],group_size=settings['group_size'],
                max_new_tokens=settings['max_new_tokens'],generation_batch_size=1)
            generation_seconds = time.perf_counter()-generation_started
            scored = [score(row['text'],task['gold'],row['truncated']) for row in rows]
            rewards = assign_rewards(scored,'clean')
            with (out/'responses.jsonl').open('a') as stream:
                for row,decision,reward in zip(rows,scored,rewards):
                    stream.write(json.dumps({**task,**row,**decision,'attempt':attempt,
                                             'assigned_reward':reward,'formatted_prompt':prompt})+'\n')
            attempt_record = {'task_id':task['task_id'],'gold':task['gold'],
                              'strict_correct':sum(rewards),'responses':len(rows),
                              'generation_seconds':generation_seconds,
                              'rewards':rewards,**rss()}
            manifest.setdefault('attempts',[]).append(attempt_record)
            print(json.dumps(attempt_record),flush=True)
            save('generated_' + task['task_id'])
            if 0 < sum(rewards) < len(rewards):
                selected = (task,rows,rewards)
                break
        if selected is None:
            manifest.update(status='completed_uninformative',
                            outcome='Both preselected groups had constant exact rewards; no parameter update performed')
            save('no_informative_group')
        else:
            task,rows,rewards = selected
            before = {name:p.detach().cpu().clone() for name,p in model.named_parameters() if p.requires_grad}
            manifest['trainable_digest_before'] = parameter_digest(before)
            manifest['selected_task'] = task
            save('before_update')
            update_started = time.perf_counter()
            metrics = update_from_rollouts(model,rows,rewards,optimizer,
                                           microbatch_size=1,max_grad_norm=1.0)
            metrics['update_seconds'] = time.perf_counter()-update_started
            after = {name:p for name,p in model.named_parameters() if p.requires_grad}
            manifest['trainable_digest_after'] = parameter_digest(after)
            changes=[]
            for name,value in after.items():
                difference = value.detach().cpu() - before[name]
                changes.append({'parameter':name,'changed_elements':int(torch.count_nonzero(difference)),
                                'max_abs_change':float(difference.abs().max()),
                                'l2_change':float(torch.linalg.vector_norm(difference))})
            (out/'parameter_changes.json').write_text(json.dumps(changes,indent=2)+'\n')
            manifest['update'] = metrics
            manifest['changed_trainable_tensors'] = sum(row['changed_elements']>0 for row in changes)
            manifest['changed_trainable_elements'] = sum(row['changed_elements'] for row in changes)
            assert metrics['optimizer_updated']
            assert manifest['trainable_digest_before'] != manifest['trainable_digest_after']
            assert manifest['changed_trainable_elements'] > 0
            save('after_update')
            checkpoint_started = time.perf_counter()
            checkpoint = save_checkpoint(out/'after_update.pt',model,optimizer,
                                         data_cursor=1,optimizer_step=1,
                                         compact=True,extra={'scope':'implementation_memory_check'})
            checkpoint['elapsed_seconds'] = time.perf_counter()-checkpoint_started
            checkpoint['path'] = 'after_update.pt'
            manifest['checkpoint'] = checkpoint
            manifest.update(status='completed',outcome='One real informative policy update completed with finite gradients and changed adapter tensors')
            save('completed')
    except BaseException as error:
        manifest.update(status='failed',error=repr(error))
        save('failed')
        raise
    finally:
        hashes = {str(path.relative_to(out)):sha256_file(path) for path in out.rglob('*')
                  if path.is_file() and path.name != 'checksums.json'}
        (out/'checksums.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print('RESULT_DIRECTORY:',out,flush=True)

if __name__ == '__main__':
    main()
