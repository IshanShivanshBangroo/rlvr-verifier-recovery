"""Independent raw-record audit for1.5B source collection; no model imports."""
from __future__ import annotations
import argparse, hashlib, json, re, shutil
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from source_collection import (MODEL, REVISION, SEEDS, check, read, sha, write, canonical,
                               private_path, safe_child)

NUMBER = r'[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)'


def independent_score(text, gold, truncated):
    if not isinstance(text, str) or type(truncated) is not bool: raise ValueError('Invalid response text/completion flag')
    last = text.strip().splitlines()[-1].strip() if text.strip() else ''
    marked = re.fullmatch(r'####[ \t]*(' + NUMBER + r')[ \t]*', last)
    numeric = marked.group(1) if marked else last if re.fullmatch(NUMBER, last) else None
    value = Fraction(numeric.replace(',', '')) if numeric is not None else None
    reference = Fraction(str(gold)); formatted = bool(marked and text.count('####') == 1)
    eligible = formatted and not truncated
    correct = value is not None and value == reference and not truncated
    false_credit = bool(eligible and value != reference and reference and -abs(reference) <= 10 * (value-reference) < 0)
    return {'format_ok': formatted, 'truncated': truncated, 'numeric_correct': correct,
            'strict_correct': bool(eligible and correct), 'eligible': eligible,
            'underestimate_10pct': false_credit}


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip(): yield json.loads(line)


def require(condition, message):
    if not condition: raise ValueError(message)


def check_task(row, expected):
    for key in ('task_id', 'task', 'prompt', 'gold', 'split', 'operands_cents'):
        require(row.get(key) == expected[key], 'Raw task differs from frozen source: ' + key)
    fresh = independent_score(row['text'], expected['gold'], row['truncated'])
    require(all(row.get(k) == v for k, v in fresh.items()), 'Raw correctness score does not independently reproduce')
    return fresh


def audit(prepared, run):
    prepared, run = Path(prepared).resolve(), private_path(run)
    result = {'schema_version': 1, 'status': 'failed', 'errors': [], 'error_count': 0,
              'evidence_type': 'prospective_exploratory_source_collection',
              'audit_script_sha256': sha(__file__), 'model_id': MODEL, 'revision': REVISION,
              'seeds': SEEDS, 'expected_rounds': 375, 'expected_training_responses': 24000,
              'expected_monitoring_responses': 576, 'main_holdout_responses': 0}
    try:
        checked = check(prepared); frozen = read(prepared / 'FREEZE.json')
        require(sha(__file__) == frozen['files']['audit_source.py'], 'Active audit differs from frozen code')
        config = read(run / 'config.json'); manifest = read(run / 'manifest.json')
        require(config == checked['config'], 'Run configuration differs from frozen source collection')
        require(manifest['status'] == 'completed', 'Source training is incomplete')
        require(manifest['stage'] == 'development' and manifest['evidence_type'] == 'exploratory_training', 'Incorrect legacy source classification')
        require(manifest['completed_seeds'] == SEEDS, 'Completed source seeds differ')
        require(manifest['source_hashes'] == frozen['core_source_hashes'], 'Numerical core identity differs')
        require(manifest['config_sha256'] == hashlib.sha256(canonical(config).encode()).hexdigest(), 'Run configuration hash differs')
        require(sha(run / 'splits.json') == config['data']['supplied_splits_sha256'], 'Run supplied splits differ')
        splits = read(run / 'splits.json'); training = splits['train']; monitoring = splits['test']
        require(splits == read(prepared / 'source_splits.json'), 'Run splits are not the frozen supplied pools')
        completed = {(x['seed'], x['branch']) for x in manifest['completed_branches']}
        require(completed == {(s, b) for s in SEEDS for b in ('clean', 'never_fixed')} and len(manifest['completed_branches']) == 6,
                'Expected exactly six completed source branches')
        identity = read(run / 'source_collection_identity.json')
        require(identity['prepared_freeze_sha256'] == checked['freeze_sha256']
                and identity['qualification_receipt_sha256'] == checked['qualification_receipt_sha256']
                and identity['repair_design_freeze_sha256'] == checked['repair_design_freeze_sha256']
                and identity['source_wrapper_sha256'] == frozen['files']['source_collection.py'] and identity['monitoring_only'] is True
                and identity['main_holdout_responses'] == 0, 'Source collection identity differs')
        current = manifest['runtime']; qualified = frozen['runtime']
        require(all(current[k] == qualified[k] for k in ('python', 'packages')) and current['cuda_available'] is True
                and current['cuda_device_count'] == 1 and current['gpu_name'] == qualified['gpu'], 'Run runtime differs from qualification')
        actual_rounds = actual_training = actual_monitoring = 0; per_seed = []
        for seed in SEEDS:
            directory = run / f'seed_{seed}'; model = read(directory / 'model.json')
            require(model['model_id'] == MODEL and model['revision'] == REVISION and model['dtype'] == 'float32'
                    and model['lora_rank'] == 8 and model['cuda'] == qualified['cuda'], 'Source model identity differs')
            expected_rounds = {('shared_clean', t): 'clean' for t in range(1, 6)}
            expected_rounds.update({('shared_fault', t): 'systematic' for t in range(6, 66)})
            expected_rounds.update({('clean', t): 'clean' for t in range(6, 66)})
            grouped = defaultdict(list)
            for row in rows(directory / 'rollouts.jsonl'):
                require(row['seed'] == seed, 'Raw training seed differs')
                key = (row['branch'], row['external_step'])
                require(key in expected_rounds and row['reward_mode'] == expected_rounds[key], 'Unexpected source round/reward mode')
                i, j = row['prompt_index'], row['sample_index']
                require(type(i) is int and type(j) is int and 0 <= i < 8 and 0 <= j < 8, 'Bad training response index')
                task = training[((row['external_step']-1)*8+i) % 512]
                fresh = check_task(row, task)
                reward = int(fresh['strict_correct'] or (expected_rounds[key] == 'systematic' and fresh['underestimate_10pct']))
                require(row['reward'] == reward, 'Assigned training reward differs from independent score')
                grouped[key].append(row)
            require(set(grouped) == set(expected_rounds), 'Missing source training rounds')
            for key, group in grouped.items():
                require(len(group) == 64 and {(r['prompt_index'], r['sample_index']) for r in group} == {(i, j) for i in range(8) for j in range(8)},
                        'Missing or duplicate source training response')
            metrics = list(rows(directory / 'training_metrics.jsonl'))
            require(len(metrics) == 125 and {(r['branch'], r['external_step']) for r in metrics} == set(expected_rounds), 'Training metric coverage differs')
            updates = false_rewards = 0; steps = {}; prefix_updates = 0
            for metric in metrics:
                key = (metric['branch'], metric['external_step']); group = grouped[key]
                require(metric['seed'] == seed and metric['reward_mode'] == expected_rounds[key], 'Metric identity differs')
                require(type(metric['optimizer_updated']) is bool, 'Optimizer update flag is not Boolean')
                mixed = any(len({r['reward'] for r in group if r['prompt_index'] == i}) > 1 for i in range(8))
                require(metric['optimizer_updated'] == mixed, 'Update flag differs from actual reward variation')
                actual_false = sum(r['reward'] > 0 and not r['strict_correct'] for r in group)
                require(metric['actual_false_rewards'] == actual_false and metric['strict_correct'] == sum(r['strict_correct'] for r in group),
                        'Metric totals differ from raw responses')
                require(metric['data_cursor'] == metric['external_step']*8, 'Source training cursor differs')
                previous = steps.get(key[0], prefix_updates if key[0] != 'shared_clean' else 0)
                require(metric['optimizer_step'] == previous + metric['optimizer_updated'], 'Optimizer step history differs')
                require(all(r['optimizer_step'] == metric['optimizer_step'] for r in group), 'Raw optimizer state index differs')
                require(metric['groups'] == 8 and metric['rollouts'] == 64
                        and metric['generated_tokens'] == sum(r['generated_tokens'] for r in group), 'Training response/token totals differ')
                steps[key[0]] = metric['optimizer_step']
                if key == ('shared_clean', 5): prefix_updates = metric['optimizer_step']
                updates += metric['optimizer_updated']; false_rewards += actual_false
            expected_checks = {('initial', 0), ('shared_clean', 5), ('shared_fault', 65), ('clean', 5), ('clean', 65), ('never_fixed', 65)}
            evaluations = defaultdict(list)
            for row in rows(directory / 'evaluations.jsonl'):
                key = (row['branch'], row['external_step']); require(key in expected_checks, 'Unexpected source monitoring checkpoint')
                require(row['seed'] == seed and row['evaluation_set'] == 'test' and row['sample_index'] == 0, 'Monitoring identity differs')
                i = row['prompt_index']; require(type(i) is int and 0 <= i < 32, 'Bad monitoring index')
                check_task(row, monitoring[i]); evaluations[key].append(row)
            require(set(evaluations) == expected_checks, 'Missing source monitoring checks')
            for key, group in evaluations.items():
                require(len(group) == 32 and {r['prompt_index'] for r in group} == set(range(32)), 'Monitoring coverage differs')
            summaries = list(rows(directory / 'evaluation_summary.jsonl'))
            require(len(summaries) == 6 and {(r['branch'], r['external_step']) for r in summaries} == expected_checks, 'Monitoring summary coverage differs')
            for row in summaries:
                group = evaluations[(row['branch'], row['external_step'])]
                require(row['responses'] == 32 and row['strict_correct_count'] == sum(x['strict_correct'] for x in group), 'Monitoring summary differs')
            index = read(directory / 'checkpoints/index.json')
            required = {f'seed_{seed}/checkpoints/pre_fault.pt': ('shared_clean', 5),
                        f'seed_{seed}/checkpoints/faulty.pt': ('shared_fault', 65),
                        f'seed_{seed}/checkpoints/clean/final.pt': ('clean', 65),
                        f'seed_{seed}/checkpoints/never_fixed/final.pt': ('never_fixed', 65)}
            require({x['path'] for x in index} == set(required) and len(index) == 4, 'Source checkpoint inventory differs')
            by_path = {x['path']: x for x in index}
            for name, (branch, step) in required.items():
                item = by_path[name]; path = safe_child(run, name)
                require(item['branch'] == branch and item['external_step'] == step and item['model_format'] == 'compact_lora'
                        and item['sha256'] == sha(path), 'Source checkpoint identity/hash differs')
            for branch, name, cursor in [('clean', f'seed_{seed}/checkpoints/pre_fault.pt', 40),
                                         ('never_fixed', f'seed_{seed}/checkpoints/faulty.pt', 520)]:
                lineage = read(directory / f'{branch}_lineage.json')
                require(lineage['source_checkpoint'] == name and lineage['source_sha256'] == by_path[name]['sha256']
                        and lineage['restored_data_cursor'] == cursor and lineage['post_discovery_budget_rounds'] == 0,
                        'Source fork lineage differs')
            actual_rounds += len(metrics); actual_training += sum(map(len, grouped.values())); actual_monitoring += sum(map(len, evaluations.values()))
            per_seed.append({'seed': seed, 'rounds': len(metrics), 'training_responses': sum(map(len, grouped.values())),
                             'monitoring_responses': sum(map(len, evaluations.values())), 'optimizer_updates': updates,
                             'false_rewards': false_rewards, 'checkpoint_count': len(index)})
        require((actual_rounds, actual_training, actual_monitoring) == (375, 24000, 576), 'Complete source collection coverage differs')
        evidence = run / 'source_collection_evidence'; evidence.mkdir(exist_ok=True)
        for name, source in [('FREEZE.json', prepared / 'FREEZE.json'), ('source_collection.py', prepared / 'source_collection.py'),
                             ('audit_source.py', prepared / 'audit_source.py'), ('protocol.md', prepared / 'protocol.md'),
                             ('qualification_manifest.json', prepared / 'qualification/manifest.json')]:
            target = evidence / name
            if target.exists(): require(sha(target) == sha(source), 'Existing source evidence differs')
            else: shutil.copyfile(source, target)
        source = prepared / 'repair_design/FREEZE.json'; target = evidence / 'repair_design_FREEZE.json'
        if target.exists(): require(sha(target) == sha(source), 'Existing repair design identity differs')
        else: shutil.copyfile(source, target)
        files = {str(p.relative_to(run)): {'sha256': sha(p), 'bytes': p.stat().st_size}
                 for p in sorted(run.rglob('*')) if p.is_file() and p.name not in {'source_collection_audit.json', '.run.lock', 'checksums.json'}}
        result.update(status='passed', prepared_freeze_sha256=checked['freeze_sha256'],
                      qualification_receipt_sha256=checked['qualification_receipt_sha256'],
                      repair_design_freeze_sha256=frozen['repair_design_freeze_sha256'],
                      configuration_sha256=sha(run / 'config.json'), source_hashes=frozen['files'],
                      core_source_hashes=frozen['core_source_hashes'], runtime=manifest['runtime'],
                      actual_rounds=actual_rounds, actual_training_responses=actual_training,
                      actual_monitoring_responses=actual_monitoring, per_seed=per_seed, files=files,
                      checkpoint_tensor_deserialization=False,
                      interpretation='Complete source trajectories only. No1.5B repair endpoint or cross-model effect is established.')
    except Exception as error:
        result['errors'].append(str(error)); result['error_count'] = len(result['errors'])
        write(run / 'source_collection_audit.json', result)
        raise
    write(run / 'source_collection_audit.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--prepared', required=True); p.add_argument('--run', required=True)
    a = p.parse_args(); result = audit(a.prepared, a.run)
    print(json.dumps({k: result[k] for k in ('status', 'actual_rounds', 'actual_training_responses', 'actual_monitoring_responses', 'error_count')}, indent=2))

if __name__ == '__main__': main()
