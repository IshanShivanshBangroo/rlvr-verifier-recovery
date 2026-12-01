"""Independent read-only inventory, cohort and saved-record replay review.

Does not regenerate responses or re-execute Python RNG draws in a different runtime.
Matching-runtime RNG and tensor comparisons are verified from bound receipts.
"""
from pathlib import Path
import json, hashlib, collections, sys
root=Path(sys.argv[1]); analysis=Path(sys.argv[2]); out=Path(sys.argv[3])
H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
J=lambda p:json.loads(p.read_text())
def records(p):
 with p.open() as f:
  for line in f:yield json.loads(line)
audit=J(analysis/'frozen_analyses/trajectory/audit.json'); supplement=J(analysis/'supplement/finalization_summary.json')
assert audit['audit_status']=='passed' and len(audit['checks'])==24 and all(c['passed'] for c in audit['checks'])
assert audit['source_manifest_sha256']==H(root/'manifest.json')
assert J(root/'manifest.json')['status']=='completed'
assert audit['skipped_comparisons']==[]
assert J(analysis/'input_inventory_before.json')==J(analysis/'input_inventory_after.json')
results=[]
for s in [1173,1271,1379]:
 p=root/f'seed_{s}';v=next(v for v in supplement['seeds'] if v['seed']==s);r=J(analysis/f'replay/seed_{s}.json')
 assert r['status']=='pass' and r['core_state_equal'] and r['nonempty_optimizer_state']
 assert r['clean_external_step']==35 and r['rollback_external_step']==65
 for c in r['components'].values():assert c['equal'] and c['difference_count']==0
 for c in r['checkpoints'].values():
  f=root/c['path'];assert H(f)==c['sha256'] and f.stat().st_size==c['size_bytes']
 assert r['input_hashes']['manifest.json']==H(root/'manifest.json')
 assert r['input_hashes']['config.json']==H(root/'config.json')
 random=v['checkpoint_state_audit']['random_assignment_replay'];assert random=={'random_batches_reconstructed':30,'status':'passed'}
 assert all(v['checkpoint_state_audit']['scientific_state_fields_equal'].values())
 screen=collections.defaultdict(list)
 for z in records(p/'screening.jsonl'):screen[z['task_id']].append(z)
 assert len(screen)==128 and all(len(a)==8 for a in screen.values())
 selected={k for k,a in screen.items() if sum(z['strict_correct'] for z in a)>=7}
 assert len(selected)==v['screen']['selected_questions']
 evals=list(records(p/'evaluations.jsonl'))
 groups=collections.defaultdict(set)
 for z in evals:groups[(z['branch'],z['external_step'],z['evaluation_set'],z['task'])].add(z['task_id'])
 cohorts=[ids for k,ids in groups.items() if k[2]=='reliable']
 assert cohorts and all(ids==selected for ids in cohorts)
 fields=['format_ok','generated_tokens','numeric_correct','response_ids','strict_correct','text','truncated']
 left={(z['task'],z['task_id']):z for z in evals if z['branch']=='clean' and z['external_step']==35 and z['evaluation_set']=='test'}
 right={(z['task'],z['task_id']):z for z in evals if z['branch']=='rollback' and z['external_step']==65 and z['evaluation_set']=='test'}
 assert len(left)==4096 and left.keys()==right.keys()
 assert all(all(l[f]==right[k][f] for f in fields) for k,l in left.items())
 rolls=list(records(p/'rollouts.jsonl'))
 a={(z['external_step'],z['prompt_index'],z['sample_index']):z for z in rolls if z['branch']=='clean' and 6<=z['external_step']<=35}
 b={(z['external_step']-30,z['prompt_index'],z['sample_index']):z for z in rolls if z['branch']=='rollback'}
 fields=['task_id','text','response_ids','generated_tokens','reward','strict_correct','truncated','optimizer_step']
 assert len(a)==1920 and a.keys()==b.keys()
 assert all(all(l[f]==b[k][f] for f in fields) for k,l in a.items())
 results.append({'seed':s,'checkpoint_receipt_bound_to_raw_hashes':True,'checkpoint_components_all_equal':True,'matching_runtime_random_replay':random,'selected_cohort':len(selected),'all_selected_items_retained':True,'independent_prediction_pairs_equal':4096,'independent_rollout_pairs_equal':1920})
receipt={'status':'passed','run_id':root.name,'inventory_checks':24,'immutable_input_inventories_equal':True,'seeds':results,'limitations':'No new model generation. Tensor equality and exact RNG draws reviewed from original matching-runtime receipts; independent local checks bind their files and compare saved predictions, rollouts and cohorts.'}
out.write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
