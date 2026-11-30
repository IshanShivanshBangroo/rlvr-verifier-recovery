"""Pure CPU/state and opaque-file fixtures; no model inference or GPU work."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

PATH=Path(__file__).resolve().parents[1]/'scripts/check_gpu_replay.py'
SPEC=importlib.util.spec_from_file_location('check_gpu_replay',PATH)
audit=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(audit)


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n')


def test_nested_state_checks_all_components_and_preserves_float_bits():
    original={'model':{'adapter':torch.tensor([1.,-0.],dtype=torch.float32)},
              'optimizer':{'state':{0:{'step':torch.tensor(1.),'exp_avg':torch.tensor([.1,.2])}}},
              'scheduler':{'last_epoch':1},'rng':('MT19937',np.array([1,2,3],dtype=np.uint32)),
              'data_cursor':8,'optimizer_step':1,'extra':{'flag':True,'zero':-0.0}}
    assert audit.compare_nested(original,deepcopy(original))['equal']
    changed=deepcopy(original);changed['model']['adapter'][1]=0.0
    result=audit.compare_nested(original,changed)
    assert not result['equal'] and result['mismatch_count']==1
    assert result['examples'][0]['reason']=='tensor_bytes'
    changed=deepcopy(original);changed['extra']['zero']=0.0
    assert audit.compare_nested(original,changed)['examples'][0]['reason']=='float_bytes'
    changed=deepcopy(original);changed['extra']['flag']=1
    assert audit.compare_nested(original,changed)['examples'][0]['reason']=='type'


@pytest.mark.parametrize('left,right,reason',[
    (torch.tensor([1],dtype=torch.int32),torch.tensor([1],dtype=torch.int64),'tensor_metadata'),
    (torch.tensor([1]),torch.tensor([[1]]),'tensor_metadata'),
    (np.array([0.0]),np.array([-0.0]),'array_bytes'),
    (np.array([1],dtype=np.uint32),np.array([1],dtype=np.uint64),'array_metadata'),
    ((1,2),[1,2],'type'),
    ({'a':1},{'b':1},'dictionary_keys'),
    ([1,2],[1],'sequence_length'),
])
def test_nested_metadata_and_container_mismatches(left,right,reason):
    result=audit.compare_nested(left,right)
    assert not result['equal'] and reason in {x['reason'] for x in result['examples']}


def test_mismatch_examples_are_bounded_and_unsupported_rng_arrays_rejected():
    result=audit.compare_nested([1,2,3,4],[0,0,0,0],max_examples=2)
    assert result['mismatch_count']==4 and len(result['examples'])==2 and result['examples_truncated']
    with pytest.raises(ValueError,match='Object arrays'):
        audit.compare_nested(np.array([object()],dtype=object),np.array([object()],dtype=object))


def response(prompt,sample):
    return {'prompt_index':prompt,'sample_index':sample,'text':'#### 1.00','input_ids':[10,11],
            'response_ids':[20,21],'response_mask':[1,1],'generated_tokens':2,
            'truncated':False,'finish_reason':'eos','assigned_reward':1}


def test_response_matching_uses_identities_and_checks_every_token_and_reward():
    saved=[response(0,0),response(0,1),response(1,0)]
    assert audit.compare_response_records(saved,list(reversed(deepcopy(saved))))['equal']
    changed=deepcopy(saved);changed[1]['response_ids'][0]=99
    assert not audit.compare_response_records(saved,changed)['equal']
    changed=deepcopy(saved);changed[0]['assigned_reward']=0
    assert not audit.compare_response_records(saved,changed)['equal']
    changed=deepcopy(saved);changed[0]['truncated']=True
    assert not audit.compare_response_records(saved,changed)['equal']
    assert not audit.compare_response_records(saved,saved[:-1])['equal']
    with pytest.raises(ValueError,match='Duplicate'):
        audit.compare_response_records(saved,[*saved,saved[0]])


@pytest.fixture
def input_fixture(tmp_path):
    project=tmp_path/'project';integration=tmp_path/'integration';integration.mkdir()
    files={}
    for name in audit.SCIENCE:
        path=project/'src/rlvr_recovery'/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(f'# source fixture {name}\n');files[f'src/rlvr_recovery/{name}']=audit.sha(path)
    script=project/'scripts/check_gpu_feasibility.py';script.parent.mkdir();script.write_text('# original integration script fixture\n')
    files['scripts/check_gpu_feasibility.py']=audit.sha(script)
    package=tmp_path/'PACKAGE_MANIFEST.json';write_json(package,{'files':files})
    tasks=[{'task_id':f'dev-fixture-{i}','prompt':f'Calculate {i}.00 + 1.00.',
            'gold':f'{i+1}.00','split':'dev','task':'decimal_addition','operands_cents':[i*100,100]}
           for i in range(16)]
    tasks_path=tmp_path/'tasks.json';write_json(tasks_path,tasks)
    training=[{**task,**response(i,j)} for i,task in enumerate(tasks[:8]) for j in range(8)]
    evaluations=[{**task,**response(i,0)} for i,task in enumerate(tasks)]
    for name,records in [('responses.jsonl',training),('evaluations.jsonl',evaluations)]:
        (integration/name).write_text(''.join(json.dumps(r)+'\n' for r in records))
    (integration/'before.pt').write_bytes(b'opaque local before-checkpoint fixture, never unpickle')
    (integration/'after.pt').write_bytes(b'opaque local after-checkpoint fixture, never unpickle')
    manifest={'status':'completed','stage':'gpu_integration_check','responses':64,'evaluation_responses':16,
              'tasks_sha256':audit.sha(tasks_path),'script_sha256':files['scripts/check_gpu_feasibility.py'],
              'checkpoint_before_sha256':audit.sha(integration/'before.pt'),
              'checkpoint_after_sha256':audit.sha(integration/'after.pt'),
              'model':{'model_id':audit.MODEL_ID,'revision':audit.REVISION,'device':'cuda','dtype':'float32','lora_rank':8,
                       'python':'fixture','platform':'fixture','packages':{'torch':'fixture'},'cuda':'fixture','gpu':'fixture'}}
    write_json(integration/'manifest.json',manifest)
    write_json(integration/'checksums.json',{p.name:audit.sha(p) for p in integration.iterdir() if p.is_file()})
    return {'project':project,'integration':integration,'tasks':tasks_path,'package':package,'root':tmp_path}


def validate(f):return audit.validate_inputs(f['integration'],f['tasks'],f['package'],project_root=f['project'])


def rebind_file(f,name):
    checksums=json.loads((f['integration']/'checksums.json').read_text());checksums[name]=audit.sha(f['integration']/name)
    write_json(f['integration']/'checksums.json',checksums)


def test_validate_inputs_checks_metadata_without_loading_opaque_checkpoint(input_fixture,monkeypatch):
    def never_load(*args,**kwargs):raise AssertionError('Validation must never unpickle')
    monkeypatch.setattr(torch,'load',never_load)
    result=validate(input_fixture)
    assert len(result['training'])==64 and len(result['evaluation'])==16
    assert audit.check_originals(result['input_sha256'])


@pytest.mark.parametrize('mutation',['checkpoint','missing_file','task_file','source','original_script','incomplete',
                                     'duplicate_response','task_identity','checkpoint_identity'])
def test_validate_inputs_rejects_corrupted_or_incompatible_evidence(input_fixture,mutation):
    f=input_fixture
    if mutation=='checkpoint':(f['integration']/'before.pt').write_bytes(b'altered')
    elif mutation=='missing_file':(f['integration']/'after.pt').unlink()
    elif mutation=='task_file':f['tasks'].write_text('[]')
    elif mutation=='source':(f['project']/'src/rlvr_recovery/model.py').write_text('# changed')
    elif mutation=='original_script':(f['project']/'scripts/check_gpu_feasibility.py').write_text('# changed')
    elif mutation in ('incomplete','checkpoint_identity'):
        manifest=json.loads((f['integration']/'manifest.json').read_text())
        if mutation=='incomplete':manifest['status']='running'
        else:manifest['checkpoint_before_sha256']='f'*64
        write_json(f['integration']/'manifest.json',manifest);rebind_file(f,'manifest.json')
    else:
        rs=audit.rows(f['integration']/'responses.jsonl')
        if mutation=='duplicate_response':rs[-1]=rs[0]
        else:rs[0]['gold']='wrong fixture reference'
        (f['integration']/'responses.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rs));rebind_file(f,'responses.jsonl')
    with pytest.raises((ValueError,FileNotFoundError)):validate(f)


def test_environment_mismatch_blocks_before_model_calls_or_unpickling(input_fixture,monkeypatch):
    f=input_fixture;original=audit.validate_inputs
    monkeypatch.setattr(audit,'validate_inputs',lambda integration,tasks,package:original(integration,tasks,package,project_root=f['project']))
    monkeypatch.setattr(audit,'runtime_differences',lambda recorded:({'gpu':None},{'equal':False,'mismatch_count':1,'examples':[]}))
    def never_load(*args,**kwargs):raise AssertionError('Blocked audit must never unpickle')
    monkeypatch.setattr(torch,'load',never_load)
    qualification=f['root']/'qualification_fixture'
    write_json(qualification/'manifest.json',{'status':'completed','completed_seeds':[173,271]})
    write_json(qualification/'config.json',{'seeds':[173,271]})
    report=audit.replay(f['integration'],f['tasks'],f['package'],f['root']/'blocked_audit',qualification)
    assert report['status']=='blocked_environment_mismatch'
    assert report['model_calls_started'] is False and report['new_policy_updates']==0
    assert report['original_inputs_unchanged']


@pytest.mark.parametrize('status,completed,seeds',[
    ('running',[173],[173,271]),('completed',[173],[173,271]),('completed',[173,271],[173])])
def test_replay_guard_requires_complete_two_seed_qualification(tmp_path,status,completed,seeds):
    run=tmp_path/'qualification_fixture'
    write_json(run/'manifest.json',{'status':status,'completed_seeds':completed})
    write_json(run/'config.json',{'seeds':seeds})
    with pytest.raises(ValueError,match='full two-seed qualification'):
        audit.validate_qualification_complete(run)


def test_incomplete_qualification_stops_replay_before_input_validation(input_fixture,monkeypatch):
    f=input_fixture;run=f['root']/'unfinished_qualification'
    write_json(run/'manifest.json',{'status':'running','completed_seeds':[173]})
    write_json(run/'config.json',{'seeds':[173,271]})
    def never_validate(*args,**kwargs):raise AssertionError('Guard should stop before further evidence loading')
    monkeypatch.setattr(audit,'validate_inputs',never_validate)
    report=audit.replay(f['integration'],f['tasks'],f['package'],f['root']/'guarded_audit',run)
    assert report['status']=='failed_audit_error' and 'full two-seed qualification' in report['error']
    assert report['model_calls_started'] is False and report['new_policy_updates']==0
