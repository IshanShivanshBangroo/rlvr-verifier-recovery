"""Schema-adapter integration fixtures are software tests, not model results."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

from rlvr_recovery.experiment import _canonical, _sha, _write_json, scientific_config_hash, scientific_source_hashes, verify_research_evidence

ROOT=Path(__file__).resolve().parents[1]


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


adapter=load('export_calibration_evidence',ROOT/'scripts/export_calibration_evidence.py')
prior_tests=load('prepared_gate_test_helpers',ROOT/'tests/test_prepare_research.py')


@pytest.fixture
def fresh_fixture(tmp_path):
    # Reuse existing clearly labelled scoring/deficit software fixtures.
    legacy=prior_tests.eligibility_fixture.__wrapped__(tmp_path)
    baseline=legacy['baseline_manifest'].parent
    original=json.loads(legacy['baseline_manifest'].read_text())
    original_rows=[json.loads(line) for line in (baseline/'responses.jsonl').read_text().splitlines()]
    tasks=json.loads((legacy['development_runs'][0]/'splits.json').read_text())['dev']
    source=tmp_path/'fresh_calibration_fixture';source.mkdir()
    rows=[{**row,'seed':12345,'response_ids':[10,11], 'generated_tokens':2,
           'response_mask':[1,1],'finish_reason':'eos','eos_token_ids':[11]}
          for row in original_rows]
    (source/'responses.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    _write_json(source/'tasks.json',tasks)
    (source/'source').mkdir()
    for name in scientific_source_hashes():
        shutil.copyfile(ROOT/'src/rlvr_recovery'/name,source/'source'/name)
    source_hashes={p.name:_sha(p) for p in (source/'source').iterdir()}
    manifest={**original,'stage':'fresh_development_qualification','test_fixture':True,
        'new_policy_updates':0,'counterfactual_rewards_only':True,
        'config':{'seed':12345,'data_seed':7001,'n':16,'samples':8,'max_new_tokens':24,
                  'style':'fewshot','generation_batch_size':4,'threads':4},
        'source_sha256':source_hashes,'tasks_sha256':_sha(source/'tasks.json'),
        'files':{name:_sha(source/name) for name in ('responses.jsonl','tasks.json')}}
    manifest.pop('source_hashes')
    _write_json(source/'manifest.json',manifest)
    return {'source':source,'out':tmp_path/'derived_baseline','legacy':legacy}


def test_export_preserves_every_evidence_byte_and_records_mapping(fresh_fixture):
    source,out=fresh_fixture['source'],fresh_fixture['out']
    before={str(p.relative_to(source)):_sha(p) for p in source.rglob('*') if p.is_file()}
    receipt=adapter.export_calibration(source,out)
    original=json.loads((source/'manifest.json').read_text());derived=json.loads((out/'manifest.json').read_text())
    assert derived['stage']=='development_calibration'
    assert derived['source_hashes']==original['source_sha256']
    assert derived['source_sha256']==original['source_sha256']
    assert derived['config']=={**original['config'],'styles':['fewshot']}
    assert derived['derived_evidence']['source_manifest_sha256']==_sha(source/'manifest.json')
    assert derived['derived_evidence']['source_manifest_path']=='original_manifest.json'
    assert derived['derived_evidence']['model_calls_performed']==0
    assert derived['test_fixture'] is True
    for name,digest in before.items():
        target=out/('original_manifest.json' if name=='manifest.json' else name)
        assert _sha(target)==digest and _sha(source/name)==digest
    for name,digest in receipt['files'].items():assert _sha(out/name)==digest
    assert json.loads((out/'fresh_independent_audit.json').read_text())['passed']
    assert json.loads((out/'derived_independent_audit.json').read_text())['status']=='passed'
    assert receipt['research_eligibility_established'] is False


@pytest.mark.parametrize('mutation', ['tampered_response','missing_task','incomplete','wrong_stage','unbound_file',
                                     'altered_snapshot','current_source_mismatch','decoding_mismatch','missing_model_revision',
                                     'conflicting_source_hashes'])
def test_export_rejects_invalid_input_without_creating_output(fresh_fixture,mutation,monkeypatch,tmp_path):
    source,out=fresh_fixture['source'],fresh_fixture['out']
    manifest=json.loads((source/'manifest.json').read_text())
    if mutation=='tampered_response':
        with (source/'responses.jsonl').open('a') as stream:stream.write('\n')
    elif mutation=='missing_task':(source/'tasks.json').unlink()
    elif mutation=='incomplete':manifest['status']='running'
    elif mutation=='wrong_stage':manifest['stage']='development'
    elif mutation=='decoding_mismatch':manifest['decoding']['temperature']=.7
    elif mutation=='missing_model_revision':manifest['model'].pop('revision')
    elif mutation=='conflicting_source_hashes':manifest['source_hashes']={'model.py':'f'*64}
    elif mutation=='unbound_file':(source/'unexpected.txt').write_text('unbound')
    elif mutation=='altered_snapshot':(source/'source/model.py').write_text('changed source')
    elif mutation=='current_source_mismatch':
        current=tmp_path/'current';shutil.copytree(source/'source',current)
        (current/'model.py').write_text('different current implementation')
        monkeypatch.setattr(adapter,'CURRENT_SOURCES',current)
    _write_json(source/'manifest.json',manifest)
    with pytest.raises((ValueError,FileNotFoundError)):adapter.export_calibration(source,out)
    assert not out.exists()


def test_export_never_overwrites_existing_output(fresh_fixture):
    out=fresh_fixture['out'];out.mkdir();(out/'keep.txt').write_text('keep')
    with pytest.raises(FileExistsError):adapter.export_calibration(fresh_fixture['source'],out)
    assert (out/'keep.txt').read_text()=='keep'


def test_export_rejects_nested_destination_and_symlink_evidence(fresh_fixture,tmp_path):
    source=fresh_fixture['source']
    with pytest.raises(ValueError,match='outside'):adapter.export_calibration(source,source/'nested')
    extra=tmp_path/'external.txt';extra.write_text('external')
    (source/'unexpected_link').symlink_to(extra)
    with pytest.raises(ValueError,match='symbolic'):adapter.export_calibration(source,fresh_fixture['out'])


def test_legacy_gate_accepts_baseline_schema_but_still_requires_deficit(fresh_fixture,tmp_path):
    out=fresh_fixture['out'];adapter.export_calibration(fresh_fixture['source'],out)
    fixture=fresh_fixture['legacy'];config=json.loads(fixture['template'].read_text())
    config['development_gate_path']=str(tmp_path/'baseline_only_gate.json')
    splits={'test':[],'neighbor':[],'screen':[]};split_hash=hashlib.sha256(b'fixture split only').hexdigest()
    gate={'scientific_config_sha256':scientific_config_hash(config),'source_hashes':scientific_source_hashes(),
          'split_sha256':split_hash,'baseline_manifest':{'path':str(out/'manifest.json'),'sha256':_sha(out/'manifest.json')},
          'deficit_manifests':[]}
    _write_json(config['development_gate_path'],gate)
    with pytest.raises(ValueError,match='Repeated real-training deficit evidence is missing'):
        verify_research_evidence(config,split_hash,splits)


def test_legacy_preparation_integration_uses_constructed_software_fixture_only(fresh_fixture):
    out=fresh_fixture['out'];adapter.export_calibration(fresh_fixture['source'],out)
    fixture=dict(fresh_fixture['legacy']);fixture['baseline_manifest']=out/'manifest.json'
    decision=prior_tests.prepare.prepare_research(**fixture)
    # This readiness is a test of fixture metadata, never an experimental finding.
    assert decision['status']=='ready' and decision['research_executed'] is False
    prepared=fixture['out_dir'];config=json.loads((prepared/'config.json').read_text())
    result=verify_research_evidence(config,_sha(prepared/'splits.json'),json.loads((prepared/'splits.json').read_text()))
    assert result['gate']=='passed' and result['baseline']['responses']==128
    assert json.loads((prepared/'evidence/baseline/manifest.json').read_text())['test_fixture'] is True
