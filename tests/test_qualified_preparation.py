"""Preparation guards use explicit fixtures, never claimed model evidence."""
import importlib.util
import json
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('qualified_prepare',ROOT/'scripts/prepare_qualified_research.py')
module=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(module)


def configs():
    development=json.loads((ROOT/'configs/qualification_qwen05b_p8_g8_t4.json').read_text())
    future={**development,'stage':'research','seeds':[1173,1271,1379],'recovery_steps':30,'eval_every':10,
            'branches':['clean','never_fixed','continue','rollback','random'],
            'data':{**development['data'],'seed':871031,'test_n':2048}}
    return development,future


def test_future_precision_uses_worst_case_and_rejects_small_proxy_size():
    development,future=configs()
    plan=module.validate_future_template(future,development)
    assert plan['normal_approximation_minimum']==1537
    assert plan['frozen_questions_per_task']==2048
    future['data']['test_n']=512
    with pytest.raises(ValueError,match='2048'):
        module.validate_future_template(future,development)


def test_reject_stale_template_and_reused_training_seeds():
    development,future=configs();future['prompts_per_step']=2
    with pytest.raises(ValueError,match='fixed recovery'):
        module.validate_future_template(future,development)
    development,future=configs();future['seeds'][0]=173
    with pytest.raises(ValueError,match='overlap'):
        module.validate_future_template(future,development)


def test_failed_declared_gate_cannot_call_weaker_legacy_preparation(tmp_path,monkeypatch):
    development,future=configs();run=tmp_path/'run';run.mkdir()
    (run/'config.json').write_text(json.dumps(development))
    template=tmp_path/'template.json';template.write_text(json.dumps(future))
    monkeypatch.setattr(module.QUALIFICATION,'analyze',lambda _: {'status':'completed','all_declared_eligibility_gates_passed':False})
    def forbidden(*args,**kwargs):raise AssertionError('Legacy preparation must not be reached')
    monkeypatch.setattr(module.LEGACY,'prepare_research',forbidden)
    out=tmp_path/'out'
    result=module.prepare(template,tmp_path/'unused.json',run,tmp_path/'unused.md',out)
    assert not result['ready']
    assert 'Every declared qualification gate' in result['error']['message']
    assert not (out/'frozen').exists()
    with pytest.raises(FileExistsError):
        module.prepare(template,tmp_path/'unused.json',run,tmp_path/'unused.md',out)


def test_additional_identity_files_preserve_unordered_pairs_and_reject_unknown(tmp_path):
    path=tmp_path/'tasks.json';path.write_text(json.dumps([{'operands_cents':[101,212]},{'operands_cents':[212,101]}]))
    pairs,hashes=module.collect_pairs([path])
    assert pairs=={(101,212)} and len(hashes)==1
    path.write_text(json.dumps([{'prompt':'unknown'}]))
    with pytest.raises(ValueError,match='Cannot establish'):
        module.collect_pairs([path])


def test_full_derived_export_is_retained_and_tampering_rejected(tmp_path):
    spec=importlib.util.spec_from_file_location('adapter_fixture_helpers',ROOT/'tests/test_export_calibration_evidence.py')
    helpers=importlib.util.module_from_spec(spec);spec.loader.exec_module(helpers)
    fixture=helpers.fresh_fixture.__wrapped__(tmp_path)
    helpers.adapter.export_calibration(fixture['source'],fixture['out'])
    copied,provenance=module.snapshot_derived_baseline(fixture['out']/'manifest.json',tmp_path/'snapshot')
    assert copied.is_file()
    assert (copied.parent/'original_manifest.json').read_bytes()==(fixture['source']/'manifest.json').read_bytes()
    assert (copied.parent/'responses.jsonl').read_bytes()==(fixture['source']/'responses.jsonl').read_bytes()
    assert provenance['retained_files']>5
    (fixture['out']/'original_manifest.json').write_text('{}')
    with pytest.raises(ValueError,match='hash differs'):
        module.snapshot_derived_baseline(fixture['out']/'manifest.json',tmp_path/'tampered_snapshot')
    assert not (tmp_path/'tampered_snapshot').exists()
