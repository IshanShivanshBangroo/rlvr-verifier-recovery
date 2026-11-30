#!/usr/bin/env python3
"""Export audited fresh calibration into the legacy baseline-evidence schema.

This command performs no model inference or training. Raw evidence and the
original manifest are copied unchanged. The new manifest explicitly records
its derivation and the limited schema mappings used by existing preparation.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parent
sys.path.insert(0, str(HERE))
from audit_qualification import audit as audit_fresh
from audit_scoring_independent import audit_run as audit_legacy

CURRENT_SOURCES = REPOSITORY / 'src' / 'rlvr_recovery'
REQUIRED_SOURCES = ('model.py', 'evaluator.py', 'data.py', 'training.py')
RESERVED = {'original_manifest.json', 'manifest.json', 'fresh_independent_audit.json',
            'derived_independent_audit.json', 'export_receipt.json',
            'export_calibration_evidence_source.py'}


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda:stream.read(1024*1024),b''):
            digest.update(part)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')


def checked_name(value):
    if not isinstance(value,str):
        raise ValueError('Evidence paths must be strings')
    path=Path(value)
    if path.is_absolute() or '..' in path.parts or str(path)!=value or value in ('','.'):
        raise ValueError('Evidence path must be a normalized relative path')
    return path


def validate_source(source):
    source=Path(source).resolve()
    if not source.is_dir():raise ValueError('Calibration input directory is missing')
    paths=list(source.rglob('*'))
    if any(path.is_symlink() for path in paths):
        raise ValueError('Calibration evidence cannot contain symbolic links')
    manifest_path=source/'manifest.json'
    manifest=json.loads(manifest_path.read_text())
    if manifest.get('stage')!='fresh_development_qualification':
        raise ValueError('Unsupported calibration stage; expected fresh_development_qualification')
    if manifest.get('status')!='completed':
        raise ValueError('Calibration must be completed before export')
    if (type(manifest.get('new_policy_updates')) is not int or manifest['new_policy_updates']!=0
        or manifest.get('counterfactual_rewards_only') is not True):
        raise ValueError('Export is restricted to calibration without policy updates')
    files=manifest.get('files');sources=manifest.get('source_sha256')
    if not isinstance(files,dict) or not {'responses.jsonl','tasks.json'}<=set(files):
        raise ValueError('Manifest must bind responses.jsonl and tasks.json')
    if not isinstance(sources,dict) or not set(REQUIRED_SOURCES)<=set(sources):
        raise ValueError('Manifest is missing required scientific source hashes')
    if 'source_hashes' in manifest and manifest['source_hashes']!=sources:
        raise ValueError('Existing legacy source-hash field conflicts with original source hashes')
    if 'derived_evidence' in manifest:
        raise ValueError('The input must be original fresh calibration, not another derived export')
    model=manifest.get('model',{})
    if (not isinstance(model,dict) or not isinstance(model.get('model_id'),str) or not model['model_id']
        or not isinstance(model.get('revision'),str) or re.fullmatch(r'[0-9a-f]{40}',model['revision']) is None):
        raise ValueError('Calibration must retain its model identifier and immutable revision')
    expected_decoding={'do_sample':True,'temperature':1.0,'top_p':1.0,'top_k':0,'repetition_penalty':1.0,'num_beams':1}
    if manifest.get('decoding')!=expected_decoding:
        raise ValueError('Calibration decoding does not match the supported training distribution')
    bound={}
    for name,digest in files.items():
        path=checked_name(name)
        if len(path.parts)!=1 or name in RESERVED:
            raise ValueError('Original evidence filename conflicts with export metadata')
        bound[name]=digest
    for name,digest in sources.items():
        path=checked_name(name)
        if len(path.parts)!=1:
            raise ValueError('Source snapshot names must be plain filenames')
        bound[str(Path('source')/name)]=digest
    for name,digest in bound.items():
        if not isinstance(digest,str) or re.fullmatch(r'[0-9a-f]{64}',digest) is None:
            raise ValueError('Evidence hash must be a complete SHA-256')
        path=source/name
        if not path.is_file() or sha(path)!=digest:
            raise ValueError(f'Missing or altered bound evidence: {name}')
    observed={str(p.relative_to(source)) for p in paths if p.is_file()}
    if observed!=set(bound)|{'manifest.json'}:
        raise ValueError('Calibration contains missing or unbound files')
    if manifest.get('tasks_sha256')!=files['tasks.json']:
        raise ValueError('Task hash fields disagree')
    for name in REQUIRED_SOURCES:
        if sha(CURRENT_SOURCES/name)!=sources[name]:
            raise ValueError(f'Current scientific source differs from calibration: {name}')
    config=manifest.get('config',{})
    if config.get('style') not in ('fewshot','zero_shot'):
        raise ValueError('Unsupported or missing calibrated prompt style')
    for key in ('n','samples','max_new_tokens'):
        if type(config.get(key)) is not int or config[key]<=0:
            raise ValueError(f'Invalid calibration configuration: {key}')
    if 'styles' in config and config['styles']!=[config['style']]:
        raise ValueError('Existing plural prompt-style field conflicts with the original style')
    rows=[json.loads(line) for line in (source/'responses.jsonl').read_text().splitlines() if line.strip()]
    if any(row.get('style')!=config['style'] or row.get('split')!='dev' for row in rows):
        raise ValueError('Every response must retain the declared style and development split')
    audit=audit_fresh(source)
    if audit.get('passed') is not True:
        raise ValueError('Independent fresh-calibration audit failed')
    bound['manifest.json']=sha(manifest_path)
    return manifest,bound,audit


def export_calibration(source, out):
    """Create new derived evidence; original files are never modified."""
    source=Path(source).resolve();out=Path(out).absolute()
    if out.exists() or out.is_symlink():raise FileExistsError(f'Output already exists: {out}')
    out=out.resolve()
    if source==out or source in out.parents:
        raise ValueError('Export directory must be outside the original calibration')
    manifest,original_hashes,fresh_audit=validate_source(source)
    original_config=deepcopy(manifest['config'])
    derived=deepcopy(manifest)
    derived.update(stage='development_calibration',source_hashes=deepcopy(manifest['source_sha256']))
    derived['config']['styles']=[original_config['style']]
    derived['derived_evidence']={
        'kind':'schema_compatibility_export','model_calls_performed':0,'policy_updates_performed':0,
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'original_stage':manifest['stage'],'source_manifest_path':'original_manifest.json',
        'source_manifest_sha256':original_hashes['manifest.json'],
        'original_configuration':original_config,
        'schema_mappings':{
            'stage':'fresh_development_qualification -> development_calibration',
            'source_hashes':'Copied from source_sha256; original field retained',
            'config.styles':'One-element list from config.style; original field retained'},
        'raw_evidence_changed':False,
        'fresh_independent_audit':'fresh_independent_audit.json',
        'derived_independent_audit':'derived_independent_audit.json',
        'export_script_sha256':sha(Path(__file__)),
        'limits':'Schema compatibility only. No training deficit or research eligibility is established by this export.'}
    # Audit a private staging copy before exposing a completed output manifest.
    with tempfile.TemporaryDirectory(prefix='rlvr-calibration-export-') as temporary:
        stage=Path(temporary)
        for name,digest in original_hashes.items():
            target=stage/('original_manifest.json' if name=='manifest.json' else name)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source/name,target)
            if sha(target)!=digest:raise ValueError(f'Evidence changed while copying: {name}')
        write_json(stage/'fresh_independent_audit.json',fresh_audit)
        shutil.copyfile(__file__,stage/'export_calibration_evidence_source.py')
        write_json(stage/'manifest.json',derived)
        legacy_audit=audit_legacy(stage)
        if legacy_audit.get('status')!='passed':
            raise ValueError('Independent legacy-schema audit failed')
        write_json(stage/'derived_independent_audit.json',legacy_audit)
        if any(sha(source/name)!=digest for name,digest in original_hashes.items()):
            raise ValueError('Original evidence changed during export')
        receipt={'status':'completed','derived_evidence':True,'model_calls_performed':0,
                 'original_file_sha256':original_hashes,
                 'copied_original_paths':{name:'original_manifest.json' if name=='manifest.json' else name
                                          for name in original_hashes},
                 'files':{str(p.relative_to(stage)):sha(p) for p in stage.rglob('*') if p.is_file()},
                 'raw_response_bytes_unchanged':sha(stage/'responses.jsonl')==original_hashes['responses.jsonl'],
                 'research_eligibility_established':False}
        write_json(stage/'export_receipt.json',receipt)
        out.mkdir(parents=True,exist_ok=False)
        for path in stage.rglob('*'):
            if not path.is_file() or path==stage/'manifest.json':continue
            target=out/path.relative_to(stage);target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target)
            if sha(path)!=sha(target):raise ValueError('Final evidence copy differs from audited staging copy')
        # A partial copy has no completed manifest and cannot pass the legacy gate.
        shutil.copyfile(stage/'manifest.json',out/'manifest.pending.json')
        if sha(out/'manifest.pending.json')!=sha(stage/'manifest.json'):
            raise ValueError('Final manifest copy differs from audited staging copy')
        (out/'manifest.pending.json').replace(out/'manifest.json')
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    receipt=export_calibration(args.source,args.out)
    print(json.dumps({'status':receipt['status'],'manifest':str(args.out/'manifest.json'),
                      'model_calls_performed':0,'research_eligibility_established':False},indent=2))


if __name__=='__main__':main()
