"""Small file fixtures test snapshot races; no checkpoints or models are loaded."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

PATH=Path(__file__).resolve().parents[1]/'scripts/snapshot_committed_run.py'
SPEC=importlib.util.spec_from_file_location('snapshot_committed_run',PATH)
snapshotter=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(snapshotter)


def digest(data):return hashlib.sha256(data).hexdigest()


def put_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(snapshotter.json_bytes(value))


@pytest.fixture
def committed_fixture(tmp_path):
    root=tmp_path/'live';root.mkdir();out=tmp_path/'backup'
    config={'stage':'development','seeds':[173],'clean_steps':5,'fault_steps':30,'recovery_steps':0}
    config_hash=digest(snapshotter.canonical(config).encode());put_json(root/'config.json',config)
    split_bytes=b'{"train":[],"test":[]}\n';(root/'splits.json').write_bytes(split_bytes)
    checkpoint=b'opaque committed orchestration checkpoint fixture\n'
    (root/'resume_state_0.pt').write_bytes(checkpoint)
    scientific_name='seed_173/checkpoints/pre_fault.pt';scientific=b'opaque scientific checkpoint fixture\n'
    (root/scientific_name).parent.mkdir(parents=True);(root/scientific_name).write_bytes(scientific)
    log_name='seed_173/rollouts.jsonl';prefix=b'{"sample":0}\n{"sample":1}\n'
    (root/log_name).write_bytes(prefix+b'{"uncommitted":2}\n')
    manifest={'status':'running','config_sha256':config_hash,'source_hashes':{'model.py':'a'*64},
              'split_sha256':digest(split_bytes),'elapsed_seconds':12,'completed_seeds':[]}
    index=[{'path':scientific_name,'sha256':digest(scientific),'branch':'shared_clean','external_step':5}]
    payload={'version':1,'sequence':6,'config_sha256':config_hash,'source_hashes':manifest['source_hashes'],
             'checkpoint_seed_index':0,'checkpoint':{'relative_path':'resume_state_0.pt','sha256':digest(checkpoint)},
             'logs':{log_name:{'bytes':len(prefix),'sha256':digest(prefix)}},
             'progress':{'seed_index':0,'stage':'shared_fault','next_round':5},'manifest':manifest,
             'scientific_checkpoints':{scientific_name:digest(scientific)},'checkpoint_index':index,
             'json_artifacts':{'seed_173/model.json':{'revision':'committed revision'},
                               'seed_173/checkpoints/index.json':index}}
    put_json(root/'resume.json',payload)
    # These live sidecars are intentionally newer and must never be copied.
    put_json(root/'manifest.json',{**manifest,'elapsed_seconds':9999})
    put_json(root/'seed_173/model.json',{'revision':'new live revision'})
    put_json(root/'seed_173/checkpoints/index.json',[])
    return {'root':root,'out':out,'payload':payload,'prefix':prefix,'log':log_name,
            'checkpoint':checkpoint,'scientific_name':scientific_name}


def assert_failed_snapshot(out):
    assert json.loads((out/'SNAPSHOT_FAILED.json').read_text())['status']=='failed_snapshot_do_not_resume'
    assert not (out/'resume.json').exists()
    assert not (out/'SNAPSHOT_COMPLETE.json').exists()


def test_snapshot_copies_only_committed_prefix_and_embedded_json(committed_fixture):
    f=committed_fixture;before=(f['root']/'resume.json').read_bytes()
    result=snapshotter.snapshot(f['root'],f['out'])
    assert result['captured_sequence']==6
    assert (f['out']/f['log']).read_bytes()==f['prefix']
    assert (f['out']/'resume.json').read_bytes()==before
    assert json.loads((f['out']/'manifest.json').read_text())==f['payload']['manifest']
    assert json.loads((f['out']/'seed_173/model.json').read_text())=={'revision':'committed revision'}
    assert (f['root']/f['log']).read_bytes()!=f['prefix']
    assert (f['root']/'resume.json').read_bytes()==before
    assert not (f['out']/'SNAPSHOT_INCOMPLETE').exists()
    for name,info in result['files'].items():
        assert digest((f['out']/name).read_bytes())==info['sha256']
        assert (f['out']/name).stat().st_size==info['bytes']


@pytest.mark.parametrize('mutation',['short_log','corrupt_prefix','changed_checkpoint','changed_split','changed_config'])
def test_corruption_fails_closed_and_retains_partial_copy(committed_fixture,mutation):
    f=committed_fixture
    if mutation=='short_log':(f['root']/f['log']).write_bytes(f['prefix'][:-1])
    elif mutation=='corrupt_prefix':(f['root']/f['log']).write_bytes(b'X'+f['prefix'][1:])
    elif mutation=='changed_checkpoint':(f['root']/'resume_state_0.pt').write_bytes(b'replaced before open')
    elif mutation=='changed_split':(f['root']/'splits.json').write_bytes(b'{}')
    else:put_json(f['root']/'config.json',{'changed':True})
    with pytest.raises(ValueError):snapshotter.snapshot(f['root'],f['out'])
    assert_failed_snapshot(f['out'])


def test_descriptor_can_advance_and_live_sidecars_can_change_during_copy(committed_fixture,monkeypatch):
    f=committed_fixture;original=snapshotter.copy_checked;changed=[]
    def copy(root,out,name,expected,nbytes=None,require_newline=False):
        if not changed:
            changed.append(True);new=deepcopy(f['payload']);new['sequence']=7
            new['manifest']['elapsed_seconds']=99999
            put_json(root/'resume.next.json',new);(root/'resume.next.json').replace(root/'resume.json')
            (root/'manifest.json').write_bytes(b'new live metadata is deliberately unreadable')
            (root/'seed_173/model.json').write_bytes(b'new live metadata is deliberately unreadable')
            with (root/f['log']).open('ab') as stream:stream.write(b'{"later":3}\n')
        return original(root,out,name,expected,nbytes,require_newline)
    monkeypatch.setattr(snapshotter,'copy_checked',copy)
    result=snapshotter.snapshot(f['root'],f['out'])
    assert result['captured_sequence']==6 and result['source_sequence_after_copy']==7
    assert (f['out']/f['log']).read_bytes()==f['prefix']
    assert json.loads((f['out']/'manifest.json').read_text())['elapsed_seconds']==12


def test_atomic_checkpoint_replacement_after_open_retains_captured_inode(committed_fixture,monkeypatch):
    f=committed_fixture;checkpoint=f['root']/'resume_state_0.pt';original_open=Path.open;replaced=[]
    def open_path(self,mode='r',*args,**kwargs):
        stream=original_open(self,mode,*args,**kwargs)
        if self==checkpoint and mode=='rb' and not replaced:
            replaced.append(True);temporary=checkpoint.with_suffix('.replacement')
            with original_open(temporary,'wb') as replacement:replacement.write(b'new atomic inode')
            temporary.replace(checkpoint)
        return stream
    monkeypatch.setattr(Path,'open',open_path)
    snapshotter.snapshot(f['root'],f['out'])
    assert (f['out']/'resume_state_0.pt').read_bytes()==f['checkpoint']
    assert checkpoint.read_bytes()==b'new atomic inode'


@pytest.mark.parametrize('where',['checkpoint','scientific','logs','json_artifacts'])
def test_descriptor_path_traversal_is_rejected(committed_fixture,where):
    f=committed_fixture;p=deepcopy(f['payload'])
    if where=='checkpoint':p['checkpoint']['relative_path']='../outside.pt'
    elif where=='scientific':p['scientific_checkpoints']={'../outside.pt':'a'*64}
    elif where=='logs':p['logs']={'seed_173/../../outside.jsonl':{'bytes':0,'sha256':digest(b'')}}
    else:p['json_artifacts']={'seed_173/../../outside.json':{}}
    put_json(f['root']/'resume.json',p)
    with pytest.raises(ValueError):snapshotter.snapshot(f['root'],f['out'])
    assert_failed_snapshot(f['out'])
    assert not (f['out'].parent/'outside.json').exists()


@pytest.mark.parametrize('count',[True,-1,1.5])
def test_invalid_prefix_byte_count_is_rejected(committed_fixture,count):
    f=committed_fixture;p=deepcopy(f['payload']);p['logs'][f['log']]['bytes']=count
    put_json(f['root']/'resume.json',p)
    with pytest.raises(ValueError,match='byte count'):snapshotter.snapshot(f['root'],f['out'])
    assert_failed_snapshot(f['out'])


def test_checkpoint_symlink_is_rejected(committed_fixture,tmp_path):
    f=committed_fixture;checkpoint=f['root']/'resume_state_0.pt'
    outside=tmp_path/'outside.pt';outside.write_bytes(f['checkpoint'])
    checkpoint.unlink();checkpoint.symlink_to(outside)
    with pytest.raises(ValueError,match='Symbolic link'):snapshotter.snapshot(f['root'],f['out'])
    assert_failed_snapshot(f['out'])


def test_no_overwrite_or_nested_backup(committed_fixture):
    f=committed_fixture;f['out'].mkdir();(f['out']/'keep.txt').write_text('keep')
    with pytest.raises(FileExistsError):snapshotter.snapshot(f['root'],f['out'])
    assert (f['out']/'keep.txt').read_text()=='keep'
    assert not (f['out']/'SNAPSHOT_INCOMPLETE').exists()
    with pytest.raises(ValueError,match='outside'):snapshotter.snapshot(f['root'],f['root']/'nested')
    assert not (f['root']/'nested').exists()


def test_late_receipt_failure_withdraws_published_descriptor(committed_fixture,monkeypatch):
    f=committed_fixture;original=snapshotter.write_new
    def write(path,data):
        if path.name=='SNAPSHOT_COMPLETE.json':raise OSError('fixture output failure')
        return original(path,data)
    monkeypatch.setattr(snapshotter,'write_new',write)
    with pytest.raises(OSError,match='fixture output'):snapshotter.snapshot(f['root'],f['out'])
    assert_failed_snapshot(f['out'])
    assert (f['out']/'resume.unverified.json').exists()
