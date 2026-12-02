"""Independent software-only collector transaction test, never research data."""
import copy
import importlib.util
import json
import re
import sys
import tempfile
import types
import unittest
from collections import Counter
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('collector_review',ROOT/'studies/retained_training_extension_20261202/collect_histories.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
spec=importlib.util.spec_from_file_location('evaluator_review',ROOT/'src/rlvr_recovery/evaluator.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)

class Model:
    def __init__(self):self.value=0
    def parameters(self):return [types.SimpleNamespace(requires_grad=True)]
class Optimizer:
    def __init__(self,*args,**kwargs):self.value=0
class Scheduler:
    def __init__(self,*args,**kwargs):self.value=0

rng={'seed':0}
injected={'armed':True,'prior_hash':None,'prior_path':None}
def seed(value):rng['seed']=value
def save(path,model,opt,scheduler,data_cursor,optimizer_step,**kwargs):
    path=Path(path)
    c.write(path,{'SOFTWARE_FIXTURE':True,'model':model.value,'optimizer':opt.value,'scheduler':scheduler.value,
                 'data_cursor':data_cursor,'optimizer_step':optimizer_step,'rng':rng,'extra':kwargs.get('extra')})
    if injected['armed'] and path.parent.name=='prefix' and kwargs.get('extra',{}).get('round')==5 and path.name.startswith('resume_'):
        committed=c.read(path.parent.parent/'resume.json')['checkpoint']
        injected.update(armed=False,prior_path=path.parent.parent/committed['path'],prior_hash=committed['sha256'])
        raise RuntimeError('SOFTWARE_FIXTURE interrupted between checkpoint save and pointer commit')
    return {'path':str(path),'sha256':c.sha(path),'bytes':path.stat().st_size}
def load(path,model,opt,scheduler,expected_sha256):
    assert c.sha(path)==expected_sha256
    state=c.read(path);model.value=state['model'];opt.value=state['optimizer'];scheduler.value=state['scheduler'];rng.update(state['rng'])
    return state
def generate(model,tok,prompts,group_size,**kwargs):
    rows=[]
    for i,prompt in enumerate(prompts):
        nums=re.findall(r'\d+\.\d+',prompt);gold=Decimal(nums[0])+Decimal(nums[1])
        for j in range(group_size):
            answer=gold+(Decimal('.01') if group_size>1 and j%2 else 0)
            rows.append({'prompt_index':i,'sample_index':j,'text':f'#### {answer}',
                         'input_ids':[1,2],'response_ids':[3],'response_mask':[1],
                         'generated_tokens':1,'truncated':False,'finish_reason':'eos'})
    return rows
def update(model,samples,rewards,opt,scheduler,**kwargs):
    model.value+=1;opt.value+=1;scheduler.value+=1
    return {'optimizer_updated':True,'software_fixture_only':True}
def runtime(prepared,initialization_seed):
    seed(initialization_seed);return Model(),None,Optimizer(),Scheduler(),{'software_fixture_only':True}
training=types.ModuleType('rlvr_recovery.training')
for name,fn in {'save_checkpoint':save,'load_checkpoint':load,'generate_rollouts':generate,'update_from_rollouts':update,
                '_rng_state':lambda:copy.deepcopy(rng),'_restore_rng':lambda state:rng.update(state)}.items():setattr(training,name,fn)
modelmod=types.ModuleType('rlvr_recovery.model');modelmod.format_prompt=lambda tok,prompt:prompt;modelmod.seed_everything=seed
torch=types.ModuleType('torch');torch.optim=types.SimpleNamespace(AdamW=Optimizer,lr_scheduler=types.SimpleNamespace(LambdaLR=Scheduler));torch.cuda=types.SimpleNamespace(empty_cache=lambda:None)
mods={'torch':torch,'rlvr_recovery':types.ModuleType('rlvr_recovery'),'rlvr_recovery.training':training,'rlvr_recovery.model':modelmod,'rlvr_recovery.evaluator':e}
class CollectorStateMachineTests(unittest.TestCase):
    def test_crash_resume_preserves_checkpoint_and_exact_coverage(self):
        injected.update(armed=True,prior_hash=None,prior_path=None)
        with tempfile.TemporaryDirectory(prefix='collector_software_review_') as temp:
            temp=Path(temp);prepared=temp/'prepared';prepared.mkdir();out=temp/'run';backup=temp/'backup';backup.mkdir()
            row={'history_id':'software_fixture_only','root_lineage_id':'software_fixture_root','split':'development',
                 'initialization_seed':1000001,'fault':'relative_underestimate_10pct','exposure_rounds':30}
            normalized=list(c.history_rows([row]))[0]
            c.write(prepared/'registry.json',[row]);c.write(prepared/'FREEZE.json',{'SOFTWARE_FIXTURE':True})
            c.write(prepared/'questions.json',c.make_questions(set()))
            c.write(prepared/'schedules.json',{row['history_id']:{stage:c.schedule(normalized,stage,n,domain) for stage,n,source,mode,domain in c.stages(normalized)}})
            c.write(temp/'qualification.json',{'status':'passed','freeze_sha256':c.sha(prepared/'FREEZE.json'),
                    'fresh_study_calls':0,'actual_update':True,'restore_verified':True,'runtime':{'software_fixture_only':True}})
            backup_count=[]
            def check_backup(root,target,freeze_digest):
                state=c.read(Path(root)/'resume.json');cp=state['checkpoint'];assert c.sha(Path(root)/cp['path'])==cp['sha256'];backup_count.append(state['sequence'])
            with patch.dict(sys.modules,mods),patch.object(c,'check',return_value={}),patch.object(c,'load_runtime',runtime),patch.object(c,'backup',check_backup):
                try:c.run(prepared,out,temp/'qualification.json',backup)
                except RuntimeError as exc:assert 'SOFTWARE_FIXTURE interrupted' in str(exc)
                else:raise AssertionError('Crash injection did not execute')
                assert c.sha(injected['prior_path'])==injected['prior_hash'],'A failed transaction overwrote committed state'
                result=c.run(prepared,out,temp/'qualification.json',backup)
                assert result['status']=='phase_complete_pending_audit'
                hd=out/row['history_id'];state=c.read(hd/'resume.json')
                assert state['completed_stages']==[s[0] for s in c.stages(normalized)]
                for filename,multiplier,expected_rounds in [('training_metrics.jsonl',1,185),('rollouts.jsonl',64,185)]:
                    rows=[json.loads(line) for line in (hd/filename).read_text().splitlines()]
                    assert len(rows)==multiplier*expected_rounds,(filename,len(rows))
                    counts=Counter((r['stage'],r['round']) for r in rows)
                    assert counts==Counter({(s,t):multiplier for s,n,*rest in c.stages(normalized) for t in range(1,n+1)})
                endpoints=[json.loads(line) for line in (hd/'endpoint.jsonl').read_text().splitlines()]
                assert Counter((r['stage'],r['round']) for r in endpoints)==Counter({(s,t):1024 for s in c.ARMS for t in [0,10,20,30]})
                assert len((hd/'diagnostic.jsonl').read_text().splitlines())==512
                assert c.read(hd/'features.json')['source_checkpoint_sha256']==c.sha(hd/'fault_source/final.pt')
                assert list((hd/'interrupted_tails').iterdir()),'Uncommitted log tails were not retained'
                for s in c.ARMS:
                    for t in [0,10,20,30]:
                        cp=hd/s/f'round_{t:06d}.pt';assert c.sha(cp)==c.read(cp.with_suffix('.json'))['sha256']
                repeat=c.run(prepared,out,temp/'qualification.json',backup)
                assert repeat['status']=='phase_complete_pending_audit'
                assert len((hd/'training_metrics.jsonl').read_text().splitlines())==185
                import audit_predictor_collection as independent
                pools=c.read(prepared/'questions.json');schedules=c.read(prepared/'schedules.json')
                audited=independent.audit_training(hd,row,pools,schedules[row['history_id']],independent.SOURCE_STAGES+independent.ARMS)
                assert len(audited['scored_training_records_sha256'])==64
                independent.audit_evaluations(independent.jsonlines(hd/'endpoint.jsonl'),pools['endpoint'],row,
                    {(arm,t) for arm in c.ARMS for t in (0,10,20,30)})
                independent.audit_evaluations(independent.jsonlines(hd/'diagnostic.jsonl'),pools['diagnostic'],row,
                    {('prefix',5),('fault_source',30)})

if __name__=='__main__':unittest.main()
