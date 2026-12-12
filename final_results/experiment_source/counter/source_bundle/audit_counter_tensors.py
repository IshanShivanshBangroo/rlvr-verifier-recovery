"""Independent CPU-only inspection of trusted source and saved initial counter states.
This verifier never loads a language model or imports the intervention function.
"""
from __future__ import annotations
import argparse,copy
from pathlib import Path
from common import sha,read,atomic_json,require,SEEDS,ARMS

def inspect(run,source,out):
    import torch
    import numpy as np
    run,source,out=map(lambda p:Path(p).resolve(),(run,source,out));require(not out.exists(),'Preserve earlier tensor audit')
    frozen=read(run/'FREEZE.json');config=read(run/'study_config.json');manifest=read(run/'manifest.json')
    require(frozen['files']['source_bundle/audit_counter_tensors.py']==sha(__file__),'Executing tensor auditor differs from freeze')
    require(torch.__version__==manifest['runtime']['packages']['torch'],'Tensor-audit Torch version differs')
    inputs={str(Path(__file__).resolve()):sha(__file__)}
    def tracked(path):inputs[str(path)]=sha(path);return read(path)
    lineage=tracked(run/'source_checkpoint_identity.json');tracked(run/'FREEZE.json');tracked(run/'study_config.json');tracked(run/'manifest.json')
    def equal(a,b):
        if torch.is_tensor(a) or torch.is_tensor(b):return torch.is_tensor(a) and torch.is_tensor(b) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
        if isinstance(a,np.ndarray) or isinstance(b,np.ndarray):return isinstance(a,np.ndarray) and isinstance(b,np.ndarray) and a.dtype==b.dtype and np.array_equal(a,b)
        if isinstance(a,dict) or isinstance(b,dict):return isinstance(a,dict) and isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
        if isinstance(a,(tuple,list)) or isinstance(b,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
        return type(a)==type(b) and a==b
    results=[]
    for seed in SEEDS:
        for arm in ARMS:
            identity=f'{seed}/{arm}';item=lineage[identity];initial=tracked(run/f'seed_{seed}'/arm/'initialization.json')
            source_path=source/item['path'];counter_path=run/f'seed_{seed}'/arm/'initial_counter.pt'
            for path,digest in ((source_path,item['sha256']),(counter_path,initial['initial_checkpoint']['sha256'])):
                require(sha(path)==digest,'Trusted checkpoint identity differs');inputs[str(path)]=digest
            source_state=torch.load(source_path,map_location='cpu',weights_only=False)
            counter=torch.load(counter_path,map_location='cpu',weights_only=False)
            require(source_state['model_format']==counter['model_format']=='compact_lora' and equal(source_state['model'],counter['model']),'Counter initialization changed policy tensors or buffers')
            a=source_state['optimizer'];b=counter['optimizer']
            require(a['state'].keys()==b['state'].keys(),'Counter reset created/dropped optimizer entries')
            for index,state in a['state'].items():
                after=b['state'][index];require(state.keys()==after.keys(),'Counter reset changed optimizer state fields')
                require(all(equal(v,after[k]) for k,v in state.items() if k!='step'),'Retained optimizer moments changed')
                before_step,after_step=state['step'],after['step']
                require(type(before_step)==type(after_step),'Step scalar type changed')
                if torch.is_tensor(before_step):require(before_step.dtype==after_step.dtype and before_step.shape==after_step.shape and after_step.numel()==1 and float(after_step)==0,'Step tensor was not zeroed exactly')
                else:require(type(after_step) in (int,float) and after_step==0,'Step scalar was not zeroed')
            expected_groups=copy.deepcopy(a['param_groups'])
            for group in expected_groups:group['lr']=config['learning_rate'];group['initial_lr']=config['learning_rate']
            require(equal(expected_groups,b['param_groups']),'Adam settings/parameter ordering changed beyond common future LR')
            dummy=torch.nn.Parameter(torch.zeros(1));optimizer=torch.optim.AdamW([dummy],lr=config['learning_rate'],weight_decay=0)
            scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.0)
            require(equal(counter['scheduler'],scheduler.state_dict()),'Initial scheduler is not the common fresh constant scheduler')
            require(equal(counter['rng'],source_state['rng']),'Initial RNG differs from source-restored common repair start')
            require(counter['optimizer_step']==0 and counter['data_cursor']==0,'Initial successful-call count or future cursor is not zero')
            require(counter['extra']=={'seed':seed,'branch':arm,'phase':'immutable_initial_counter'},'Wrong initial checkpoint label')
            results.append({'seed':seed,'branch':arm,'source_sha256':item['sha256'],'initial_sha256':initial['initial_checkpoint']['sha256'],'policy_exact':True,'moments_exact':True,'counter_zero':True,'common_future_state_exact':True})
    for filename,digest in inputs.items():require(sha(filename)==digest,'Tensor input changed while audited')
    receipt={'status':'passed','error_count':0,'arms_checked':6,'runtime_torch':torch.__version__,'device':'cpu','model_calls':0,'audit_script_sha256':sha(__file__),'input_sha256':inputs,'initializations':results}
    atomic_json(out,receipt);return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('run','source-run','out'):p.add_argument('--'+key,required=True)
    a=p.parse_args();print(inspect(a.run,a.source_run,a.out))
