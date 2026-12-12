"""Adam counter intervention with explicit preservation proofs; no import-time Torch."""
from __future__ import annotations
import copy,io
from common import require

def reset_counters(optimizer,digest):
    import torch
    before=copy.deepcopy(optimizer.state_dict())
    nonstep=lambda value:{key:{k:v for k,v in row.items() if k!='step'} for key,row in value['state'].items()}
    original={str(k):{'value':float(v['step'].item()) if torch.is_tensor(v['step']) else float(v['step']),
        'type':str(type(v['step'])),'dtype':str(v['step'].dtype) if torch.is_tensor(v['step']) else None,
        'device':str(v['step'].device) if torch.is_tensor(v['step']) else None} for k,v in before['state'].items()}
    for state in optimizer.state.values():
        require('step' in state and 'exp_avg' in state and 'exp_avg_sq' in state,'Unexpected Adam state layout')
        step=state['step']
        if torch.is_tensor(step):require(step.numel()==1,'Adam step is not scalar');step.zero_()
        else:require(type(step) in (int,float),'Unsupported Adam step type');state['step']=type(step)(0)
    after=optimizer.state_dict()
    require(digest(nonstep(before))==digest(nonstep(after)),'Counter intervention changed retained moments')
    require(digest(before['param_groups'])==digest(after['param_groups']),'Counter intervention changed optimizer flags')
    for k,row in after['state'].items():
        step=row['step'];old=original[str(k)]
        require((float(step.item()) if torch.is_tensor(step) else float(step))==0,'Counter was not zeroed')
        require(str(type(step))==old['type'] and (str(step.dtype) if torch.is_tensor(step) else None)==old['dtype'] and (str(step.device) if torch.is_tensor(step) else None)==old['device'],'Counter type/dtype/device changed')
    return {'before_nonstep_sha256':digest(nonstep(before)),'after_nonstep_sha256':digest(nonstep(after)),
            'before_param_groups_sha256':digest(before['param_groups']),'after_param_groups_sha256':digest(after['param_groups']),
            'steps_before':original,'steps_after':{str(k):0 for k in after['state']},
            'steps_after_metadata':{str(k):{**original[str(k)],'value':0.0} for k in after['state']},'state_entries_preserved':len(before['state'])==len(after['state'])}

def numerical_qualification(parent,expected_runtime):
    import torch
    from rlvr_recovery.training import update_from_rollouts
    require(torch.__version__==expected_runtime['packages']['torch'],'Torch version differs from parent')
    p=torch.nn.Parameter(torch.tensor([1.25,-.75],dtype=torch.float64));q=torch.nn.Parameter(torch.tensor([.5],dtype=torch.float64))
    optimizer=torch.optim.AdamW([p,q],lr=1e-4,weight_decay=0)
    for _ in range(3):p.grad=torch.tensor([.2,-.4],dtype=torch.float64);q.grad=torch.tensor([.1],dtype=torch.float64);optimizer.step()
    proof=reset_counters(optimizer,parent.tensor_tree_digest)
    before=copy.deepcopy(optimizer.state_dict());weights=p.detach().clone();qweight=q.detach().clone();g=torch.tensor([-.3,.6],dtype=torch.float64)
    b1,b2=optimizer.param_groups[0]['betas'];eps=optimizer.param_groups[0]['eps']
    m=b1*before['state'][0]['exp_avg']+(1-b1)*g;v=b2*before['state'][0]['exp_avg_sq']+(1-b2)*g*g
    expected=weights-1e-4*(m/(1-b1))/(torch.sqrt(v/(1-b2))+eps)
    p.grad=g;q.grad=None;optimizer.step()
    require(torch.allclose(p,expected,atol=1e-12,rtol=1e-12),'Actual counter-reset first update differs from Adam formula')
    require(torch.equal(q,qweight) and float(optimizer.state[q]['step'])==0,'grad=None parameter advanced')
    unchanged=parent.tensor_tree_digest(optimizer.state_dict());same_weights=p.detach().clone()
    rows=[{'input_ids':[1],'response_ids':[2],'prompt_index':0,'sample_index':i} for i in range(8)]
    result=update_from_rollouts(None,rows,[1.]*8,optimizer)
    require(result['optimizer_updated'] is False and parent.tensor_tree_digest(optimizer.state_dict())==unchanged and torch.equal(p,same_weights),'Zero-advantage batch changed state')
    buf=io.BytesIO();torch.save(optimizer.state_dict(),buf);buf.seek(0)
    replacement=torch.optim.AdamW([p,q],lr=1e-4,weight_decay=0);replacement.load_state_dict(torch.load(buf,weights_only=False))
    require(parent.tensor_tree_digest(replacement.state_dict())==unchanged,'Optimizer checkpoint roundtrip differs')
    return {'status':'passed','torch_version':torch.__version__,'device':'cpu','analytic_first_update':True,'grad_none_preserved':True,'zero_advantage_preserved':True,'checkpoint_roundtrip_exact':True,'reset_proof':proof}
