"""Small closed-loop CPU integration test. Fixed protocol, common split, no checkpoint selection."""
import os, sys
from pathlib import Path

# Keep the reference protocol first, then resolve shared model helpers in src/.
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "src"))
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,copy,torch
import numpy as np
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from capfl_rff_personalization import PersonalizationStrategyGenerator
from capfl_variational import VariationalLoRAEstimator, compute_smooth_l1_loss
from capfl_dynamic_sparsification import (ErrorCompensationBuffer,compute_sparse_update_with_error_feedback,
                                        partition_shared_and_local_updates)
from round_audit import warm_aggregate,matched_cross_error
from secagg_protocol import SecPFLCryptoOrchestrator
torch.set_num_threads(1)
raw,labels=load_digits(return_X_y=True)
x,y=torch.tensor(raw/16,dtype=torch.float32),torch.tensor(labels,dtype=torch.long)
train,test=train_test_split(np.arange(len(y)),test_size=.2,random_state=2026,stratify=labels)
est=VariationalLoRAEstimator(1,8,device="cpu")
class Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.head=nn.Module()
        self.head.lora_A=nn.Linear(64,8,bias=False)
        self.head.lora_B=nn.Linear(8,10,bias=False)
        nn.init.zeros_(self.head.lora_B.weight)
        self.strategy_mlp=PersonalizationStrategyGenerator(4,1,8,16,16,dropout=0.)
    def forward(self,z):
        a=self.head.lora_A(z)
        feat=torch.stack([z.mean(1),z.std(1),a.detach().mean(1),a.detach().std(1)],dim=1)
        return self.head.lora_B(a),[q.mean(0) for q in self.strategy_mlp(feat)]
class Checked(SecPFLCryptoOrchestrator):
    def mask_and_aggregate_round(self,*args,**kwargs):
        return super().mask_and_aggregate_round(*args,check_integer_sum=True,**kwargs)
def run(seed,mode):
    torch.manual_seed(seed)
    net=Small()
    groups=np.array_split(np.random.default_rng(seed).permutation(train),5)
    weights=dict(enumerate(map(len,groups)))
    buffers=[ErrorCompensationBuffer() for _ in groups]
    sec=Checked(3,4,2)
    pa,pb=torch.ones(1,8),torch.ones(1,8)
    if mode!='cold':
        states,aa,bb=[],[],[]
        for ix in groups:
            m=copy.deepcopy(net)
            optim=torch.optim.AdamW(m.strategy_mlp.parameters(),lr=.03)
            stats=[]
            for batch in np.array_split(ix,5):
                m.zero_grad()
                logits,(a,b)=m(x[batch])
                grad=torch.autograd.grad(nn.functional.cross_entropy(logits,y[batch]),m.head.lora_B.weight)[0]
                g=grad.abs().mean(0,keepdim=True)
                target=g/(g.mean()+1e-8) if g.max()>0 else torch.ones_like(g)
                loss=(a-target.clamp(.001,200)).square().mean()+(b-1).square().mean()
                loss.backward()
                optim.step()
                stats.append(torch.stack([a.detach(),b.detach()]))
            states.append({'strategy_mlp':m.strategy_mlp.state_dict()})
            aa.append(torch.stack(stats).mean(0)[0])
            bb.append(torch.stack(stats).mean(0)[1])
        pack,_=warm_aggregate(sec,states,aa,bb,list(weights.values()),colluders=1)
        net.strategy_mlp.load_state_dict({k:pack['strategy_mlp.'+k] for k in net.strategy_mlp.state_dict()})
        if mode!='controller_only':
            pa,pb=pack['prior.alpha'],pack['prior.beta']
    stats=[]
    for t in range(12):
        torch.manual_seed(10000*seed+t)
        orig=net.state_dict()
        ranks,inputs={},{}
        for i,ix in enumerate(groups):
            m=copy.deepcopy(net)
            optim=torch.optim.AdamW(m.parameters(),lr=.01)
            summary=[]
            for batch in np.array_split(np.random.default_rng(seed*100+t).permutation(ix),5):
                optim.zero_grad()
                logit,(a,b)=m(x[batch])
                penalty=compute_smooth_l1_loss([m.head.lora_B.weight],est.sample_kappa(a,b))
                prox=sum((p-orig[name]).square().sum() for name,p in m.named_parameters())
                loss=nn.functional.cross_entropy(logit,y[batch])+2e-4*penalty+5e-4*est.compute_kl_divergence(a,b,pa,pb)+.0005*prox
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                optim.step()
                summary.append(torch.stack([a.detach(),b.detach()])*len(batch))
            a,b=torch.stack(summary).sum(0)/len(ix)
            scale=torch.ones_like(a) if mode=='energy' else a/(b+1e-8)
            update,_,ranks[i]=compute_sparse_update_with_error_feedback(m,orig,scale,buffers[i],base_ratio=.5)
            inputs[i]={**update,'prior.alpha':a,'prior.beta':b}
        info=sec.discover_shared_ranks_and_graphs(ranks,t)
        for i in inputs:
            inputs[i],_=partition_shared_and_local_updates(inputs[i],info['shared_ranks_by_slot'],buffers[i])
        err=matched_cross_error(orig,inputs,weights,info,list(weights))
        agg,diag=sec.mask_and_aggregate_round(t,inputs,weights,None,info,colluders=1)
        pa=.9*pa+.1*agg.pop('prior.alpha')
        pb=.9*pb+.1*agg.pop('prior.beta')
        net.load_state_dict({k:orig[k]+v for k,v in agg.items()})
        stats.append([diag['num_shared_rank_slots'],err])
    with torch.no_grad():
        right=int((net(x[test])[0].argmax(1)==y[test]).sum())
    return dict(seed=seed,mode=mode,train=len(train),test=len(test),correct=right,rounds=stats,integer_residual=0)
if __name__=='__main__':
    for seed in [41,42,43]:
        for mode in ['cold','controller_only','energy','full']:
            print(json.dumps(run(seed,mode)),flush=True)
