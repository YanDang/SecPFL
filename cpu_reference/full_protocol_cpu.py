"""Run the complete CPU simulator on adapter-shaped synthetic inputs. No model or GPU."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import time, torch, sys, json, statistics as st, random
from secagg_protocol import SecPFLCryptoOrchestrator
from capfl_dynamic_sparsification import partition_shared_and_local_updates,ErrorCompensationBuffer
torch.set_num_threads(1)
def trial(seed,layers,width,h,dense,drops):
    n=5
    torch.manual_seed(seed)
    ids=list(range(n))
    sizes={i: i+1 for i in ids}
    updates={}
    ranks={}
    for i in ids:
        x={}
        active={}
        for l in range(layers):
            subset=set(range(32)) if dense else set(range(h//2))|set(random.Random(seed*10000+100*l+i).sample(range(h//2,32),h-h//2))
            for kind,out in [('q',width),('v',1024)]:
                slot=f"layers.{l}.{kind}_proj"
                active[slot]=subset
                a=torch.randn(32,width)*.01
                b=torch.randn(out,32)*.01
                omitted=sorted(set(range(32))-subset)
                a[omitted,:]=0.
                b[:,omitted]=0.
                x[slot+'.lora_A.weight']=a
                x[slot+'.lora_B.weight']=b
        ctrl={'rff_projector.omega':(2*layers,128),'rff_projector.b':(128,)}
        for j,k in enumerate([256,256,64*layers]):
            ctrl[f'strategy_mlp.{j}.weight']=(k,256)
            ctrl[f'strategy_mlp.{j}.bias']=(k,)
        assert sum(torch.Size(s).numel() for s in ctrl.values())==(599424 if layers==28 else 666240)
        x.update({k:torch.randn(*s)*.001 for k,s in ctrl.items()})
        x.update({k:torch.rand(layers,32)+.5 for k in ['prior.alpha','prior.beta']})
        updates[i]=x
        ranks[i]=active
    sec=SecPFLCryptoOrchestrator(3,4,2)
    start=time.perf_counter()
    info=sec.discover_shared_ranks_and_graphs(ranks,seed)
    buffers=[ErrorCompensationBuffer() for _ in ids]
    inputs={i:partition_shared_and_local_updates(updates[i],info['shared_ranks_by_slot'],buffers[i])[0] for i in ids}
    ag,stats=sec.mask_and_aggregate_round(seed,inputs,sizes,None,info,ids[drops:],colluders=0,check_integer_sum=True)
    elapsed=time.perf_counter()-start
    assert all(torch.isfinite(v).all() for v in ag.values())
    return dict(layers=layers,h=32 if dense else h,drops=drops,seed=seed,slots=stats['num_shared_rank_slots'],
                elapsed=elapsed,up=stats['uplink_mib_per_selected'],down=stats['downlink_mib_per_selected'],
                max_integer_residual=0)
if __name__=='__main__':
    for s in (41,42,43):
        for shape in [(28,3072,10),(32,4096,14)]:
            for dense,drops in [(False,0),(False,1),(True,0)]:
                print(json.dumps(trial(s,*shape,dense,drops)),flush=True)
