"""Deterministic test inputs with independent cryptographic randomness. CPU only."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json, torch
from secagg_protocol import SecPFLCryptoOrchestrator, recover_allowed
from round_audit import matched_cross_error, warm_aggregate, latency
from capfl_dynamic_sparsification import ErrorCompensationBuffer, partition_shared_and_local_updates
torch.set_num_threads(1)


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Expected rejection")


def regression():
    from capfl_server_aggregation import CAFLServer
    model = torch.nn.Module()
    model.q = torch.nn.Module()
    model.q.lora_A = torch.nn.Linear(2, 2, bias=False)
    model.q.lora_A.weight.data.zero_()
    server = CAFLServer(model, 1, 2, device="cpu")
    name = "q.lora_A.weight"
    x = [{name:torch.tensor([[0.,2.],[0.,0.]])},{name:torch.tensor([[4.,0.],[6.,4.]])}]
    state, cost = server.aggregate_model_updates_plain(
        x, [1,1], supports=[{"q":{0}}, {"q":{0,1}}])
    assert torch.equal(state[name],torch.tensor([[2.,1.],[6.,4.]]))
    assert cost == 12/2**20
    sec = SecPFLCryptoOrchestrator(3,4,2)
    ids = range(5)
    reject(lambda: SecPFLCryptoOrchestrator(2,1,1).discover_shared_ranks_and_graphs({i:{} for i in ids},0))
    ranks = {i:{"q":{i},"v":{0} if i<3 else set()} for i in ids}
    info = sec.discover_shared_ranks_and_graphs(ranks,0)
    assert info["shared_ranks_by_slot"]=={"q":set(),"v":{0}}
    buf = ErrorCompensationBuffer()
    a,b="q.lora_A.default.weight","q.lora_B.default.weight"
    x = {a:torch.eye(5),b:torch.eye(5)}
    upload,_ = partition_shared_and_local_updates(x, info["shared_ranks_by_slot"], buf)
    assert all(not upload[k].any() and torch.equal(buf.get(k,"cpu"),x[k]) for k in x)
    reject(lambda:sec.discover_shared_ranks_and_graphs({0:{},1:{}},0))
    reject(lambda:recover_allowed({1:{}},{1},2))
    reject(lambda:sec.mask_and_aggregate_round(0,{},dict.fromkeys(ids,1),None,info,[0,1,2]))
    state = {a:torch.zeros(1,1), b:torch.zeros(1,1)}
    deltas = {i:{k:torch.tensor([[float(i+1)]]) for k in state} for i in ids}
    subset = sec.discover_shared_ranks_and_graphs({i:{"q":{0} if i<3 else set()} for i in ids},2)
    score = matched_cross_error(state,deltas,dict.fromkeys(ids,1),subset,ids)
    assert abs(score - 1/7)<1e-10
    states = [{"strategy_mlp":{"w":torch.tensor([float(i)])}} for i in ids]
    v=[torch.ones(3,4) for i in ids]
    avg,stats=warm_aggregate(sec,states,v,v,[1,2,3,4,5],1)
    assert abs(avg["strategy_mlp.w"].item()-40/15)<1e-5
    assert torch.allclose(avg["prior.alpha"],v[0],atol=1e-5)
    assert abs(latency(1,1,2,10,20)-2.6777216)<1e-9


def trial(n,d,seed):
    torch.manual_seed(seed)
    c=1 if n==10 else 2
    tau=c+d+2
    k=9 if n==10 else 14+d
    sec=SecPFLCryptoOrchestrator(tau,k,4 if n==10 else 8)
    clients=range(n)
    live=list(range(d,n))
    weights={i:1+(i*7)%23 for i in clients}
    slots=["layers.0.q_proj","layers.0.v_proj"]
    active={i:{s:({0,1} if i<tau else {0}) for s in slots} for i in clients}
    info=sec.discover_shared_ranks_and_graphs(active,seed)
    updates={}
    for i in clients:
        x={"strategy_mlp.w":torch.randn(256)*.05, "rff_projector.b":torch.randn(16)*.05,
           "prior.alpha":torch.rand(2,2), "prior.beta":torch.rand(2,2)}
        for s in slots:
            x[s+".lora_A.weight"]=torch.randn(2,32)*.05
            x[s+".lora_B.weight"]=torch.randn(24,2)*.05
            if i>=tau:
                x[s+".lora_A.weight"][1].zero_()
                x[s+".lora_B.weight"][:,1].zero_()
        updates[i]=x
    result,stats=sec.mask_and_aggregate_round(seed,updates,weights,None,info,live,c,True)
    err=0
    for name,y in result.items():
        for r in (range(2) if "lora_" in name else [None]):
            def take(x):
                return x if r is None else (x[r] if "lora_A" in name else x[:,r])
            members=list(range(tau)) if r==1 else list(clients)
            survivors=sorted(set(live).intersection(members))
            w=sum(weights[i] for i in survivors)
            target=sum(weights[i]*take(updates[i][name]).double() for i in survivors)/w
            e=(take(y).double()-target).abs().max().item()
            bound=len(survivors)*sum(weights[i] for i in members)/(2*sec.scale*w)
            assert e <= bound+2e-7
            err=max(err,e)
    assert abs(stats["total_comm_mb_per_client"]-stats["uplink_mib_per_selected"]) < 1e-12
    assert stats["uplink_mib_per_selected"]!=stats["downlink_mib_per_selected"]
    return {"N":n,"d":d,"seed":seed,"tau":tau,"c":c,"k":k,"t_rec":sec.t_rec,
            "coordinates":sum(x.numel() for x in result.values()),"integer_residual":0,"max_float_error":err}


if __name__=="__main__":
    regression()
    runs=[trial(n,n*p//100,s) for n in (10,50) for p in (0,10,20,30) for s in range(41,46)]
    print(json.dumps(runs,indent=2))
