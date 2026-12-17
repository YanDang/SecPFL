"""Static-rank control for the closed-loop integration test."""
from training_check_cpu import *
from capfl_dynamic_sparsification import canonical_lora_slot
def fixed(seed,rank):
    torch.manual_seed(seed)
    net=Small()
    w=net.head.lora_A.weight[:rank].detach().clone()
    net.head.lora_A=nn.Linear(64,rank,bias=False)
    net.head.lora_A.weight.data.copy_(w)
    net.head.lora_B=nn.Linear(rank,10,bias=False)
    net.head.lora_B.weight.data.zero_()
    net=net.head
    groups=np.array_split(np.random.default_rng(seed).permutation(train),5)
    weights=dict(enumerate(map(len,groups)))
    sec=Checked(3,4,2)
    def forward(net,z):return net.lora_B(net.lora_A(z))
    for t in range(12):
        orig=net.state_dict()
        ranks,inputs={},{}
        for i,ix in enumerate(groups):
            m=copy.deepcopy(net)
            optim=torch.optim.AdamW(m.parameters(),lr=.01)
            for batch in np.array_split(np.random.default_rng(seed*100+t).permutation(ix),5):
                optim.zero_grad()
                logit=forward(m,x[batch])
                prox=sum((p-orig[name]).square().sum() for name,p in m.named_parameters())
                loss=nn.functional.cross_entropy(logit,y[batch])+.0005*prox
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                optim.step()
            inputs[i]={'head.'+k:v-orig[k] for k,v in m.state_dict().items()}
            ranks[i]={'head':set(range(rank))}
        info=sec.discover_shared_ranks_and_graphs(ranks,t)
        agg,diag=sec.mask_and_aggregate_round(t,inputs,weights,None,info,colluders=1)
        net.load_state_dict({k:orig[k]+agg['head.'+k] for k in orig})
    with torch.no_grad():
        right=int((forward(net,x[test]).argmax(1)==y[test]).sum())
    return dict(seed=seed,rank=rank,train=len(train),test=len(test),correct=right,rounds=12,integer_residual=0)
if __name__=='__main__':
    for seed in [41,42,43]:
        for rank in [4,8]:
            print(json.dumps(fixed(seed,rank)),flush=True)
