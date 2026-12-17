"""Run two archived aggregation interfaces on identical non-fallback inputs.
This is not a replay of LLM checkpoints. No GPU or network is involved."""
import os, json, hashlib, importlib.util
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
import secagg_protocol as new

# Compare the simulator checked into this repository, without importing it
# under the reference module name. Account for Git CRLF checkouts.
legacy = Path(__file__).resolve().parents[1] / "src" / "secagg_protocol.py"
digest = hashlib.sha256(legacy.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
if digest != "57362647b5507ee874e46b6f29a72a2ccebf89cf22e4655b3eb88222995f9a9b":
    raise RuntimeError("The training simulator differs from the archived comparison version")
spec = importlib.util.spec_from_file_location("legacy_protocol", legacy)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
torch.set_num_threads(1)
def trial(seed,drop,clients):
    torch.manual_seed(seed)
    sizes={i:1+i for i in range(clients)}
    live=list(range(drop,clients))
    ranks,x={},{}
    tau=3 if clients==5 else 5
    for i in sizes:
        chosen={0,1}
        if i<tau:chosen.add(2)
        if i>=clients-tau:chosen.add(3)
        if i==0:chosen.add(4)
        ranks[i]={'layers.0.q_proj':chosen}
        x[i]={'layers.0.q_proj.lora_A.weight':torch.randn(8,128)*.01,
              'layers.0.q_proj.lora_B.weight':torch.randn(96,8)*.01,
              'strategy_mlp.w':torch.randn(512)*.01}
    def run(mod):
        obj=mod.SecPFLCryptoOrchestrator(tau,clients-1,2)
        info=obj.discover_shared_ranks_and_graphs(ranks,seed)
        assert info['fallback_slots']==0 and info['shared_ranks_by_slot']['layers.0.q_proj']=={0,1,2,3}
        identities={i:mod.ClientCryptoIdentity(i) for i in sizes}
        z,_=obj.mask_and_aggregate_round(seed,x,sizes,identities,info,live)
        return z
    ref,rev=run(old),run(new)
    assert set(ref)==set(rev)
    delta=torch.cat([(ref[k]-rev[k]).flatten().abs() for k in ref])
    # The four eligible ranks and one dense controller block are evaluated.
    assert delta.max().item()<2e-5
    return dict(seed=seed,clients=clients,drops=drop,coordinates=4*(128+96)+512,
                changed=int(delta.count_nonzero()),max_error=delta.max().item())
if __name__=='__main__':
    result=[trial(seed,d,n) for n in [5,10] for d in range(2 if n==5 else 4) for seed in range(41,46)]
    if any(row["changed"] for row in result):
        raise ArithmeticError("Decoded coordinates differ between implementations")
    print(json.dumps(result, indent=2))
