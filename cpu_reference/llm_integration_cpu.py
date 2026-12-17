"""CPU-only integration smoke test. Not a benchmark or a replacement for the model runs."""
import os, sys
from pathlib import Path

# Keep the reference protocol first, then resolve shared model helpers in src/.
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.update(CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
import torch, json, gc, contextlib
from datasets import Dataset
from transformers import AutoTokenizer,AutoConfig,DataCollatorForSeq2Seq
from main import DatasetTemplate,MODEL_ALIASES,_load_benchmark_dataset,extract_adapter_state_dict,set_all_seeds
from capfl_integrated_model import LlamaWithCAFLHead
from capfl_client_training import CAFLClient
from capfl_server_aggregation import CAFLServer
from capfl_dynamic_sparsification import partition_shared_and_local_updates
from secagg_protocol import SecPFLCryptoOrchestrator
from round_audit import warm_aggregate,matched_cross_error
torch.set_num_threads(8)
class Checked(SecPFLCryptoOrchestrator):
    def mask_and_aggregate_round(self,*args,**kwargs):
        return super().mask_and_aggregate_round(*args,check_integer_sum=True,**kwargs)
def first_five(key):
    # For the original offline Arrow layout, select a file explicitly.
    var = "SECPFL_" + key.upper() + "_TRAIN_ARROW"
    path = os.environ.get(var)
    if path:
        return Dataset.from_file(path).select(range(5))
    return _load_benchmark_dataset(key)["train"].select(range(5))


def run(alias):
    set_all_seeds(42)
    path=MODEL_ALIASES[alias]
    cfg=AutoConfig.from_pretrained(path)
    tok=AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    tok.padding_side='right'
    data=[]
    for k in ['obqa','csqa']:
        ds=first_five(k)
        v=DatasetTemplate(ds,tok,512,k).preprocess_function(ds[:])
        data.append([{key:v[key][i] for key in ['input_ids','labels','attention_mask']} for i in range(5)])
    clients=[CAFLClient(i,[d[i] for d in data],DataCollatorForSeq2Seq(tok,padding=True),device='cpu') for i in range(5)]
    n=cfg.num_hidden_layers
    net=LlamaWithCAFLHead(path,cfg.hidden_size,n,32,dtype=torch.float32,device='cpu')
    net.base_model.config.use_cache=False
    server=CAFLServer(net,n,32,device='cpu')
    sec=Checked(3,4,2)
    state=extract_adapter_state_dict(net)
    lr,ratio,prox=(5e-5,.3125,.001) if alias=='llama3b' else (1e-5,.4375,.005)
    a,b=server.get_global_prior()
    warmed=[]
    for c in clients:
        net.load_state_dict(state,strict=False)
        net.zero_grad(set_to_none=True)
        warmed.append(c.pretrain_strategy_generator(net,a,b,batch_size=2,learning_rate=lr))
    p,_=warm_aggregate(sec,*[list(t) for t in list(zip(*warmed))[:3]],[2]*5,1)
    server.aggregate_variational_parameters([p.pop('prior.alpha')],[p.pop('prior.beta')],[1],momentum=0.)
    net.load_state_dict(p,strict=False)
    weights={i:2 for i in range(5)}
    for t in range(2):
        state=extract_adapter_state_dict(net)
        a,b=server.get_global_prior()
        inputs,ranks={},{}
        for i,c in enumerate(clients):
            net.zero_grad(set_to_none=True)
            updates,(aa,bb),ranks[i]=c.train_local(net,state,a,b,batch_size=2,learning_rate=lr,
                alpha_s=2e-4*(t+1)/5,alpha_p=5e-4,alpha_f=prox,base_ratio=ratio,quiet=True)
            inputs[i]={**updates,'prior.alpha':aa,'prior.beta':bb}
        net.load_state_dict(state,strict=False)
        info=sec.discover_shared_ranks_and_graphs(ranks,t)
        for i,c in enumerate(clients):
            inputs[i],_=partition_shared_and_local_updates(inputs[i],info['shared_ranks_by_slot'],c.error_buffer)
        err=matched_cross_error(state,inputs,weights,info,list(weights))
        agg,meta=sec.mask_and_aggregate_round(t,inputs,weights,None,info,colluders=1)
        assert all(torch.isfinite(z).all() for z in agg.values())
        server.aggregate_variational_parameters([agg.pop('prior.alpha')],[agg.pop('prior.beta')],[1])
        server.apply_aggregated_deltas(agg)
        assert any(z.abs().max().item()>0 for k,z in agg.items() if 'lora_B' in k)
        print(json.dumps(dict(alias=alias,round=t+1,eligible=meta['num_shared_rank_slots'],
              skipped=meta['skipped_slots'],up=meta['uplink_mib_per_selected'],down=meta['downlink_mib_per_selected'],
              discrepancy=err,integer_residual=0)),file=sys.__stdout__,flush=True)
        del inputs,agg
if __name__=='__main__':
    for alias in ['llama3b','mistral7b']:
        with contextlib.redirect_stdout(sys.stderr):run(alias)
        gc.collect()
