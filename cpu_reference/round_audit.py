"""Local evaluation helpers. Never send per-client diagnostic inputs to the relay."""
import torch
from capfl_dynamic_sparsification import canonical_lora_slot


def matched_cross_error(state, uploads, sizes, info, survivors):
    """Mean relative Frobenius error over supported modules (offline only).
    Compute ||BA||_F via small Gram matrices instead of a dense d by e product.
    """
    keys = {(canonical_lora_slot(k), "A" if "lora_A" in k else "B"):k for k in state
            if "lora_A" in k or "lora_B" in k}
    live = set(survivors)
    def norm(b,a):
        return ((b @ b.T)*(a @ a.T)).sum().clamp_min(0).sqrt().item()
    errors = []
    for slot, ranks in info["shared_ranks_by_slot"].items():
        if not ranks:
            continue
        ka, kb = keys[slot,"A"], keys[slot,"B"]
        rows, cols, ma, mb = [], [], [], []
        for r in sorted(ranks):
            ids = sorted(live.intersection(info["shared_subgroups"][slot,r]))
            if not ids:
                raise ValueError("No surviving support")
            w = torch.tensor([sizes[i] for i in ids],dtype=torch.float64)
            w = (w / w.sum())[:,None]
            a = state[ka][r].double().cpu() + torch.stack([uploads[i][ka][r].double().cpu() for i in ids])
            b = state[kb][:,r].double().cpu() + torch.stack([uploads[i][kb][:,r].double().cpu() for i in ids])
            rows.append(w*a)
            cols.append(b)
            ma.append((w*a).sum(0))
            mb.append((w*b).sum(0))
        a, b = torch.cat(rows), torch.cat(cols)
        denom = norm(b,a)
        if denom > 1e-10:
            err = norm(torch.cat([b,-torch.stack(mb)]),torch.cat([a,torch.stack(ma)]))
            errors.append(err/denom)
    return sum(errors)/len(errors) if errors else None


def warm_aggregate(crypto, states, alphas, betas, weights, colluders=0):
    """Full-cohort controller and prior aggregation, no rank support exchange."""
    messages = {}
    for i, state in enumerate(states):
        msg = {module+"."+key:v for module, params in state.items() for key,v in params.items()}
        msg.update({"prior.alpha":alphas[i], "prior.beta":betas[i]})
        messages[i] = msg
    info = crypto.discover_shared_ranks_and_graphs({i:{} for i in messages}, -1)
    return crypto.mask_and_aggregate_round(-1, messages, dict(enumerate(weights)), None,
                                            info, colluders=colluders)


def latency(local_s, up_mib, down_mib, uplink_mbps, downlink_mbps=None):
    """Steady-state per-client scenario excluding server time and waiting."""
    if downlink_mbps is None:
        downlink_mbps = uplink_mbps
    if min(uplink_mbps, downlink_mbps) <= 0 or min(local_s,up_mib,down_mib)<0:
        raise ValueError("Invalid link or payload")
    return local_s + (8*2**20/1e6)*(up_mib/uplink_mbps + down_mib/downlink_mbps)
