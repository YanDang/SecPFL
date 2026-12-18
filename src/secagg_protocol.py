"""
Exact Sparsity-Aware Secure Aggregation Protocol over Z_{2^32}
Aligned with SecPFL Revised Paper (C3.1, C3.2, C3.3, C3.4, C4.1, C4.2):
  - Threshold-shared rank partition I_{>=tau} with strict local retention of I_k^{loc}
  - Ephemeral k_deg-regular Harary masking graphs G_{t,n} and G_{t,ctrl}
  - Real ECDH (SECP256R1) + HKDF-SHA256 pairwise seeds
  - Real cryptographic AES-256-CTR domain-separated PRG over Z_{2^32}
  - Symmetric masking of both lora_A[n,:], lora_B[:,n], and controller (omega, phi)
  - (t_rec, k_deg)-Shamir Secret Sharing over Mersenne prime F_{2^127-1} for dropout recovery
  - Exact surviving-weight re-normalization (1 / W_{U,n} and 1 / W_U) per Theorem 1 Eq. (16)
"""

import hashlib
import os
import secrets
from collections import defaultdict
import numpy as np
import torch
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from capfl_dynamic_sparsification import canonical_lora_slot, parse_layer_index

MODULUS = 1 << 32
HALF_MOD = 1 << 31
FIXED_POINT_SCALE = float(1 << 18)  # 262144: resolution 3.8e-6, safe sum up to +/-8192
SHAMIR_PRIME = (1 << 127) - 1  # Mersenne prime > 2^126; holds 120-bit secrets in 1 evaluation


def quantize_mod32(tensor: torch.Tensor, scale: float = FIXED_POINT_SCALE) -> torch.Tensor:
    """Quantize float tensor to int64 in [0, 2^32 - 1]."""
    q = torch.round(tensor.detach().cpu().float() * scale).to(torch.int64)
    return torch.remainder(q, MODULUS)


def dequantize_mod32(q_tensor: torch.Tensor, scale: float = FIXED_POINT_SCALE) -> torch.Tensor:
    """Map int64 in [0, 2^32 - 1] back to signed float32."""
    q = torch.remainder(q_tensor.to(torch.int64), MODULUS)
    signed = torch.where(q >= HALF_MOD, q - MODULUS, q)
    return signed.float() / scale


def prg_mask_mod32(
    seed_bytes: bytes,
    shape: tuple,
    tag: str,
    round_idx: int,
    slot_key: str,
    rank_idx: int,
) -> torch.Tensor:
    """
    Cryptographically secure domain-separated PRG in Z_{2^32} using AES-256-CTR.
    Domain separation string binds (tag, round_idx, slot_key, rank_idx) so masks are
    never reused across A/B/ctrl, rounds, layers, or ranks.
    """
    h = hashlib.sha256()
    h.update(seed_bytes)
    h.update(b"|")
    h.update(tag.encode("utf-8"))
    h.update(b"|")
    h.update(str(round_idx).encode("utf-8"))
    h.update(b"|")
    h.update(slot_key.encode("utf-8"))
    h.update(b"|")
    h.update(str(rank_idx).encode("utf-8"))
    key = h.digest()  # 32 bytes for AES-256
    nonce = hashlib.sha256(key + b"|nonce").digest()[:16]

    numel = int(np.prod(shape))
    nbytes = numel * 4
    cipher = Cipher(algorithms.AES(key), modes.CTR(nonce), backend=default_backend())
    encryptor = cipher.encryptor()
    raw = encryptor.update(bytes(nbytes)) + encryptor.finalize()
    arr = np.frombuffer(raw, dtype=np.uint32).astype(np.int64).reshape(shape)
    return torch.from_numpy(arr.copy())


def build_harary_graph(nodes: list, k_deg: int, round_idx: int, salt_str: str) -> dict:
    """
    Construct a round-fresh k-regular Harary graph H_{eff_k, m} over `nodes`.
    Guarantees vertex connectivity eff_k = min(k_deg, m - 1).
    Returns adjacency dict: {u: sorted list of neighbor ids}.
    """
    uniq = sorted(set(nodes))
    m = len(uniq)
    adj = {u: set() for u in uniq}
    if m <= 1:
        return {u: [] for u in uniq}

    eff_k = max(1, min(int(k_deg), m - 1))

    # Deterministic round-fresh permutation
    seed_digest = hashlib.sha256(f"harary|{round_idx}|{salt_str}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(seed_digest[:8], "big"))
    perm = list(rng.permutation(uniq))

    half = eff_k // 2
    for idx, u in enumerate(perm):
        for step in range(1, half + 1):
            v1 = perm[(idx + step) % m]
            v2 = perm[(idx - step) % m]
            adj[u].add(v1)
            adj[v1].add(u)
            adj[u].add(v2)
            adj[v2].add(u)

    if eff_k % 2 == 1:
        if m % 2 == 0:
            for idx in range(m // 2):
                u = perm[idx]
                v = perm[idx + m // 2]
                adj[u].add(v)
                adj[v].add(u)
        else:
            # Standard Harary H_{odd, odd}: connect i to i + (m-1)//2 for i = 0..(m-1)//2
            span = (m - 1) // 2
            for idx in range(span + 1):
                u = perm[idx]
                v = perm[(idx + span) % m]
                if u != v:
                    adj[u].add(v)
                    adj[v].add(u)

    return {u: sorted(adj[u]) for u in uniq}


def shamir_split(secret_bytes: bytes, threshold: int, peer_ids: list) -> dict:
    """
    (threshold, len(peer_ids))-Shamir Secret Sharing over F_{SHAMIR_PRIME}.
    Encodes a 15-byte (120-bit) secret seed into shares keyed by peer_id.
    """
    assert len(secret_bytes) <= 15, "Secret must fit inside 120 bits (< 2^127 - 1)"
    n = len(peer_ids)
    t = max(1, min(int(threshold), n))
    secret_int = int.from_bytes(secret_bytes, "big")
    coeffs = [secret_int] + [secrets.randbelow(SHAMIR_PRIME) for _ in range(t - 1)]

    shares = {}
    for pid in peer_ids:
        x = int(pid) + 1  # nonzero evaluation point in F_p
        y = 0
        x_pow = 1
        for c in coeffs:
            y = (y + c * x_pow) % SHAMIR_PRIME
            x_pow = (x_pow * x) % SHAMIR_PRIME
        shares[pid] = (x, y)
    return shares


def shamir_reconstruct(shares: list, byte_len: int = 15) -> bytes:
    """Lagrange interpolation at x=0 mod SHAMIR_PRIME."""
    assert len(shares) >= 1, "Need at least 1 share to reconstruct"
    xs = [s[0] for s in shares]
    ys = [s[1] for s in shares]
    secret = 0
    k = len(shares)
    for i in range(k):
        num = 1
        den = 1
        for j in range(k):
            if i == j:
                continue
            num = (num * (-xs[j])) % SHAMIR_PRIME
            den = (den * (xs[i] - xs[j])) % SHAMIR_PRIME
        lagrange = (num * pow(den, -1, SHAMIR_PRIME)) % SHAMIR_PRIME
        secret = (secret + ys[i] * lagrange) % SHAMIR_PRIME
    return secret.to_bytes(byte_len, "big")


class ClientCryptoIdentity:
    """Holds a client's SECP256R1 ECDH keypair and derives HKDF-SHA256 pairwise seeds."""

    def __init__(self, client_id: int):
        self.client_id = int(client_id)
        self.private_key = ec.generate_private_key(curve=ec.SECP256R1(), backend=default_backend())
        self.public_key = self.private_key.public_key()
        self.public_key_bytes = self.public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        self._pairwise_cache = {}

    def get_pairwise_seed(self, peer_id: int, peer_pk_bytes: bytes) -> bytes:
        peer_id = int(peer_id)
        if peer_id not in self._pairwise_cache:
            peer_pk = serialization.load_pem_public_key(peer_pk_bytes, backend=default_backend())
            shared_secret = self.private_key.exchange(ec.ECDH(), peer_pk)
            hkdf = HKDF(
                algorithm=hashes.SHA256(),
                length=15,  # 120-bit seed fits cleanly in F_{2^127-1} for Shamir SSS
                salt=None,
                info=b"secpfl_z2_32_pairwise_seed",
                backend=default_backend(),
            )
            self._pairwise_cache[peer_id] = hkdf.derive(shared_secret)
        return self._pairwise_cache[peer_id]


def is_controller_param(name: str) -> bool:
    return ("strategy_mlp" in name) or ("rff_projector" in name) or ("variational_estimator" in name)


class SecPFLCryptoOrchestrator:
    """
    Coordinates Phases 1-3 of Algorithm 2 (SecPFL Sparsity-Aware Secure Aggregation):
      - Phase 1: Threshold-shared rank discovery I_{>=tau} + Harary graphs G_{t,n}, G_{t,ctrl}
      - Phase 2: Pre-weighted Z_{2^32} symmetric masking of A, B, ctrl + Shamir SSS shares
      - Phase 3: Dropout recovery + surviving-weight re-normalization (1/W_{U,n}, 1/W_U)
    """

    def __init__(self, tau: int = 3, k_deg: int = 4, t_rec: int = 2, scale: float = FIXED_POINT_SCALE):
        self.tau = int(tau)
        self.k_deg = int(k_deg)
        self.t_rec = int(t_rec)
        self.scale = float(scale)

    def discover_shared_ranks_and_graphs(
        self,
        active_ranks_by_client: dict,
        round_idx: int,
        global_prior_kappa: torch.Tensor = None,
        fallback_topk: int = 2,
    ):
        """
        Phase 1: Identify threshold-shared ranks I_{>=tau} and build ephemeral Harary graphs.
        If I_{>=tau} is empty for a slot (divergent active ranks, Paper C3.4), falls back to
        the top-`fallback_topk` global-prior ranks over all selected clients.
        """
        selected_clients = sorted(active_ranks_by_client.keys())
        eff_tau = min(self.tau, len(selected_clients))

        all_slots = set()
        for cid in selected_clients:
            all_slots.update(active_ranks_by_client[cid].keys())

        shared_subgroups = {}  # (slot, rank_idx) -> sorted list of client ids S_{t,n}
        shared_ranks_by_slot = defaultdict(set)
        graphs_rank = {}  # (slot, rank_idx) -> adjacency dict
        fallback_slots = 0

        for slot in sorted(all_slots):
            rank_members = defaultdict(list)
            for cid in selected_clients:
                for r in active_ranks_by_client[cid].get(slot, set()):
                    rank_members[r].append(cid)

            for r, members in sorted(rank_members.items()):
                if len(members) >= eff_tau:
                    shared_subgroups[(slot, r)] = sorted(members)
                    shared_ranks_by_slot[slot].add(r)

            # Divergent active-rank fallback (Paper C3.4)
            if len(shared_ranks_by_slot[slot]) == 0 and len(selected_clients) >= 2:
                fallback_slots += 1
                if global_prior_kappa is not None:
                    layer_idx = parse_layer_index(slot, global_prior_kappa.shape[0])
                    k_l = global_prior_kappa[layer_idx] if layer_idx >= 0 else global_prior_kappa.mean(dim=0)
                    k_num = min(fallback_topk, int(k_l.shape[0]))
                    _, top_r = torch.topk(k_l.float(), k_num)
                    chosen_ranks = sorted(top_r.cpu().tolist())
                else:
                    chosen_ranks = [0]
                for r in chosen_ranks:
                    shared_subgroups[(slot, r)] = list(selected_clients)
                    shared_ranks_by_slot[slot].add(r)

        for (slot, r), members in shared_subgroups.items():
            graphs_rank[(slot, r)] = build_harary_graph(
                members, self.k_deg, round_idx, salt_str=f"{slot}|{r}"
            )

        graph_ctrl = build_harary_graph(
            selected_clients, self.k_deg, round_idx, salt_str="controller"
        )

        return {
            "selected_clients": selected_clients,
            "eff_tau": eff_tau,
            "shared_subgroups": shared_subgroups,
            "shared_ranks_by_slot": dict(shared_ranks_by_slot),
            "graphs_rank": graphs_rank,
            "graph_ctrl": graph_ctrl,
            "fallback_slots": fallback_slots,
        }

    def mask_and_aggregate_round(
        self,
        round_idx: int,
        client_updates_by_id: dict,
        client_data_sizes: dict,
        identities: dict,
        phase1_info: dict,
        surviving_clients: list = None,
    ):
        """
        Execute Phase 2 (client-side Z_{2^32} symmetric masking + Shamir SSS) and
        Phase 3 (server-side dropout recovery + 1/W_{U,n} & 1/W_U re-normalization).

        Returns:
            aggregated_deltas: dict[param_name -> float32 cpu tensor]
            stats: dict with protocol diagnostics & exact crypto metadata bytes
        """
        selected = phase1_info["selected_clients"]
        if surviving_clients is None:
            surviving = list(selected)
        else:
            surviving = sorted(set(surviving_clients) & set(selected))
        dropped = sorted(set(selected) - set(surviving))

        pk_map = {cid: identities[cid].public_key_bytes for cid in selected}
        shared_subgroups = phase1_info["shared_subgroups"]
        graphs_rank = phase1_info["graphs_rank"]
        graph_ctrl = phase1_info["graph_ctrl"]

        # Map canonical slot -> (lora_A_name, lora_B_name)
        sample_keys = list(client_updates_by_id[selected[0]].keys())
        slot_to_ab = defaultdict(dict)
        ctrl_keys = []
        for name in sample_keys:
            if "lora_A" in name:
                slot_to_ab[canonical_lora_slot(name)]["A"] = name
            elif "lora_B" in name:
                slot_to_ab[canonical_lora_slot(name)]["B"] = name
            elif is_controller_param(name):
                ctrl_keys.append(name)

        # ---- Phase 2A: Each client generates a fresh self-mask seed r_k and Shamir-shares it
        # plus shares of pairwise seeds with its cohort Harary neighbors ----
        self_seeds = {cid: os.urandom(15) for cid in selected}
        self_seed_shares = {}  # owner_cid -> {peer_id: (x, y)}
        pairwise_seed_shares = {}  # (owner_cid, neighbor_cid) -> {peer_id: (x, y)}

        total_shamir_shares_sent = 0
        for cid in selected:
            ctrl_peers = graph_ctrl[cid]
            t_eff = max(1, min(self.t_rec, len(ctrl_peers)))
            if ctrl_peers:
                self_seed_shares[cid] = shamir_split(self_seeds[cid], t_eff, ctrl_peers)
                total_shamir_shares_sent += len(ctrl_peers)
                # Also collect union of all Harary neighbors of cid across ranks & ctrl
                all_neighbors = set(ctrl_peers)
                for (_, _), g in graphs_rank.items():
                    if cid in g:
                        all_neighbors.update(g[cid])
                for nbr in all_neighbors:
                    p_seed = identities[cid].get_pairwise_seed(nbr, pk_map[nbr])
                    pairwise_seed_shares[(cid, nbr)] = shamir_split(p_seed, t_eff, ctrl_peers)
                    total_shamir_shares_sent += len(ctrl_peers)

        # ---- Phase 2B & Phase 3A: Sparse LoRA ranks in I_{>=tau} ----
        aggregated_deltas = {
            name: torch.zeros_like(client_updates_by_id[selected[0]][name], dtype=torch.float32)
            for name in sample_keys
        }

        total_lora_cipher_elems = 0
        for (slot, r), members in shared_subgroups.items():
            ab = slot_to_ab.get(slot, {})
            if "A" not in ab or "B" not in ab:
                continue
            name_a = ab["A"]
            name_b = ab["B"]

            sub_total_data = float(sum(client_data_sizes[c] for c in members))
            w_sub = {c: float(client_data_sizes[c]) / max(sub_total_data, 1.0) for c in members}
            adj = graphs_rank[(slot, r)]

            surv_members = [c for c in members if c in surviving]
            if not surv_members:
                continue
            W_U_n = sum(w_sub[c] for c in surv_members)

            shape_a = (client_updates_by_id[selected[0]][name_a].shape[1],)
            shape_b = (client_updates_by_id[selected[0]][name_b].shape[0],)

            # Client-side ciphertext creation (only surviving clients reach server)
            sum_cipher_a = torch.zeros(shape_a, dtype=torch.int64)
            sum_cipher_b = torch.zeros(shape_b, dtype=torch.int64)

            for cid in surv_members:
                upd_a = client_updates_by_id[cid][name_a][r, :]
                upd_b = client_updates_by_id[cid][name_b][:, r]

                c_a = quantize_mod32(w_sub[cid] * upd_a, self.scale)
                c_b = quantize_mod32(w_sub[cid] * upd_b, self.scale)

                # Add self-mask R_k
                c_a = (c_a + prg_mask_mod32(self_seeds[cid], shape_a, "A_self", round_idx, slot, r)) % MODULUS
                c_b = (c_b + prg_mask_mod32(self_seeds[cid], shape_b, "B_self", round_idx, slot, r)) % MODULUS

                # Add pairwise masks along Harary graph G_{t,n}
                for nbr in adj[cid]:
                    s_kj = identities[cid].get_pairwise_seed(nbr, pk_map[nbr])
                    sign = 1 if cid < nbr else -1
                    m_a = prg_mask_mod32(s_kj, shape_a, "A_pair", round_idx, slot, r)
                    m_b = prg_mask_mod32(s_kj, shape_b, "B_pair", round_idx, slot, r)
                    c_a = (c_a + sign * m_a) % MODULUS
                    c_b = (c_b + sign * m_b) % MODULUS

                sum_cipher_a = (sum_cipher_a + c_a) % MODULUS
                sum_cipher_b = (sum_cipher_b + c_b) % MODULUS
                total_lora_cipher_elems += shape_a[0] + shape_b[0]

            # Server Phase 3: Remove self-masks of surviving members via Shamir reconstruction
            for cid in surv_members:
                ctrl_peers = graph_ctrl[cid]
                avail_shares = [self_seed_shares[cid][p] for p in ctrl_peers if p in surviving]
                rec_self = shamir_reconstruct(avail_shares) if avail_shares else self_seeds[cid]
                sum_cipher_a = (sum_cipher_a - prg_mask_mod32(rec_self, shape_a, "A_self", round_idx, slot, r)) % MODULUS
                sum_cipher_b = (sum_cipher_b - prg_mask_mod32(rec_self, shape_b, "B_self", round_idx, slot, r)) % MODULUS

            # Server Phase 3: Cancel orphaned pairwise masks for dropped members in S_{t,n}
            dropped_members = [c for c in members if c not in surviving]
            for d_cid in dropped_members:
                d_peers = graph_ctrl[d_cid]
                for surv_nbr in adj[d_cid]:
                    if surv_nbr not in surviving:
                        continue
                    avail_p_shares = [
                        pairwise_seed_shares[(d_cid, surv_nbr)][p]
                        for p in d_peers
                        if p in surviving
                    ]
                    rec_pair = shamir_reconstruct(avail_p_shares)
                    # Surviving neighbor added sign(surv_nbr, d_cid) * mask; subtract it!
                    sign_added_by_surv = 1 if surv_nbr < d_cid else -1
                    m_a = prg_mask_mod32(rec_pair, shape_a, "A_pair", round_idx, slot, r)
                    m_b = prg_mask_mod32(rec_pair, shape_b, "B_pair", round_idx, slot, r)
                    sum_cipher_a = (sum_cipher_a - sign_added_by_surv * m_a) % MODULUS
                    sum_cipher_b = (sum_cipher_b - sign_added_by_surv * m_b) % MODULUS

            # Dequantize & re-normalize by public surviving weight W_{U,n} (Theorem 1 Eq. 16)
            agg_a = dequantize_mod32(sum_cipher_a, self.scale) / max(W_U_n, 1e-12)
            agg_b = dequantize_mod32(sum_cipher_b, self.scale) / max(W_U_n, 1e-12)
            aggregated_deltas[name_a][r, :] = agg_a
            aggregated_deltas[name_b][:, r] = agg_b

        # ---- Phase 2C & Phase 3B: Encrypted Controller Aggregation Cipher_{k,ctrl} (C4.1) ----
        total_ctrl_cipher_elems = 0
        if ctrl_keys and surviving:
            cohort_total_data = float(sum(client_data_sizes[c] for c in selected))
            w_cohort = {c: float(client_data_sizes[c]) / max(cohort_total_data, 1.0) for c in selected}
            W_U = sum(w_cohort[c] for c in surviving)

            for name in ctrl_keys:
                shape = tuple(client_updates_by_id[selected[0]][name].shape)
                sum_cipher = torch.zeros(shape, dtype=torch.int64)

                for cid in surviving:
                    upd = client_updates_by_id[cid][name]
                    c_val = quantize_mod32(w_cohort[cid] * upd, self.scale)
                    c_val = (c_val + prg_mask_mod32(self_seeds[cid], shape, "ctrl_self", round_idx, name, 0)) % MODULUS
                    for nbr in graph_ctrl[cid]:
                        s_kj = identities[cid].get_pairwise_seed(nbr, pk_map[nbr])
                        sign = 1 if cid < nbr else -1
                        m_c = prg_mask_mod32(s_kj, shape, "ctrl_pair", round_idx, name, 0)
                        c_val = (c_val + sign * m_c) % MODULUS
                    sum_cipher = (sum_cipher + c_val) % MODULUS
                    total_ctrl_cipher_elems += int(np.prod(shape))

                # Unmask surviving self-masks
                for cid in surviving:
                    ctrl_peers = graph_ctrl[cid]
                    avail_shares = [self_seed_shares[cid][p] for p in ctrl_peers if p in surviving]
                    rec_self = shamir_reconstruct(avail_shares) if avail_shares else self_seeds[cid]
                    sum_cipher = (
                        sum_cipher - prg_mask_mod32(rec_self, shape, "ctrl_self", round_idx, name, 0)
                    ) % MODULUS

                # Cancel orphaned pairwise masks of dropped clients
                for d_cid in dropped:
                    d_peers = graph_ctrl[d_cid]
                    for surv_nbr in graph_ctrl[d_cid]:
                        if surv_nbr not in surviving:
                            continue
                        avail_p_shares = [
                            pairwise_seed_shares[(d_cid, surv_nbr)][p]
                            for p in d_peers
                            if p in surviving
                        ]
                        rec_pair = shamir_reconstruct(avail_p_shares)
                        sign_added_by_surv = 1 if surv_nbr < d_cid else -1
                        m_c = prg_mask_mod32(rec_pair, shape, "ctrl_pair", round_idx, name, 0)
                        sum_cipher = (sum_cipher - sign_added_by_surv * m_c) % MODULUS

                aggregated_deltas[name] = dequantize_mod32(sum_cipher, self.scale) / max(W_U, 1e-12)

        n_surv = max(len(surviving), 1)
        # Per-client average uplink payload in MiB (int32 = 4 bytes per element + Shamir shares 32 bytes each + PK 91 bytes)
        lora_mb_per_client = (total_lora_cipher_elems / n_surv) * 4.0 / (1024.0 ** 2)
        ctrl_mb_per_client = (total_ctrl_cipher_elems / n_surv) * 4.0 / (1024.0 ** 2)
        meta_mb_per_client = (
            (total_shamir_shares_sent / max(len(selected), 1)) * 32.0 + 91.0
        ) / (1024.0 ** 2)

        stats = {
            "num_selected": len(selected),
            "num_surviving": len(surviving),
            "num_dropped": len(dropped),
            "num_shared_rank_slots": len(shared_subgroups),
            "fallback_slots": phase1_info["fallback_slots"],
            "lora_mb_per_client": lora_mb_per_client,
            "ctrl_mb_per_client": ctrl_mb_per_client,
            "crypto_meta_mb_per_client": meta_mb_per_client,
            "total_comm_mb_per_client": lora_mb_per_client + ctrl_mb_per_client + meta_mb_per_client,
        }
        return aggregated_deltas, stats
