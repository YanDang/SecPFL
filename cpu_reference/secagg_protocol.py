"""CPU protocol simulator. Separate client and relay data paths, no network isolation."""
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import math, json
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
    scaled = torch.round(tensor.detach().cpu().double() * scale)
    if not torch.isfinite(scaled).all() or (scaled >= HALF_MOD).any() or (scaled < -HALF_MOD).any():
        raise ValueError("Invalid fixed-point input")
    q = scaled.to(torch.int64)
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
    info = json.dumps(["mask", tag, int(round_idx), slot_key, int(rank_idx)]).encode()
    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(seed_bytes)
    nonce = bytes(16)  # one domain-specific key per stream
    numel = int(np.prod(shape))
    nbytes = numel * 4
    cipher = Cipher(algorithms.AES(key), modes.CTR(nonce), backend=default_backend())
    encryptor = cipher.encryptor()
    raw = encryptor.update(bytes(nbytes)) + encryptor.finalize()
    arr = np.frombuffer(raw, dtype=np.uint32).astype(np.int64).reshape(shape)
    return torch.from_numpy(arr.copy())


def build_harary_graph(nodes: list, k_deg: int, round_idx: int, salt_str: str) -> dict:
    """
    Construct a round-fresh Harary graph (one extra edge endpoint when k*m is odd) H_{eff_k, m} over `nodes`.
    Guarantees vertex connectivity eff_k = min(k_deg, m - 1).
    Returns adjacency dict: {u: sorted list of neighbor ids}.
    """
    uniq = sorted(set(nodes))
    m = len(uniq)
    adj = {u: set() for u in uniq}
    if m <= 1:
        return {u: [] for u in uniq}

    eff_k = min(int(k_deg), m - 1)
    if eff_k < min(2, m - 1):
        raise ValueError("Harary graphs with more than two vertices need degree >= 2")

    # Deterministic round-fresh permutation
    seed_digest = hashlib.sha256(f"harary|{round_idx}|{salt_str}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(seed_digest[:8], "big"))
    perm = rng.permutation(uniq).tolist()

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
    t = int(threshold)
    if not 1 <= t <= n or len(set(peer_ids)) != n:
        raise ValueError("Invalid sharing threshold or peer set")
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
            encoding=serialization.Encoding.DER,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        self._pairwise_cache = {}

    def get_pairwise_seed(self, peer_id: int, peer_pk_bytes: bytes) -> bytes:
        peer_id = int(peer_id)
        cache_key = (peer_id, peer_pk_bytes)
        if cache_key not in self._pairwise_cache:
            peer_pk = serialization.load_der_public_key(peer_pk_bytes, backend=default_backend())
            shared_secret = self.private_key.exchange(ec.ECDH(), peer_pk)
            hkdf = HKDF(
                algorithm=hashes.SHA256(),
                length=32,
                salt=None,
                info=b"secpfl_z2_32_pairwise_seed",
                backend=default_backend(),
            )
            self._pairwise_cache[cache_key] = hkdf.derive(shared_secret)
        return self._pairwise_cache[cache_key]


def is_controller_param(name: str) -> bool:
    return name in ("prior.alpha", "prior.beta") or ("strategy_mlp" in name) or ("rff_projector" in name) or ("variational_estimator" in name)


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
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Invalid fixed-point scale")

    def discover_shared_ranks_and_graphs(self, active_ranks_by_client, round_idx,
                                         global_prior_kappa=None, fallback_topk=None):
        clients = sorted(active_ranks_by_client)
        if not 2 <= self.tau <= len(clients):
            raise ValueError("Insufficient cohort for the requested support threshold")
        if self.k_deg < 1 or not 1 <= self.t_rec <= min(self.k_deg, len(clients)-1):
            raise ValueError("Invalid recovery parameters")
        groups, shared, graphs = {}, {}, {}
        slots = sorted(set().union(*(set(a) for a in active_ranks_by_client.values())))
        for slot in slots:
            shared[slot] = set()
            supports = defaultdict(list)
            for c in clients:
                for r in set(active_ranks_by_client[c].get(slot, ())):
                    supports[int(r)].append(c)
            for r, members in sorted(supports.items()):
                if len(members) < self.tau:
                    continue
                shared[slot].add(r)
                groups[slot, r] = members
                graphs[slot, r] = build_harary_graph(members, self.k_deg, round_idx, f"{slot}|{r}")
        return dict(selected_clients=clients, eff_tau=self.tau, round_idx=round_idx,
                    shared_subgroups=groups, shared_ranks_by_slot=shared, graphs_rank=graphs,
                    graph_ctrl=build_harary_graph(clients, self.k_deg, round_idx, "controller"),
                    fallback_slots=0, skipped_slots=sum(not x for x in shared.values()))

    def mask_and_aggregate_round(self, round_idx, client_updates_by_id, client_data_sizes,
                                 identities, phase1_info, surviving_clients=None,
                                 colluders=0, check_integer_sum=False):
        """Simulate one round. The optional integer oracle is only for CPU tests.
        identities is accepted for API compatibility. No long-term keys are used.
        """
        info = phase1_info
        clients = info["selected_clients"]
        live = set(clients if surviving_clients is None else surviving_clients)
        drops = set(clients) - live
        ctrl = info["graph_ctrl"]
        if info["round_idx"] != round_idx or info["eff_tau"] != self.tau:
            raise ValueError("Inconsistent round")
        if not live.issubset(clients) or any(client_data_sizes[c] <= 0 for c in clients):
            raise ValueError("Invalid survivors or weights")
        if not 0 <= colluders < self.t_rec or self.tau < colluders + len(drops) + 2:
            raise ValueError("Insufficient honest support")
        if self.k_deg <= colluders + len(drops) or self.t_rec + len(drops) > min(map(len,ctrl.values())):
            raise ValueError("Insufficient graph connectivity or share availability")
        updates = client_updates_by_id
        sample = updates[clients[0]]
        if any(set(updates[i]) != set(sample) for i in clients):
            raise ValueError("Inconsistent tensor names")
        pairs, controllers = defaultdict(dict), []
        for name in sorted(sample):
            if "lora_A" in name or "lora_B" in name:
                pairs[canonical_lora_slot(name)]["A" if "lora_A" in name else "B"] = name
            elif is_controller_param(name):
                controllers.append(name)
            else:
                raise ValueError("Unclassified update: " + name)
        # One fresh masking and transport identity per participant, including warm-up.
        ids = {i: ClientCryptoIdentity(i) for i in clients}
        seeds = {i: secrets.token_bytes(15) for i in clients}
        inbox, up_setup, down_setup = distribute_shares(round_idx, ids, seeds, ctrl, self.t_rec)
        recovered = recover_allowed(inbox, live, self.t_rec)
        out = {k: torch.zeros_like(v, device="cpu", dtype=torch.float32) for k,v in sample.items()}
        up_lora = up_ctrl = 0
        def aggregate(values, graph, domain, slot, r):
            members = sorted(graph)
            surv = sorted(live.intersection(members))
            if len(members) < self.tau or len(surv) < colluders + 2:
                raise ValueError("Under-supported rank")
            mass = sum(client_data_sizes[i] for i in members)
            W = sum(client_data_sizes[i] for i in surv) / mass
            shape = tuple(values[surv[0]].shape)
            acc = torch.zeros(shape, dtype=torch.int64)
            if check_integer_sum:
                oracle = torch.zeros_like(acc)
            def mask(key, kind):
                return prg_mask_mod32(key, shape, domain + kind, round_idx, slot, r)
            for i in surv:
                # Per-client public bound is sufficient for the signed aggregate range.
                if values[i].abs().double().amax().item()*self.scale + len(members)/2 >= HALF_MOD:
                    raise OverflowError("Coordinate exceeds safe signed sum bound")
                q = quantize_mod32(values[i].double() * (client_data_sizes[i]/mass), self.scale)
                if check_integer_sum:
                    oracle += torch.where(q >= HALF_MOD, q - MODULUS, q)
                msg = q + mask(seeds[i], "_self")
                for j in graph[i]:
                    key = ids[i].get_pairwise_seed(j, ids[j].public_key_bytes)
                    msg += (1 if i > j else -1) * mask(key, "_pair")
                acc += msg % MODULUS
            for i in surv:
                acc -= mask(recovered[i], "_self")
                for j in drops.intersection(graph[i]):
                    key = recovered[j].get_pairwise_seed(i, ids[i].public_key_bytes)
                    acc -= (1 if i > j else -1) * mask(key, "_pair")
            if check_integer_sum:
                if (oracle >= HALF_MOD).any() or (oracle < -HALF_MOD).any():
                    raise OverflowError("Signed aggregate overflow")
                if not torch.equal(oracle % MODULUS, acc % MODULUS):
                    raise ArithmeticError("Nonzero mask residual")
            return dequantize_mod32(acc, self.scale) / W
        support_counts = []
        for (slot, r), members in info["shared_subgroups"].items():
            a, b = pairs[slot]["A"], pairs[slot]["B"]
            graph = info["graphs_rank"][slot,r]
            if set(graph) != set(members):
                raise ValueError("Support does not match graph")
            n = len(live.intersection(members))
            support_counts.append([slot, r, len(members), n])
            out[a][r] = aggregate({i:updates[i][a][r] for i in members}, graph, "A", slot, r)
            out[b][:,r] = aggregate({i:updates[i][b][:,r] for i in members}, graph, "B", slot, r)
            up_lora += n * (out[a].shape[1] + out[b].shape[0]) * 4
        for name in controllers:
            out[name] = aggregate({i:updates[i][name] for i in clients}, ctrl, "ctrl", name, 0)
            up_ctrl += out[name].numel() * 4 * len(live)
        # Payload model only. Assumes packed uint32 messages, DER keys, per-projection bitsets,
        # all-to-all public-key distribution, relay of opaque AEAD shares and fixed public IDs.
        # Excludes transport framing, schedules and acknowledgments.
        support_bytes = sum((sample[p["A"]].shape[0]+7)//8 for p in pairs.values())
        releases = sum((48 if owner in drops else 16) * len(live.intersection(ctrl[owner]))
                       for owner in clients)
        meta = (up_setup + support_bytes*len(clients) + releases) / len(clients)
        data_up = (up_lora + up_ctrl) / len(clients)
        dense = sum(x.numel()*4 for x in sample.values())
        overhead_down = down_setup/len(clients) + support_bytes*(len(clients)-1)
        mib = 2**20
        return out, dict(num_selected=len(clients), num_surviving=len(live), num_dropped=len(drops),
                         num_shared_rank_slots=len(support_counts), support_counts=support_counts,
                         fallback_slots=0, skipped_slots=info["skipped_slots"],
                         lora_mb_per_client=up_lora/len(clients)/mib, ctrl_mb_per_client=up_ctrl/len(clients)/mib,
                         crypto_meta_mb_per_client=meta/mib, total_comm_mb_per_client=(data_up+meta)/mib,
                         uplink_mib_per_selected=((up_lora+up_ctrl)/len(clients)+meta)/mib,
                         dense_state_mib=dense/mib, downlink_mib_per_selected=(dense+overhead_down)/mib,
                         accounting="FP32 full active state plus metadata, no transport framing")


def _share_key(key, public, aad):
    secret = key.exchange(ec.ECDH(), serialization.load_der_public_key(public))
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b"v31/share/"+aad).derive(secret)


def distribute_shares(round_idx, ids, seeds, graph, threshold):
    """One independently randomized polynomial for each of four field elements.
    x is implicit in the recipient ID. AES-GCM binds direction, round and identities.
    """
    channel = {i: ClientCryptoIdentity(i) for i in ids}
    pk_bytes = sum(len(ids[i].public_key_bytes)+len(channel[i].public_key_bytes) for i in ids)
    inbox, wire = {}, 0
    for i, peers in graph.items():
        sk = ids[i].private_key.private_numbers().private_value.to_bytes(32,"big")
        parts = (seeds[i], sk[:11], sk[11:22], sk[22:])
        shares = [shamir_split(part, threshold, peers) for part in parts]
        inbox[i] = {}
        for j in peers:
            aad = json.dumps([int(round_idx),int(i),int(j),int(threshold)]).encode()
            blob = b"".join(sh[j][1].to_bytes(16, "big") for sh in shares)
            key = _share_key(channel[i].private_key, channel[j].public_key_bytes, aad)
            nonce = secrets.token_bytes(12)
            ciphertext = AESGCM(key).encrypt(nonce, blob, aad)
            wire += len(nonce) + len(ciphertext)
            # Receiver's private inbox. The untrusted relay sees only nonce and ciphertext.
            receiver = _share_key(channel[j].private_key, channel[i].public_key_bytes, aad)
            data = AESGCM(receiver).decrypt(nonce, ciphertext, aad)
            inbox[i][j] = [(j+1, int.from_bytes(data[p:p+16], "big")) for p in range(0,64,16)]
    return inbox, pk_bytes+wire, pk_bytes*(len(ids)-1)+wire


def recover_allowed(inbox, live, threshold):
    """Only one kind of secret per owner is released in a fixed survivor schedule."""
    recovered = {}
    for owner, mail in inbox.items():
        peers = sorted(live.intersection(mail))
        if len(peers) < threshold:
            raise ValueError("Insufficient recovery shares")
        def part(idx, size):
            return shamir_reconstruct([mail[j][idx] for j in peers[:threshold]], size)
        if owner in live:
            recovered[owner] = part(0,15)
        else:
            scalar = int.from_bytes(part(1,11)+part(2,11)+part(3,10),"big")
            key = ClientCryptoIdentity(owner)
            key.private_key = ec.derive_private_key(scalar, ec.SECP256R1())
            key.public_key = key.private_key.public_key()
            key.public_key_bytes = key.public_key.public_bytes(serialization.Encoding.DER,
                                        serialization.PublicFormat.SubjectPublicKeyInfo)
            recovered[owner] = key
    return recovered
