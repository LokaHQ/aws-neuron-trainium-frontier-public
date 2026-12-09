"""(153) Scoring-only, multi-variant public BPB of one checkpoint: one forward pass per batch, the official scorer's loop
(prepare.make_eval_dataloader / get_token_bytes / the nbytes > 0 mask / the token limit), and the cross-entropy of several
INFERENCE-SIDE transforms of the returned logits, so their val BPB is exact and paired. Design measurement only: no value
fitted here goes into a package (an in-run fit on training shards would). Nothing is trained; the checkpoint is read only.
Variants: base (must equal eval-public), zb (zero-byte ids 32759-32767 to -1e4), zb + temperature T, zb + a penalty on the
next-token ids the tokenizer can never produce after the previous token (CSR table, optional allow-list of pairs seen in
training shards).
Usage: SV_TRAIN_PY=<train.py> SV_CKPT=<final.pt> SV_OUT=<json> [SV_PAIRS=<pairs.npz> SV_ALLOW=<allow.npy>] python3 score_variants.py"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import prepare

TEMPS = (0.90, 0.95, 0.97, 1.03, 1.05, 1.10)
PENALTIES = (2.0, 4.0, 8.0, 16.0)
ZB = (32759, 32768)


def main() -> None:
    t0 = time.monotonic()
    train_mod = prepare._import_train_module(os.environ["SV_TRAIN_PY"])
    device = prepare._detect_eval_device("neuron")
    prepare._init_eval_distributed(device)
    tok = prepare.ensure_tokenizer(build_if_missing=False)
    model = train_mod.load_for_eval(os.environ["SV_CKPT"], device)
    model.eval()
    V = prepare.TOKENIZER_VOCAB_SIZE
    token_bytes = prepare.get_token_bytes(device)
    loader = prepare.make_eval_dataloader(tok, 1, 1024, "public_val", device)
    max_tokens = int(os.environ.get("SV_TOKENS", "2097152"))
    indptr = indices = allow = None
    if os.environ.get("SV_PAIRS"):
        z = np.load(os.environ["SV_PAIRS"])
        indptr, indices = z["indptr"].astype(np.int64), z["indices"].astype(np.int64)
        if os.environ.get("SV_ALLOW"):   # (prev, next) pairs seen in training shards: a second, filtered table
            a = np.load(os.environ["SV_ALLOW"]).astype(np.int64)
            a = a[:, 0] * V + a[:, 1] if a.ndim == 2 else a   # [n, 2] pairs or flat prev * V + next ids
            prev_of = np.repeat(np.arange(V, dtype=np.int64), np.diff(indptr))
            keep = ~np.isin(prev_of * V + indices, a)
            allow = (np.concatenate([[0], np.cumsum(np.bincount(prev_of[keep], minlength=V))]).astype(np.int64),
                     indices[keep])
    names = ["base", "zb"] + [f"zb_T{t}" for t in TEMPS]
    if indptr is not None:
        names += [f"zb_pair{p}" for p in PENALTIES]
        if allow is not None:
            names += [f"zb_pair{p}_allow" for p in PENALTIES]
    # Variant arithmetic on the host in float64 (the device has no float64; logits leave the device once per batch).
    nats = {n: 0.0 for n in names}
    total_bytes = 0
    tokens = 0
    tb_cpu = token_bytes.cpu()
    torch.set_num_threads(max(1, min(96, os.cpu_count() or 1)))
    with torch.no_grad():
        for bi, (x, y, _state) in enumerate(loader):
            logits = model(x)
            L = logits[..., :V].float().reshape(-1, V).cpu()
            yf = y.reshape(-1).cpu()
            valid = yf >= 0
            nb = tb_cpu[yf.clamp_min(0)]
            mask = valid & (nb > 0)
            total_bytes += int((nb * valid).sum())

            def add(name, lg):
                ce = F.cross_entropy(lg, yf, ignore_index=-1, reduction="none")
                nats[name] += float(torch.where(mask, ce, torch.zeros_like(ce)).double().sum())

            add("base", L)
            Lz = L.clone()
            Lz[:, ZB[0]:ZB[1]] = -1.0e4
            add("zb", Lz)
            for t in TEMPS:
                add(f"zb_T{t}", Lz / t)
            if indptr is not None:
                prev = x.reshape(-1).cpu().numpy().astype(np.int64)

                def expand(ip, ix):   # vectorised CSR rows of the previous tokens -> (position, banned next id)
                    starts, counts = ip[prev], ip[prev + 1] - ip[prev]
                    tot = int(counts.sum())
                    rows = np.repeat(np.arange(prev.size, dtype=np.int64), counts)
                    offs = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
                    cols = ix[np.repeat(starts, counts) + offs]
                    return torch.from_numpy(rows), torch.from_numpy(cols)

                tables = [("", expand(indptr, indices))]
                if allow is not None:
                    tables.append(("_allow", expand(*allow)))
                # exact closed form (one softmax): subtracting pen from the banned logits of row i gives
                # lse_p = lse_z + log(1 - (1 - e^-pen) * s_i), s_i = banned softmax mass; the target logit drops by pen
                # when the target itself is banned
                lse = torch.logsumexp(Lz.double(), dim=1)
                prob = torch.exp(Lz.double() - lse[:, None])
                tgt = Lz.double().gather(1, yf.clamp_min(0)[:, None])[:, 0]
                for suffix, (r, c) in tables:
                    s_b = torch.zeros(Lz.size(0), dtype=torch.float64).index_add_(0, r, prob[r, c])
                    hit = torch.zeros(Lz.size(0), dtype=torch.bool)
                    hit[r[c == yf.clamp_min(0)[r]]] = True
                    for pen in PENALTIES:
                        ce = lse + torch.log1p(-(1.0 - math.exp(-pen)) * s_b) - (tgt - pen * hit.double())
                        nats[f"zb_pair{pen}{suffix}"] += float(torch.where(mask, ce, torch.zeros_like(ce)).sum())
            tokens += int(valid.sum())
            if bi % 256 == 0:
                print(f"batch {bi} tokens {tokens} {time.monotonic() - t0:.0f}s", flush=True)
            if tokens >= max_tokens:
                break
    b = float(total_bytes)
    res = {n: v / math.log(2) / b for n, v in nats.items()}
    out = {"bpb": res, "delta_vs_base": {n: res[n] - res["base"] for n in res}, "tokens": tokens, "bytes": b,
           "seconds": round(time.monotonic() - t0, 1), "train_py": os.environ["SV_TRAIN_PY"], "ckpt": os.environ["SV_CKPT"]}
    json.dump(out, open(os.environ["SV_OUT"], "w"), indent=1)
    print(json.dumps(out, indent=1))
    prepare._cleanup_eval_distributed()


if __name__ == "__main__":
    main()
