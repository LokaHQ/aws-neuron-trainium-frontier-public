"""FP8 host-table quantization on an existing bf16 checkpoint (run 89's final.pt), to choose 90's block size.

  stats: sampled rows of every head; per block size, relative L2 error of dequant(quant(w)) over the sampled
         non-zero rows, worst block error, and the scale bytes the full table would store.
  write: a fake-quantized copy of the checkpoint (every hostmem table replaced by dequant(quant(w)) rounded to bf16,
         everything else byte-identical) for the pinned public-BPB evaluator with the checkpoint's own train.py; the
         BPB difference against the unquantized checkpoint estimates the FP8 checkpoint's cost.

Usage (server, repository root, native venv):
  python3 fp8_table_probe.py stats CKPT [--samples 64] [--blocks 1,8,32,128,1024]
  python3 fp8_table_probe.py write CKPT OUT --block 32 [--threads 32]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]


def load_train():
    spec = importlib.util.spec_from_file_location("t90q", RUN / "train.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["t90q"] = m
    spec.loader.exec_module(m)
    return m


def stats(args, t) -> None:
    payload = torch.load(args.ckpt, map_location="cpu", weights_only=True, mmap=True)
    state = payload["model_state"]
    keys = sorted(k for k in state if k.startswith("hostmem.") and k.endswith(".weight"))
    blocks = [int(b) for b in args.blocks.split(",")]
    g = torch.Generator().manual_seed(0)
    span = 32768
    acc = {b: [0.0, 0.0, 0.0] for b in blocks}   # err^2, norm^2, worst block relative error
    nonzero = total = 0
    for key in keys:
        w = state[key]
        rows = w.shape[0]
        for _ in range(args.samples):
            r0 = int(torch.randint(0, rows - span, (1,), generator=g)) // 1024 * 1024
            x = w[r0:r0 + span].float()
            nz = x.abs().amax(dim=1) > 0
            nonzero += int(nz.sum())
            total += span
            for b in blocks:
                q, sc = t.quantize_fp8_rows(x, b)
                deq = q.float().view(-1, b, x.shape[1]) * sc.view(-1, 1, 1)
                err = deq.view_as(x) - x
                acc[b][0] += float(err[nz].square().sum())
                acc[b][1] += float(x[nz].square().sum())
                be = err.view(-1, b * x.shape[1]).norm(dim=1) / x.view(-1, b * x.shape[1]).norm(dim=1).clamp_min(1e-30)
                acc[b][2] = max(acc[b][2], float(be.max()))
    rows_all = sum(state[k].shape[0] for k in keys)
    out = {"checkpoint": str(args.ckpt), "heads": len(keys), "rows_per_head": state[keys[0]].shape[0],
           "sampled_rows": total, "nonzero_fraction": nonzero / total, "blocks": {}}
    for b in blocks:
        e2, n2, worst = acc[b]
        out["blocks"][b] = {"rel_l2_error": (e2 / n2) ** 0.5, "worst_block_rel_error": worst,
                            "scale_bytes_this_table": -(-rows_all // b) * 4,
                            "scale_bytes_at_150b": 8 * -(-292_968_750 // b) * 4}
    print(json.dumps(out, indent=2))


def write(args, t) -> None:
    t0 = time.time()
    payload = torch.load(args.ckpt, map_location="cpu", weights_only=True, mmap=True)
    state = dict(payload["model_state"])
    torch.set_num_threads(1)
    for key in sorted(k for k in state if k.startswith("hostmem.") and k.endswith(".weight")):
        w = state[key]
        out = torch.empty_like(w, device="cpu")
        chunk = args.block * 65536

        def work(r0):
            x = w[r0:r0 + chunk]
            q, sc = t.quantize_fp8_rows(x, args.block)
            # the last chunk may end in a partial block: expand the scales per row instead of reshaping
            deq = q.float() * sc.repeat_interleave(args.block)[:x.shape[0]].unsqueeze(1)
            out[r0:r0 + chunk].copy_(deq)

        with ThreadPoolExecutor(args.threads) as pool:
            list(pool.map(work, range(0, w.shape[0], chunk)))
        state[key] = out
        print(f"{key}: quantized in {time.time() - t0:.0f} s", flush=True)
    torch.save({"model_state": state, "model_config": payload["model_config"],
                "meta": {**payload["meta"], "fp8_fake_quant_block_rows": args.block}}, args.out)
    print(f"wrote {args.out} in {time.time() - t0:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("stats")
    s.add_argument("ckpt")
    s.add_argument("--samples", type=int, default=64)
    s.add_argument("--blocks", default="1,8,32,128,1024")
    w = sub.add_parser("write")
    w.add_argument("ckpt")
    w.add_argument("out")
    w.add_argument("--block", type=int, default=32)
    w.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()
    t = load_train()
    (stats if args.mode == "stats" else write)(args, t)


if __name__ == "__main__":
    main()
