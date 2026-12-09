"""CPU feasibility numbers for experiment 84 (read-only; no training, no devices).

Imports the submitted run-75 trainer copy (pkg75/train.py) with importlib, builds each
candidate backbone with the trainer's own ``build_config``/``GPT`` and runs the trainer's
own packed-Muon packer (``PackedAnvilAdamW._setup_muon`` via ``GPT.setup_optimizer``)
with ``_dp_world_rank`` patched to a 64-rank world.  Nothing here touches a device.

Usage (from the scratchpad, CPU venv):
  PYTHONPATH=/home/ubuntu/aws-neuron-trainium-frontier python compute_feasibility.py
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN_PY = HERE.parent / "pkg75" / "train.py"
OUT_JSON = HERE / "feasibility_numbers.json"

os.environ.setdefault("NEURON_COMPETITION_R2_CACHE_DIR", "/mnt/frontier-data/neuron_competition_r2")
os.environ.pop("RANK", None)   # print0 prints when RANK is unset / 0; keep single-process semantics

import importlib  # noqa: E402
import re  # noqa: E402
import types  # noqa: E402

# prepare.py imports tokenizer/data libraries at module level that the CPU venv may lack
# (tiktoken).  None of their functions are called by this shape/packing analysis, so a missing
# module is replaced by an empty stub before the trainer import; everything else is the real module.
STUBBED = []
for line in Path("/home/ubuntu/aws-neuron-trainium-frontier/prepare.py").read_text().splitlines():
    m = re.match(r"^(?:import|from)\s+([A-Za-z_][A-Za-z0-9_]*)", line)
    if not m:
        continue
    name = m.group(1)
    try:
        importlib.import_module(name)
    except ModuleNotFoundError:
        sys.modules[name] = types.ModuleType(name)
        STUBBED.append(name)
print("stubbed missing prepare.py imports:", STUBBED)

import torch  # noqa: E402

torch.manual_seed(0)

spec = importlib.util.spec_from_file_location("train75", str(TRAIN_PY))
mod = importlib.util.module_from_spec(spec)
sys.modules["train75"] = mod
spec.loader.exec_module(mod)          # defines constants/classes/kernels only; main() is not called

WORLD = 64
SEQ = mod.SEQ_LEN
VOCAB = mod.TOKENIZER_VOCAB_SIZE      # 32768, already a multiple of 64 -> padded_vocab_size == 32768
GiB = 1024 ** 3
GB = 1e9

# The training GPT holds no host-memory tables (main() sets HOSTMEM_EXTERNAL = True before GPT()).
mod.HOSTMEM_EXTERNAL = True
# 64-rank data-parallel world for the packer (train.py:8833 reads torch.distributed otherwise).
mod._dp_world_rank = lambda: (WORLD, 0)

CONFIGS = [(19, 1536), (20, 1536), (22, 1536), (24, 1536), (19, 1792), (20, 1792), (22, 1792), (19, 2048)]


def fmt(b: float) -> str:
    return f"{b / GB:.3f} GB"


def analyse(depth: int, width: int) -> dict:
    cfg = mod.build_config(depth, width)                       # train.py:7991 (asserts width % HEAD_DIM == 0)
    model = mod.GPT(cfg)                                      # train.py:7598 (no init_weights: shapes only)
    params = list(model.named_parameters())
    total = sum(p.numel() for _, p in params)
    tables = [(n, p) for n, p in params if p.ndim == 2 and p.shape[0] == VOCAB]
    blocks = [(n, p) for n, p in params if n.startswith("transformer.h.")]
    block_mats = [(n, p) for n, p in blocks if p.ndim == 2]
    scalars = [(n, p) for n, p in params if p.ndim < 2 or (n not in dict(tables) and n not in dict(blocks))]
    table_elems = sum(p.numel() for _, p in tables)
    block_elems = sum(p.numel() for _, p in block_mats)
    scalar_elems = total - table_elems - block_elems

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        opt = model.setup_optimizer()                          # train.py:7711 -> PackedAnvilAdamW (train.py:8496)
    log = buf.getvalue().strip().splitlines()
    assert isinstance(opt, mod.PackedAnvilAdamW)
    mu = opt._muon                                            # built by _setup_muon, train.py:8534-8619
    chunk, count = mu["chunk"], mu["count"]
    matrices = len(mu["order"])
    matrix_elems = sum(p.numel() for p in mu["order"])
    assert matrix_elems == block_elems
    largest = max(p.numel() for p in mu["order"])
    multiple = chunk // largest
    grads_buf_bytes = mu["grads_buf"].numel() * mu["grads_buf"].element_size()   # world * chunk * 4
    live_bytes = mu["live"].numel() * mu["live"].element_size()                   # count * chunk * 4
    owner_bytes = sum(mu[k].numel() * mu[k].element_size()
                      for k in ("master", "velocity", "second", "grad", "idle_out") if k in mu)
    tab = opt._tables                                         # _setup_tables, train.py:8623-8660
    tab_gathered_aliases_grads_buf = (tab["gathered"].untyped_storage().data_ptr()
                                      == mu["grads_buf"].untyped_storage().data_ptr())
    tab_state_bytes = sum(tab[k].numel() * tab[k].element_size() for k in ("master", "m", "v", "grad"))
    tab_gathered_bytes = tab["gathered"].numel() * tab["gathered"].element_size()
    out = {
        "depth": depth, "width": width, "n_head": cfg.n_head,
        "params_total": total, "params_block_matrices": block_elems, "params_tables": table_elems,
        "params_scalars": scalar_elems, "n_tables": len(tables),
        "muon_matrices": matrices, "muon_largest_matrix": largest, "muon_chunk_multiple": multiple,
        "muon_chunk_elems": chunk, "muon_chunk_count": count, "muon_tail_pad_elems": int(mu["tail_pad"]),
        "muon_grads_buf_bytes": grads_buf_bytes, "muon_live_bytes": live_bytes, "muon_owner_state_bytes": owner_bytes,
        "muon_grads_buf_pad_fraction": 1.0 - matrix_elems / (WORLD * chunk),
        "muon_live_pad_fraction": 1.0 - matrix_elems / (count * chunk),
        "muon_idle_ranks": WORLD - count,
        "zero_table_rows_per_rank": tab["rows"], "zero_table_state_bytes": tab_state_bytes,
        "zero_table_gathered_bytes": tab_gathered_bytes,
        "zero_table_gathered_aliases_muon_grads_buf": bool(tab_gathered_aliases_grads_buf),
        "packed_muon_log": next((line for line in log if line.startswith("packed muon")), ""),
        "zero_tables_log": next((line for line in log if line.startswith("zero tables")), ""),
    }
    del opt, model
    return out


# ---------------------------------------------------------------------------------------------
# HBM budget model per logical core (LNC2 rank).  Derivations are quoted in feasibility-84.md.
# Every per-layer entry lists the tensors the autograd Functions save (train.py line refs).
# ---------------------------------------------------------------------------------------------
MEASURED_19x1536_B16_BYTES = 23.4 * GB     # "device HBM in use on logical core 0 is 23.4 GB of 24 GB"
HBM_PER_CORE_BYTES = 24 * GB


def hbm_items(r: dict, batch: int, overhead_bytes: float) -> dict:
    L, C = r["depth"], r["width"]
    H = C // 128
    N = batch * SEQ
    V = VOCAB
    bf, f32 = 2, 4
    act = N * C * bf                                    # one [N, C] bf16 activation
    items = {}
    # --- persistent (allocated once, alive at the peak) ---
    items["muon live fp32 (count*chunk)"] = r["muon_live_bytes"]                  # train.py:8578
    items["muon grads_buf fp32 (world*chunk)"] = r["muon_grads_buf_bytes"]        # train.py:8591
    items["muon owner state (master, velocity, grad, idle_out, second)"] = r["muon_owner_state_bytes"]  # 8597-8615
    items["table params fp32 replicas (7 x [V, C])"] = r["params_tables"] * f32   # _unpack_tables .float(), 8454-8457
    items["ZeRO table state (master, m, v, grad shard)"] = r["zero_table_state_bytes"]            # 8641-8646
    items["ZeRO table gather buffer (own alloc only if not aliased)"] = (
        0 if r["zero_table_gathered_aliases_muon_grads_buf"] else r["zero_table_gathered_bytes"])  # 8661-8669
    items["FP8/bf16 weight-copy cache (20*C^2 B per layer)"] = L * 20 * C * C                      # 3788-3811, 9476-9478
    items["hostmem device leaves 2 x [B, T, 512] bf16 (+grad)"] = 3 * N * 512 * bf                 # 7319-7321
    items["loader buffer sets, EMA shards, cos/sin, control"] = 2 * (VOCAB // WORLD) * C * f32 + 4 * N * 4 * 2 + 2 * SEQ * 128 * bf + (1 << 20)
    # --- transient activations saved for backward, all L layers alive at the head backward ---
    per_layer = (
        12 * act                              # r (MixNorm 1286), h/q/k (QkvRopePM 5947), v/o/qT/kT/vT (FastAttnPM 6000),
                                              # r2 (AddNorm 1327), h2 (Fp8Mlp 3822/3825), block output (next MixNorm's x)
        + N * (2 * H + 2) * f32               # rstd [N, 2H] + two [N, 1] rstd
        + N * H * f32                         # lse [BH, S] fp32
    )
    items[f"layer activations: {L} x per-layer set"] = L * per_layer
    items["XSA layers (3): merged y + bf16 weight saved by compiled proj"] = 3 * (act + C * C * bf)   # 553-556, 6047
    items["VE layers (first 3): ve+ng sum saved"] = 3 * act                                           # 7846-7847, 5949
    items["globals: x0, 3 raw VE tables' rows, ng, padded mem"] = 6 * act                             # 7799-7840
    # --- head at its backward (peak point) ---
    items["head logits bf16 [N, V] saved"] = N * V * bf                                               # 2583
    items["head dz bf16 [N, V] (softcap_ce_bwd3 output)"] = N * V * bf                                # 2591
    items["head bwd temporaries (dxn, x32, y fp32; dw fp32; wT bf16)"] = 3 * N * C * f32 + V * C * f32 + V * C * bf  # 2551-2572, 2539
    items["calibrated residual (runtime scratch, fragmentation, grad temps)"] = overhead_bytes
    return items


def main():
    rows = [analyse(d, w) for d, w in CONFIGS]
    ref = next(r for r in rows if (r["depth"], r["width"]) == (19, 1536))
    base = sum(hbm_items(ref, 16, 0.0).values())
    overhead = MEASURED_19x1536_B16_BYTES - base
    budgets = {}
    for r in rows:
        for b in (16, 8):
            items = hbm_items(r, b, overhead)
            budgets[f"{r['depth']}x{r['width']}@B{b}"] = {"total_bytes": sum(items.values()), "items": items}
    result = {"world": WORLD, "seq_len": SEQ, "vocab": VOCAB, "calibration_overhead_bytes": overhead,
              "backbones": rows, "hbm_budget": budgets}
    OUT_JSON.write_text(json.dumps(result, indent=1))

    print("=== packed Muon (trainer's own PackedAnvilAdamW._setup_muon, world=64) ===")
    for r in rows:
        print(f"{r['depth']}x{r['width']} heads={r['n_head']}: params={r['params_total']:,} "
              f"(blocks {r['params_block_matrices']:,}, tables {r['params_tables']:,}, scalars {r['params_scalars']:,})")
        print(f"   {r['packed_muon_log']}")
        print(f"   multiple={r['muon_chunk_multiple']} chunk={r['muon_chunk_elems']:,} count={r['muon_chunk_count']} "
              f"idle_ranks={r['muon_idle_ranks']} tail_pad={r['muon_tail_pad_elems']:,}")
        print(f"   grads_buf={fmt(r['muon_grads_buf_bytes'])} (pad {100 * r['muon_grads_buf_pad_fraction']:.2f}%), "
              f"live={fmt(r['muon_live_bytes'])} (pad {100 * r['muon_live_pad_fraction']:.2f}%), "
              f"owner state={fmt(r['muon_owner_state_bytes'])}")
        print(f"   {r['zero_tables_log']}; table state={fmt(r['zero_table_state_bytes'])}, gathered "
              f"{fmt(r['zero_table_gathered_bytes'])} aliases grads_buf={r['zero_table_gathered_aliases_muon_grads_buf']}")
    print()
    print(f"=== HBM budget per logical core (calibrated residual {fmt(overhead)} from 23.4 GB at 19x1536@B16) ===")
    print(f"{'config':>14} {'B16 total':>12} {'B8 total':>12}   (24 GB per logical core)")
    for r in rows:
        k16, k8 = f"{r['depth']}x{r['width']}@B16", f"{r['depth']}x{r['width']}@B8"
        print(f"{r['depth']}x{r['width']:>10} {fmt(budgets[k16]['total_bytes']):>12} {fmt(budgets[k8]['total_bytes']):>12}")
    print()
    for key in ("19x1536@B16", "22x1536@B16", "22x1536@B8", "24x1536@B8"):
        print(f"--- {key}: {fmt(budgets[key]['total_bytes'])}")
        for name, val in sorted(budgets[key]["items"].items(), key=lambda kv: -kv[1]):
            print(f"   {fmt(val):>12}  {name}")
    # --- unit/calibration sensitivity: the capacity is 24 GiB = 25.77 GB (41 report: "24.3 of 25.8 GB").
    # Reading A: the 23.4 figure is decimal GB; reading B: it is GiB (25.13 GB); variant C: reading B with the
    # residual scaling with the transient (activation + head) part instead of being constant.
    def split(items):
        trans = sum(v for k, v in items.items() if any(t in k for t in ("activations", "XSA", "VE layers", "globals", "head")))
        resid = items["calibrated residual (runtime scratch, fragmentation, grad temps)"]
        return sum(items.values()) - trans - resid, trans
    ref16 = hbm_items(ref, 16, 0.0)
    pers0, trans0 = split(ref16)
    resA = 23.4 * GB - pers0 - trans0
    resB = 23.4 * GiB - pers0 - trans0
    factC = (23.4 * GiB - pers0) / trans0
    print(f"\n=== totals in GiB against 24 GiB per logical core (A: const residual {resA / GB:.2f} GB; "
          f"B: const residual {resB / GB:.2f} GB; C: transient x{factC:.3f}) ===")
    print(f"{'config':>10} {'A@B16':>8} {'B@B16':>8} {'C@B16':>8} | {'A@B8':>8} {'B@B8':>8} {'C@B8':>8}")
    sens = {}
    for r in rows:
        line = []
        for b in (16, 8):
            pers, trans = split(hbm_items(r, b, 0.0))
            a, bb, c = pers + trans + resA, pers + trans + resB, pers + trans * factC
            sens[f"{r['depth']}x{r['width']}@B{b}"] = {"A_GiB": a / GiB, "B_GiB": bb / GiB, "C_GiB": c / GiB}
            line.append(f"{a / GiB:8.2f} {bb / GiB:8.2f} {c / GiB:8.2f}")
        print(f"{r['depth']}x{r['width']:>6} {line[0]} | {line[1]}")
    result["hbm_sensitivity_GiB"] = sens
    result["capacity_GiB"] = 24
    OUT_JSON.write_text(json.dumps(result, indent=1))
    print(f"\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()
