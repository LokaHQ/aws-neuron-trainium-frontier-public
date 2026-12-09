"""Device engine-utilization profiles of run 82's NKI kernels at training shapes (one LNC2 core).

Usage (repository root, native venv, device idle; writes under OUT):
    python3 autoresearch/runs/82-mega-fused/support/kernel_profile82.py OUT [KERNEL ...]
Each kernel is compiled to a NEFF on the CPU exactly as torch_neuronx does (TorchNeuronNKIKernelV3 with
LNC 2, the 19-head-fused compile_check path), then `neuron-explorer capture` runs it on core 0 (3 executions,
the 3rd profiled) and `view --output-format summary-json` gives total and per-engine active time.
Inputs are zeros of the training shapes (16 x 1024 rows, width 1536, MLP 4608, 12 heads of 128).
Unscored diagnostic: no training, checkpoint or scorer.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from dataclasses import fields, replace
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]
B, T, C, H, NH, D = 16, 1024, 1536, 4608, 12, 128
M = B * T
bf, f32 = torch.bfloat16, torch.float32
z = lambda *s, dt=bf: torch.zeros(*s, dtype=dt)  # noqa: E731

CASES = {
    "mlp8_fwd_y": lambda: (z(M, C), z(M, C), z(H, C), z(C, H), z(4, dt=f32)),
    "mlp8_hidden": lambda: (z(M, C), z(H, C), z(4, dt=f32)),
    "mlp8_bwd_lean": lambda: (z(M, C), z(M, H), z(H, C), z(C, H), z(4, dt=f32)),
    "lin8rope_fwd_pm": lambda: (z(M, C), z(3 * C, C), z(2, dt=f32), z(T, D), z(T, D), None, None),
    "lin8_bwd_v": lambda: (z(M, 3 * C), z(3 * C, C), z(2, dt=f32)),
    "ropenorm_bwd2_pm": lambda: (z(B, NH, T, D), z(B, NH, T, D), z(B, NH, T, D), z(B, NH, T, D), z(B, NH, T, D),
                                 z(T, D), z(T, D), z(M, 2 * NH, dt=f32)),
    "fa_attn_fwd_pm": lambda: (z(B * NH, T, D), z(B * NH, T, D), z(B * NH, T, D), 0.1875),
    "fa_attn_bwd_pm2": lambda: (z(B * NH, T, D), z(B * NH, T, D), z(B * NH, T, D), z(B * NH, T, D), z(B * NH, T, D),
                                z(B * NH, T, dt=f32), 0.1875, z(B * NH, D, T), z(B * NH, D, T), z(B * NH, D, T)),
    "proj_pm_fwd": lambda: (z(B, NH, T, D), z(C, C)),
    "proj_addnorm_pm_fwd": lambda: (z(B, NH, T, D), z(C, C), z(M, C)),
    "proj_pm_bwd": lambda: (z(M, C), z(B, NH, T, D), z(C, C)),
    "mix_norm_fwd": lambda: (z(M, C), z(M, C), z(M, C), z(2, dt=f32)),
    "add_norm_fwd": lambda: (z(M, C), z(M, C)),
    "add_norm_bwd3": lambda: (z(M, C), z(M, C), z(M, C), z(M, 1, dt=f32)),
    "tp_pe": lambda: (z(M, H),),          # bench_transpose.py
    "tp_dma": lambda: (z(M, H),),
}


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def compile_neff(kernel, args, work: Path) -> Path:
    from nki.compiler.ncc_driver import compile_bir_to_neff
    from torch_neuronx.nki_kernel import TorchNeuronNKIKernelV3, _convert_torch_input
    k = kernel[2]
    kf = {f.name: getattr(k, f.name) for f in fields(k) if f.name not in ("func", "target")}
    v3 = TorchNeuronNKIKernelV3(k.func, **kf, target="trn2")
    names = list(__import__("inspect").signature(k.func).parameters)
    kwargs = dict(zip(names, args))
    opts = replace(v3._compile_opts(), artifacts_dir=str(work), output_path=str(work / "kernel.neff"))
    converted = {n: _convert_torch_input(v, n) for n, v in kwargs.items()}
    nir = v3._cached_compile_to_bir(frontend=v3._frontend_cls(enable_backend_opt=v3._enable_backend_opt),
                                    inputs=converted, compile_opts=opts)
    compile_bir_to_neff(opts, nir, input_arrays=[], argument_names=[x.name for x in nir.descriptor.input_specs],
                        output_arg_names=[x.name for x in nir.descriptor.output_specs])
    return next(work.rglob("*.neff"))


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("NEURON_RT_VISIBLE_CORES", "")
    t = load("candidate82", RUN / "train.py")
    wanted = sys.argv[2:] or list(CASES)
    env = dict(os.environ, NEURON_RT_VISIBLE_CORES="0", NEURON_LOGICAL_NC_CONFIG="2")
    results = {}
    for name in wanted:
        work = out / name
        work.mkdir()
        t0 = time.time()
        try:
            kernel = getattr(t, name, None) or getattr(load("bench_transpose", RUN / "support/bench_transpose.py"), name)
            neff = compile_neff(kernel, CASES[name](), work)
        except Exception as exc:  # report and continue with the other kernels
            results[name] = {"error": f"compile: {exc!r}"[-600:]}
            print(json.dumps({name: results[name]}), flush=True)
            continue
        ntff = work / "profile.ntff"
        cap = subprocess.run(["neuron-explorer", "capture", "-n", str(neff), "-s", str(ntff), "--num-exec", "3",
                              "--profile-nth-exec", "3"], env=env, capture_output=True, text=True, timeout=600)
        (work / "capture.log").write_text(cap.stdout + cap.stderr)
        ntffs = sorted(work.glob("*.ntff"), key=lambda p: p.stat().st_mtime)
        if cap.returncode or not ntffs:
            results[name] = {"error": f"capture rc={cap.returncode}: {(cap.stdout + cap.stderr)[-400:]}"}
            print(json.dumps({name: results[name]}), flush=True)
            continue
        view = subprocess.run(["neuron-explorer", "view", "-n", str(neff), "-s", str(ntffs[-1]),
                               "--output-format", "summary-json", "--disable-ui"], capture_output=True, text=True,
                              timeout=600)
        (work / "summary.json").write_text(view.stdout)
        try:
            v = next(iter(json.loads(view.stdout).values()))
        except Exception as exc:
            results[name] = {"error": f"view: {exc!r} {view.stderr[-300:]}"}
            print(json.dumps({name: results[name]}), flush=True)
            continue
        ms = lambda k: round(v.get(k, 0) * 1e3, 3)  # noqa: E731
        results[name] = {"total_ms": ms("total_time"), "pe_ms": ms("tensor_engine_active_time"),
                         "act_ms": ms("scalar_engine_active_time"), "dve_ms": ms("vector_engine_active_time"),
                         "pool_ms": ms("gpsimd_engine_active_time"), "dma_ms": ms("dma_active_time"),
                         "seconds": round(time.time() - t0, 1)}
        print(json.dumps({name: results[name]}), flush=True)
    (out / "result.json").write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
