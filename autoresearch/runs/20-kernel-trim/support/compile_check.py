"""Compile NKI kernels exactly as torch_neuronx does (kernel[lnc].dump_config), CPU only, no device."""
import json
import sys
import time
import traceback
import torch
import torch_neuronx  # noqa: F401  (registers the torch frontend for nki.jit kernels)
import nki
import nki.isa as nisa
import nki.language as nl
from dataclasses import fields
from torch_neuronx.nki_kernel import TorchNeuronNKIKernelV3, _convert_torch_input
import os
import tempfile
from dataclasses import replace
from nki.compiler.ncc_driver import compile_bir_to_neff
NEFF = os.environ.get("CHECK_NEFF") == "1"

ns = dict(nki=nki, nl=nl, nisa=nisa, _NKI_AVAILABLE=True, torch=torch)
for path in sys.argv[1].split(","):
    src = open(path).read()
    exec(compile(src if not src.startswith("    ") else "if True:\n" + src, path, "exec"), ns)
DT = {"bf16": torch.bfloat16, "f32": torch.float32, "i32": torch.int32}
out = []
for case in json.loads(sys.argv[2]):
    args = {k: (torch.zeros(v[0], dtype=DT[v[1]]) if isinstance(v, list) else v) for k, v in case["inputs"].items()}
    t = time.time()
    try:
        k = ns[case["kernel"]][2]
        kf = {f.name: getattr(k, f.name) for f in fields(k) if f.name not in ("func", "target")}
        v3 = TorchNeuronNKIKernelV3(k.func, **kf, target="trn2")
        if not NEFF:
            v3.dump_config(**args)
        else:
            work = tempfile.mkdtemp(prefix="nkichk_", dir=os.path.expanduser("~/claude-scratch"))
            opts = replace(v3._compile_opts(), artifacts_dir=work, output_path=os.path.join(work, "kernel.neff"))
            converted = {n: _convert_torch_input(v, n) for n, v in args.items()}
            nir = v3._cached_compile_to_bir(frontend=v3._frontend_cls(enable_backend_opt=v3._enable_backend_opt),
                                            inputs=converted, compile_opts=opts)
            compile_bir_to_neff(opts, nir, input_arrays=[], argument_names=[x.name for x in nir.descriptor.input_specs],
                                output_arg_names=[x.name for x in nir.descriptor.output_specs])
            case["work"] = work
        out.append({"kernel": case["kernel"], "ok": True, "seconds": round(time.time() - t, 1), "work": case.get("work")})
    except Exception as exc:
        msg = "".join(traceback.format_exception_only(exc))
        out.append({"kernel": case["kernel"], "ok": False, "error": msg[-800:]})
print(json.dumps(out, indent=1))
if os.environ.get("CHECK_OUT"):
    open(os.environ["CHECK_OUT"], "w").write(json.dumps(out))
