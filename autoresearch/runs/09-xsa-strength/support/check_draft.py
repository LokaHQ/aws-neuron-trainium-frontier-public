"""Check learned XSA using disposable CPU models and an instruction-level oracle."""

import importlib.util
import json
import sys
import tempfile
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from render_candidate import render

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


def load(name, path):
    """Import a standalone source with a dataclass-compatible module identity."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Tile:
    """Minimal CPU interpretation of the candidate's explicit NKI tile operations."""

    def __init__(self, array):
        self.array = array

    def __getitem__(self, key):
        return Tile(self.array[key])

    def ap(self, pattern, offset=0):
        flat = self.array.reshape(-1)
        return Tile(
            np.lib.stride_tricks.as_strided(
                flat[offset:],
                shape=tuple(n for _, n in pattern),
                strides=tuple(s * flat.itemsize for s, _ in pattern),
            )
        )


def value(x):
    return x.array if isinstance(x, Tile) else x


class ISA:
    """Interpret only the scalar/vector operations in the isolated XSA equations."""

    @staticmethod
    def tensor_tensor(dst, data1, data2, op):
        dst.array[...] = op(value(data1), value(data2))

    @staticmethod
    def tensor_scalar(dst, data, op0, operand0):
        dst.array[...] = op0(value(data), value(operand0))

    @staticmethod
    def scalar_tensor_tensor(dst, data, op0, operand0, op1, operand1):
        dst.array[...] = op1(op0(value(data), value(operand0)), value(operand1))

    @staticmethod
    def tensor_reduce(dst, data, op, axis, negate=False):
        assert op is np.add
        result = value(data).sum(axis=axis)
        dst.array[...] = -result if negate else result

    @staticmethod
    def activation_reduce(dst, data, op, reduce_op, reduce_res):
        assert reduce_op is np.add
        result = op(value(data))
        dst.array[...] = result
        reduce_res.array[...] = result.sum(axis=-1, keepdims=True)

    @staticmethod
    def reciprocal(dst, data):
        dst.array[...] = 1 / value(data)

    @staticmethod
    def activation(dst, data, op, scale):
        dst.array[...] = op(value(data)) * value(scale)


def instruction_oracle(source):
    """Execute the rendered kernel's XSA instructions against FP64 autograd."""
    p, h, nt, d = 128, 2, 2, 4
    nl = SimpleNamespace(
        ndarray=lambda shape, **kw: Tile(np.empty(shape, np.float32)),
        float32=np.float32,
        sbuf=None,
        multiply=np.multiply,
        add=np.add,
        maximum=np.maximum,
        greater_equal=np.greater_equal,
        square=np.square,
        copy=lambda x: x,
    )
    env = dict(nl=nl, nisa=ISA, _PM_P=p, VV_EPS=1e-24)
    section = source[source.index("    def gated_xsa_merge_fwd_pm(") :]
    start = section.index("                yt = y_sb.ap(")
    end = section.index("            nisa.dma_copy(dge_mode=", start)
    forward = textwrap.dedent(section[start:end])
    section = source[source.index("    def gated_xsa_merge_bwd_pm(") :]
    start = section.index("                yt = y_sb.ap(")
    end = section.index("            _pm_seq_store(dy_out", start)
    backward = textwrap.dedent(section[start:end])
    rng = np.random.default_rng(42)
    for gate in [0.0, 1.0, -0.45, 0.6]:
        for scale in [1.0, 0.0, 1e-14]:
            y = rng.normal(size=(p, h, nt, d)).astype(np.float32)
            v = (rng.normal(size=y.shape) * scale).astype(np.float32)
            g = rng.normal(size=(p, nt, h, d)).astype(np.float32)
            alpha = np.array([gate, gate * 0.7], np.float32)
            ys, vs = Tile(y.reshape(p, -1)), Tile(v.reshape(p, -1))
            out, dy, dv = (
                Tile(np.empty((p, nt * h * d), np.float32)) for _ in range(3)
            )
            da = Tile(np.empty((p, nt * h), np.float32))
            alpha_sb = Tile(np.broadcast_to(alpha, (p, h)))
            for t in range(nt):
                env.update(
                    o_sb=out,
                    y_sb=ys,
                    v_sb=vs,
                    do_sb=Tile(g.reshape(p, -1)),
                    dy_sb=dy,
                    dv_sb=dv,
                    da_sb=da,
                    alpha_sb=alpha_sb,
                    t=t,
                    H=h,
                    NT=nt,
                    D=d,
                    C=h * d,
                    hv=[[h * nt * d, p], [nt * d, h], [1, d]],
                )
                exec(forward, env)
                exec(backward, env)
            yt, vt, at = (
                torch.tensor(a, dtype=torch.float64, requires_grad=True)
                for a in [y, v, alpha]
            )
            coeff = (yt * vt).sum(-1, keepdim=True) / vt.square().sum(
                -1, keepdim=True
            ).clamp_min(1e-24)
            reference = yt - at.view(1, h, 1, 1) * coeff * vt
            gy, gv, ga = torch.autograd.grad(
                (reference * torch.tensor(g.transpose(0, 2, 1, 3))).sum(), (yt, vt, at)
            )
            torch.testing.assert_close(
                torch.from_numpy(out.array.reshape(p, nt, h, d).transpose(0, 2, 1, 3)),
                reference.float(),
                rtol=3e-6,
                atol=3e-6,
            )
            for got, expected in [
                (dy.array.reshape(y.shape), gy),
                (dv.array.reshape(y.shape), gv),
            ]:
                torch.testing.assert_close(
                    torch.from_numpy(got),
                    expected.float(),
                    rtol=2e-5,
                    atol=max(2e-5, 1e-6 * expected.abs().max().item()),
                )
            torch.testing.assert_close(
                torch.from_numpy(da.array.reshape(p, nt, h).sum((0, 1))),
                ga.float(),
                rtol=3e-5,
                atol=3e-5,
            )


def wrapper_check(module):
    """Exercise the actual autograd wrapper with disposable FP32 kernel stand-ins."""

    class Kernel:
        def __init__(self, function):
            self.function = function

        def __getitem__(self, grid):
            assert grid == 2
            return self.function

    def forward(y, v, alpha):
        coeff = (y * v).sum(-1, keepdim=True) / v.square().sum(
            -1, keepdim=True
        ).clamp_min(1e-24)
        mixed = y - alpha.view(1, -1, 1, 1) * coeff * v
        merged = mixed.transpose(1, 2).contiguous().flatten(2)
        return merged

    def backward(g, y, v, alpha):
        with torch.enable_grad():
            yt, vt = y.detach().requires_grad_(), v.detach().requires_grad_()
            # A separate per-token gate exposes the same partials as the kernel.
            at = (
                alpha.detach()
                .view(1, -1, 1)
                .expand(y.shape[:3])
                .clone()
                .requires_grad_()
            )
            coeff = (yt * vt).sum(-1, keepdim=True) / vt.square().sum(
                -1, keepdim=True
            ).clamp_min(1e-24)
            mixed = yt - at.unsqueeze(-1) * coeff * vt
            dm = (
                g
                .view(g.shape[0], g.shape[1], y.shape[1], y.shape[-1])
                .transpose(1, 2)
            )
            dy, dv, da = torch.autograd.grad(mixed, (yt, vt, at), dm)
        return dy, dv, da.transpose(1, 2).contiguous()

    module.gated_xsa_merge_fwd_pm = Kernel(forward)
    module.gated_xsa_merge_bwd_pm = Kernel(backward)
    for raw_value in [0.0, -0.5, 0.7]:
        torch.manual_seed(42)
        y, v = (torch.randn(2, 2, 3, 4, requires_grad=True) for _ in range(2))
        raw = torch.full((2,), raw_value, requires_grad=True)
        out = module._GatedXsaMergePM.apply(y, v, torch.tanh(raw))
        g = torch.randn_like(out)
        gradients = torch.autograd.grad(out, (y, v, raw), g)
        reference = (
            module.learned_exclusive_self_attention(y, v, raw)
            .transpose(1, 2)
            .contiguous()
            .flatten(2)
        )
        expected = torch.autograd.grad(reference, (y, v, raw), g)
        torch.testing.assert_close(out, reference, rtol=0, atol=0)
        for actual, correct in zip(gradients, expected):
            torch.testing.assert_close(actual, correct, rtol=3e-6, atol=3e-6)


def worker(rank, world, init_file, train_path):
    """Check the new replicated scalar parameters with real two-rank Gloo."""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method="file://" + init_file, rank=rank, world_size=world
    )
    original = dist.all_reduce

    def average(tensor, op, **kwargs):
        assert op == dist.ReduceOp.AVG and not kwargs
        original(tensor, op=dist.ReduceOp.SUM)
        tensor.div_(world)

    dist.all_reduce = average  # Explicit CPU-only adapter for Gloo's unsupported AVG.
    try:
        source = load("_xsa_distributed", Path(train_path))
        gate = torch.nn.Parameter(torch.zeros(2))
        ref = torch.nn.Parameter(gate.detach().clone())
        group = dict(
            kind="adamw",
            params=[gate],
            lr=source.SCALAR_LR,
            betas=(0.9, 0.95),
            eps=1e-10,
            weight_decay=0.0,
        )
        opt = source.AnvilAdamW([group])
        sync = source.make_gradient_sync(torch.nn.ParameterList([gate]), opt)
        expected = torch.optim.AdamW(
            [ref], lr=source.SCALAR_LR, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0
        )
        for step in range(4):
            # Produce the real gate derivative with rank-dependent logical inputs.
            torch.manual_seed(42 + rank + step * 2)
            y, v, g = (torch.randn(2, 2, 3, 4) for _ in range(3))
            (source.learned_exclusive_self_attention(y, v, gate) * g).sum().backward()
            mean = gate.grad.clone()
            original(mean, op=dist.ReduceOp.SUM)
            mean.div_(world)
            ref.grad = mean
            sync()
            opt.step()
            expected.step()
            torch.testing.assert_close(gate, ref, rtol=2e-6, atol=2e-6)
            for index, key in [(1, "exp_avg"), (2, "exp_avg_sq")]:
                torch.testing.assert_close(
                    group["_state"]["entries"][0][index],
                    expected.state[ref][key],
                    rtol=2e-6,
                    atol=2e-6,
                )
            opt.zero_grad(set_to_none=True)
            expected.zero_grad(set_to_none=True)
    finally:
        dist.all_reduce = original
        dist.destroy_process_group()


def dispatch_check(module):
    """Execute actual attention dispatch with inert Neuron I/O stubs on CPU."""
    assert module.ATTN_PM and not module.PROJ8_PM and module.QKV_FP8 and module.QKV_ROPE_FUSED
    config = module.GPTConfig(sequence_len=1024, n_embd=32, n_head=2, n_layer=9, vocab_size=128, xsa_last_n=3)
    attention = module.CausalSelfAttention(config, layer_idx=8)
    attention.use_nki_merge = True
    attention.use_fp8_qkv = True
    attention.rope_tables = (torch.zeros(128, 16), torch.zeros(128, 16))
    events = []
    q = torch.zeros(1, 2, 128, 16)
    names = ["_Fp8QkvRopePM", "_FastAttentionPM", "_GatedXsaMergePM", "_XsaMergePM", "_Proj8PM"]
    saved = {name: getattr(module, name) for name in names}
    def qkv(*args):
        events.append("qkv")
        return q, q, q
    def attend(*args):
        events.append("attention")
        return q
    def merge(y, v, alpha):
        events.append("learned_pm_merge")
        assert alpha.shape == (2,) and torch.equal(alpha, torch.zeros(2))
        return torch.zeros(1, 128, 32)
    def forbidden(*args):
        raise AssertionError("Unselected FP8 or fixed-strength merge branch executed")
    def project(y, w):
        events.append("parent_bf16_projection")
        return y
    module._Fp8QkvRopePM = SimpleNamespace(apply=qkv)
    module._FastAttentionPM = SimpleNamespace(apply=attend)
    module._GatedXsaMergePM = SimpleNamespace(apply=merge)
    module._XsaMergePM = module._Proj8PM = SimpleNamespace(apply=forbidden)
    attention.compiled_proj = project
    x = SimpleNamespace(shape=(1, 128, 32), device=SimpleNamespace(type="neuron"), reshape=lambda *args: None)
    try:
        assert attention.eager_forward(x, None, None).shape == (1, 128, 32)
        assert events == ["qkv", "attention", "learned_pm_merge", "parent_bf16_projection"], events
    finally:
        for name, value in saved.items():
            setattr(module, name, value)


def main():
    """Validate selected06parent without registering or launching a run."""
    torch.set_num_threads(2)
    draft = Path(__file__).resolve().parent
    for parent_id in ["06-norm-restore"]:
        parent_path = ROOT / "autoresearch/runs" / parent_id / "train.py"
        with tempfile.TemporaryDirectory(prefix="frontier-xsa-") as temporary:
            temp = Path(temporary)
            path = temp / "train.py"
            text = render(parent_path.read_text())
            path.write_text(text)
            instruction_oracle(text)
            mp.spawn(
                worker, args=(2, str(temp / "gloo"), str(path)), nprocs=2, join=True
            )
            base = load("_xsa_parent_" + parent_id.replace("-", "_"), parent_path)
            candidate = load("_xsa_candidate_" + parent_id.replace("-", "_"), path)
            wrapper_check(candidate)
            dispatch_check(candidate)
            torch.manual_seed(42)
            low_y, low_v = (torch.randn(2, 2, 3, 4).bfloat16() for _ in range(2))
            gate = torch.tensor([-0.5, 0.7])
            actual = candidate.learned_exclusive_self_attention(low_y, low_v, gate)
            yf, vf = low_y.double(), low_v.double()
            reference = (
                yf
                - torch.tanh(gate.double()).view(1, -1, 1, 1)
                * (
                    (yf * vf).sum(-1, keepdim=True)
                    / vf.square().sum(-1, keepdim=True).clamp_min(1e-24)
                )
                * vf
            )
            torch.testing.assert_close(
                actual.float(), reference.bfloat16().float(), rtol=0, atol=0
            )
            config = dict(
                sequence_len=1024,
                vocab_size=128,
                n_layer=9,
                n_head=2,
                n_embd=32,
                use_bigram_hash=False,
                xsa_last_n=3,
                use_smear=True,
                use_ortho_init=False,
                value_embeds=1,
            )
            models = []
            states = []
            for module in [base, candidate]:
                module.COMPUTE_DTYPE = module.compute_dtype_for(torch.device("cpu"))
                torch.manual_seed(42)
                model = module.GPT(module.GPTConfig(**config))
                model.init_weights()
                models.append(model)
                states.append(torch.random.get_rng_state())
            parent, model = models
            assert torch.equal(*states)
            for name, weight in parent.state_dict().items():
                assert torch.equal(weight, model.state_dict()[name]), name
            params = [
                (name, p)
                for name, p in model.named_parameters()
                if name.endswith("xsa_alpha")
            ]
            assert len(params) == 3 and all(
                p.shape == (2,) and p.count_nonzero() == 0 for _, p in params
            )
            optimizer = model.setup_optimizer()
            flattened = [p for group in optimizer.param_groups for p in group["params"]]
            assert (
                len(flattened)
                == len({id(p) for p in flattened})
                == len(list(model.parameters()))
            )
            for _, param in params:
                group = next(
                    g
                    for g in optimizer.param_groups
                    if any(p is param for p in g["params"])
                )
                assert (
                    group["lr"] == candidate.SCALAR_LR
                    and group["betas"] == (0.9, 0.95)
                    and group["weight_decay"] == 0
                )
            tokens = torch.tensor([[1, 2, 3, 4, 5, 6], [8, 9, 10, 11, 12, 13]])
            model(tokens, (tokens + 1) % 128).backward()
            assert all(
                p.grad is not None and torch.isfinite(p.grad).all() for _, p in params
            )
            # Parent output projections initialize to zero, so gate gradients are
            # zero on the first pass. Exercise the learned projection regime too.
            with torch.no_grad():
                for block in model.transformer.h:
                    block.attn.c_proj.weight.normal_(0, 0.01)
            model.zero_grad()
            model(tokens, (tokens + 1) % 128).backward()
            assert all(p.grad.abs().sum() > 0 for _, p in params)
            with torch.no_grad():
                for _, p in params:
                    p.copy_(torch.tensor([-0.4, 0.8]))
                altered = tokens.clone()
                altered[:, 4:] += 2
                torch.testing.assert_close(
                    model(tokens)[:, :4], model(altered)[:, :4], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    model(tokens[:1]), model(tokens)[:1], rtol=2e-6, atol=2e-6
                )
            checkpoint = temp / "tiny.pt"
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_config": candidate.asdict(model.config),
                },
                checkpoint,
            )
            restored = candidate.load_for_eval(str(checkpoint), torch.device("cpu"))
            assert torch.equal(model(tokens), restored(tokens))
            (temp / "inference.py").write_bytes(
                parent_path.with_name("inference.py").read_bytes()
            )
            probe = load(
                "_xsa_adapter_check",
                ROOT / "autoresearch/runs/00-baseline/support/check_phase2.py",
            )
            probe.TRAIN_PATH, probe.INFERENCE_PATH = path, temp / "inference.py"
            probe.main()
    evidence = {
        "status": "passed",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "parents": ["06-norm-restore"],
        "checks": [
            "Rendered XSA ISA equations interpreted on CPU vs FP64 autograd at gate0/1/negative/positive, regular/zero/clamped norms; fwd3e-6;dy/dv rtol2e-5 with atol max(2e-5,1e-6*reference max),da3e-5",
            "Actual eager_forward dispatch with inert Neuron I/O stubs reaches learned standalone PM merge then unchanged parent BF16 projection; guards require original flags",
            "Shared parent parameters and RNG exact; zero gate intentionally disables existing XSA sites initially",
            "Correct layer/head count, complete unique optimizer assignment and scalar group policy",
            "Actualtwo-rank Gloo learned gate gradients, rankAVG/referenceAdam weights and moments2e-6",
            "Actual autograd wrapper with FP32 stand-ins: dy/dv/raw-tanh chain and partial-gate reduction3e-6; PM DMA unmeasured",
            "Learned coefficients finite/nonzero gradients after nonzero output projections, causal/batch-invariant CPU logits, exact checkpoint roundtrip, official stateless adapter",
        ],
        "limitations": "Instruction oracle is a narrow NumPy interpretation, NOT NKI simulator or compiler/device validation. PM DMA/partition addressing are not interpreted; BF16 projection remains original parent code. Device compilation/gradient/rankhash/peakmemory/speed/quality unmeasured. Gloo AVG uses SUM/world. Registered-source checks needed after parent selection.",
    }
    (draft / "local-checks.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print("Learnable XSA draft CPU checks: PASS")


if __name__ == "__main__":
    main()
