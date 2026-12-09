"""Interpret actual prefix CE instructions and exercise CPU training/inference."""

import ast
import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from render_candidate import render

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


def cast(a, dtype):
    a = np.asarray(a)
    if dtype == "bf16":
        return torch.as_tensor(a.copy(), dtype=torch.float32).bfloat16().float().numpy()
    return a.astype(np.int32 if dtype == "i32" else np.float32)


class Tile:
    """Logical access-pattern storage; this does not model device scheduling."""

    def __init__(self, data, dtype="f32", storage=None, indices=None, writes=None):
        self.dtype = dtype
        self.storage = np.asarray(data).reshape(-1) if storage is None else storage
        self.indices = (
            np.arange(np.asarray(data).size).reshape(np.asarray(data).shape)
            if indices is None
            else indices
        )
        self.writes = writes
        self.shape = self.indices.shape

    @property
    def array(self):
        return self.storage[self.indices]

    def __getitem__(self, key):
        return Tile(
            np.empty(self.indices[key].shape),
            self.dtype,
            self.storage,
            self.indices[key],
            self.writes,
        )

    def reshape(self, shape):
        return Tile(
            np.empty(shape),
            self.dtype,
            self.storage,
            self.indices.reshape(shape),
            self.writes,
        )

    def ap(self, pattern, offset=0, vector_offset=None, indirect_dim=None):
        shape = tuple(n for _, n in pattern)
        index = np.full(shape, offset, dtype=np.int64)
        for axis, (stride, n) in enumerate(pattern):
            if vector_offset is not None and axis == indirect_dim:
                index += np.broadcast_to(vector_offset.array.astype(np.int64), shape)
            else:
                view = [1] * len(shape)
                view[axis] = n
                index += stride * np.arange(n).reshape(view)
        assert index.min() >= 0 and index.max() < self.indices.size
        return Tile(
            np.empty(shape),
            self.dtype,
            self.storage,
            self.indices.reshape(-1)[index],
            self.writes,
        )


def val(a):
    return a.array if isinstance(a, Tile) else a


class Language:
    bfloat16, float32, int32 = "bf16", "f32", "i32"
    shared_hbm, sbuf = "hbm", "sbuf"
    add, subtract, multiply, divide = "add", "subtract", "multiply", "divide"
    equal, exp, tanh, log = "equal", "exp", "tanh", "log"
    static_range = staticmethod(range)

    def __init__(self):
        self.pid = 0

    def ndarray(self, shape, dtype, buffer):
        a = np.full(shape, np.nan, dtype=np.float64)
        return Tile(
            a,
            dtype,
            writes=np.zeros(a.size, dtype=np.int32) if buffer == "hbm" else None,
        )

    def program_ndim(self):
        return 1

    def num_programs(self, axes):
        assert axes == 0
        return 2

    def program_id(self, axis):
        assert axis == 0
        return self.pid


class ISA:
    @staticmethod
    def store(dst, data):
        data = cast(data, dst.dtype)
        assert np.isfinite(data).all(), "Uninitialized/nonfinite instruction operand"
        dst.storage[dst.indices] = data
        if dst.writes is not None:
            dst.writes[dst.indices] += 1

    @staticmethod
    def operation(op, a, b):
        return {
            "add": np.add,
            "subtract": np.subtract,
            "multiply": np.multiply,
            "divide": np.divide,
            "equal": np.equal,
        }[op](val(a), val(b))

    def dma_copy(self, dst, src):
        self.store(dst, val(src))

    tensor_copy = dma_copy

    def memset(self, dst, value):
        self.store(dst, np.full(dst.shape, value))

    def iota(self, dst, pattern, offset=0, channel_multiplier=0):
        a = np.full(dst.shape, offset, dtype=np.float32)
        a += np.arange(dst.shape[0])[:, None] * channel_multiplier
        for axis, (stride, size) in enumerate(pattern, start=1):
            shape = [1] * len(dst.shape)
            shape[axis] = size
            a += np.arange(size).reshape(shape) * stride
        self.store(dst, a)

    def tensor_tensor(self, dst, data1, data2, op):
        self.store(dst, self.operation(op, data1, data2))

    def tensor_scalar(
        self,
        dst,
        data,
        op0,
        operand0,
        op1=None,
        operand1=None,
        reverse0=False,
        reverse1=False,
    ):
        a = (
            self.operation(op0, operand0, data)
            if reverse0
            else self.operation(op0, data, operand0)
        )
        if op1 is not None:
            a = (
                self.operation(op1, operand1, a)
                if reverse1
                else self.operation(op1, a, operand1)
            )
        self.store(dst, a)

    def scalar_tensor_tensor(
        self, dst, data, op0, operand0, op1, operand1, reverse0=False, reverse1=False
    ):
        assert np.isscalar(operand0) or operand0.shape == (data.shape[0], 1)
        assert operand1.shape == data.shape
        self.tensor_scalar(dst, data, op0, operand0, op1, operand1, reverse0, reverse1)

    def activation(self, dst, op, data, scale=1, bias=0):
        self.store(
            dst,
            {"exp": np.exp, "tanh": np.tanh, "log": np.log}[op](
                val(data) * val(scale) + val(bias)
            ),
        )

    def activation_reduce(self, dst, op, data, reduce_op, reduce_res, scale=1, bias=0):
        assert op == "exp" and reduce_op == "add"
        a = np.exp(val(data) * val(scale) + val(bias))
        self.store(dst, a)
        self.store(reduce_res, a.sum(-1, keepdims=True))

    def tensor_reduce(self, dst, op, data, axis, keepdims):
        assert op == "add"
        self.store(dst, val(data).sum(axis, keepdims=keepdims))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def instruction_checks(text, module):
    """Execute extracted actual parent helpers and cloned kernels with a CPU ISA."""
    language, isa = Language(), ISA()
    tree = ast.parse(text)
    nodes = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef)
        and (
            n.name == "softcap_ce_fwd"
            or n.name.startswith("_ce2")
            or n.name.startswith("_prefix_ce")
            or n.name.startswith("softcap_prefix_")
        )
    ]
    env = dict(
        nl=language,
        nisa=isa,
        nki=SimpleNamespace(jit=lambda f: f),
        _ce2_P_TILE=128,
        _ce2_DEFAULT_CAP=15,
        _ce2_DEFAULT_CHUNK=256,
        LOGIT_SOFTCAP=module.LOGIT_SOFTCAP,
    )
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), "<actual-prefix-ce>", "exec"),
        env,
    )

    def launch(name, *args):
        if name == "softcap_prefix_ce_fwd":
            z, y, aux, valid, weight, cap, chunk, mode = args
            primary, lse = launch("softcap_ce_fwd", z, y, cap, chunk, mode)
            (combined,) = launch(
                "softcap_prefix_aux_fwd", z, aux, valid, weight, primary, lse, cap
            )
            if float(weight.array[0]) == 0:
                assert np.array_equal(combined.array, primary.array), (
                    "Zero-weight parent loss must be exact"
                )
            return combined, lse
        parts = []
        for pid in range(2):
            language.pid = pid
            result = env[name](*args)
            parts.append(result if isinstance(result, tuple) else (result,))
        merged = []
        for i in range(len(parts[0])):
            tiles = [part[i] for part in parts]
            counts = sum(t.writes for t in tiles)
            assert (counts == 1).all(), "Missing/duplicate LNC2 output ownership"
            arrays = [np.where(t.writes.reshape(t.shape), t.array, 0) for t in tiles]
            merged.append(Tile(sum(arrays), tiles[0].dtype))
        return tuple(merged)

    generator = torch.Generator().manual_seed(19)
    observations = []
    for rows, columns in [(256, 512), (384, 768)]:
        for case in ["random", "saturated", "missing", "duplicate"]:
            z = (
                torch.randn(rows, columns, generator=generator)
                .mul(35 if case == "saturated" else 4)
                .bfloat16()
            )
            y = torch.randint(columns, (rows,), generator=generator)
            a = torch.randint(columns, (rows,), generator=generator)
            mask = torch.arange(rows) % 3 != 0
            if case == "missing":
                mask[:] = False
            if case == "duplicate":
                a.copy_(y)
            for w in [0, 0.125, 0.25]:
                args = [
                    Tile(z.float().numpy(), "bf16"),
                    Tile(y.numpy(), "i32"),
                    Tile(a.numpy(), "i32"),
                    Tile(mask.float().numpy()),
                    Tile(np.array([w])),
                ]
                losses, lse = launch(
                    "softcap_prefix_ce_fwd", *args, module.LOGIT_SOFTCAP, 256, "tanh"
                )
                if w == 0:
                    # Detect a repair that still recomputes rather than reads the
                    # original primary result, including arbitrary rounding bits.
                    sentinel = Tile(
                        losses.array
                        + np.linspace(0.0001, 0.0002, rows).reshape(rows, 1)
                    )
                    (unchanged,) = launch(
                        "softcap_prefix_aux_fwd",
                        args[0],
                        args[2],
                        args[3],
                        args[4],
                        sentinel,
                        lse,
                        module.LOGIT_SOFTCAP,
                    )
                    assert np.array_equal(unchanged.array, cast(sentinel.array, "f32"))
                (dz,) = launch(
                    "softcap_prefix_ce_bwd",
                    *args,
                    lse,
                    Tile(np.array([1 / rows])),
                    module.LOGIT_SOFTCAP,
                    256,
                )
                zr = z.double().requires_grad_()
                c = module.LOGIT_SOFTCAP * torch.tanh(zr / module.LOGIT_SOFTCAP)
                lr = F.cross_entropy(c, y, reduction="none")
                lr = lr + w * mask * F.cross_entropy(c, a, reduction="none")
                lr.mean().backward()
                torch.testing.assert_close(
                    torch.from_numpy(losses.array[:, 0]).float(),
                    lr.detach().float(),
                    rtol=3e-6,
                    atol=5e-6,
                )
                torch.testing.assert_close(
                    torch.from_numpy(dz.array).float(),
                    zr.grad.float().bfloat16().float(),
                    rtol=0.008,
                    atol=2e-6 / rows,
                )
                observations.append(
                    {
                        "shape": [rows, columns],
                        "case": case,
                        "weight": w,
                        "loss_max_absolute": float(
                            np.max(np.abs(losses.array[:, 0] - lr.detach().numpy()))
                        ),
                    }
                )

    class Kernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            assert grid == 2

            def call(*args, **kwargs):
                arrays = []
                for a in args:
                    if isinstance(a, torch.Tensor):
                        dtype = (
                            "bf16"
                            if a.dtype == torch.bfloat16
                            else "i32"
                            if a.dtype == torch.int32
                            else "f32"
                        )
                        arrays.append(Tile(a.detach().float().numpy(), dtype))
                    else:
                        arrays.append(a)
                if "mode" in kwargs:
                    kwargs.pop("chunk", None)
                    arrays.extend([256, kwargs.pop("mode")])
                assert not kwargs
                result = launch(self.name, *arrays)
                tensors = tuple(
                    torch.from_numpy(t.array.copy()).to(
                        torch.bfloat16 if t.dtype == "bf16" else torch.float32
                    )
                    for t in result
                )
                return tensors if len(tensors) > 1 else tensors[0]

            return call

    module.softcap_ce_fwd = Kernel("softcap_ce_fwd")
    module.softcap_prefix_aux_fwd = Kernel("softcap_prefix_aux_fwd")
    module.softcap_prefix_ce_bwd = Kernel("softcap_prefix_ce_bwd")
    z = torch.randn(384, 768, generator=generator).mul(5).bfloat16().requires_grad_()
    y = torch.arange(384).int()
    table = torch.arange(768).int() // 2
    table[::3] = -1
    table[1::4] = torch.arange(768).int()[1::4]  # Coincident correction columns.
    w = torch.tensor([0.25])
    actual = module.prefix_objective(z, y, table, w, native=True)
    w.zero_()  # Backward must use its saved coefficient, not the next step's tensor.
    actual.backward()
    zr = z.detach().double().requires_grad_()
    capped = module.LOGIT_SOFTCAP * torch.tanh(zr / module.LOGIT_SOFTCAP)
    expected = (
        F.cross_entropy(capped, y.long())
        + 0.25
        * F.cross_entropy(
            capped, table[y.long()].long(), reduction="sum", ignore_index=-1
        )
        / y.numel()
    )
    expected.backward()
    torch.testing.assert_close(actual, expected.float(), rtol=3e-6, atol=5e-6)
    torch.testing.assert_close(
        z.grad.float(),
        zr.grad.float().bfloat16().float(),
        rtol=0.008,
        atol=2e-6 / y.numel(),
    )
    return observations


def worker(rank, init_file, path):
    """Compare actual two-rank synchronization/Adam to a full-batch reference."""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method="file://" + init_file, rank=rank, world_size=2
    )
    original_reduce = dist.all_reduce

    def average(tensor, op, **kwargs):
        assert op == dist.ReduceOp.AVG and not kwargs
        original_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor.div_(2)

    dist.all_reduce = average
    try:
        source = load("_prefix_distributed", Path(path))
        torch.manual_seed(42)
        model = torch.nn.Linear(16, 512, bias=False)
        group = dict(
            kind="adamw",
            params=[model.weight],
            lr=0.01,
            betas=(0.9, 0.95),
            eps=1e-10,
            weight_decay=0.001,
        )
        optimizer = source.AnvilAdamW([group])
        synchronize = source.make_gradient_sync(model, optimizer)
        reference = torch.nn.Parameter(model.weight.detach().clone())
        ref_optimizer = torch.optim.AdamW(
            [reference],
            lr=0.01,
            betas=(0.9, 0.95),
            eps=1e-10,
            weight_decay=0.001,
            foreach=False,
        )
        generator = torch.Generator().manual_seed(99)
        table = torch.arange(512).int() // 2
        table[::5] = -1
        for coefficient in [0.25, 0.125, 0.0]:
            x = torch.randn(2, 128, 16, generator=generator)
            y = torch.randint(512, (2, 128), generator=generator)
            optimizer.zero_grad(set_to_none=True)
            ref_optimizer.zero_grad(set_to_none=True)
            source.prefix_objective(
                model(x[rank]), y[rank], table, torch.tensor([coefficient])
            ).backward()
            synchronize()
            source.prefix_objective(
                F.linear(x.reshape(-1, 16), reference),
                y.reshape(-1),
                table,
                torch.tensor([coefficient]),
            ).backward()
            torch.testing.assert_close(
                model.weight.grad, reference.grad, rtol=2e-6, atol=2e-6
            )
            optimizer.step()
            ref_optimizer.step()
            torch.testing.assert_close(model.weight, reference, rtol=2e-6, atol=2e-6)
            for index, key in [(1, "exp_avg"), (2, "exp_avg_sq")]:
                torch.testing.assert_close(
                    group["_state"]["entries"][0][index],
                    ref_optimizer.state[reference][key],
                    rtol=2e-6,
                    atol=2e-6,
                )
    finally:
        dist.all_reduce = original_reduce
        dist.destroy_process_group()


def cpu_model_checks(module, parent, folder):
    """Check wrapper gradients and unchanged checkpoint/inference behavior."""
    parent.COMPUTE_DTYPE = module.COMPUTE_DTYPE = torch.float32
    config = parent.GPTConfig(
        sequence_len=16, vocab_size=512, n_layer=9, n_head=8, n_embd=128, value_embeds=1
    )
    torch.manual_seed(42)
    control = parent.GPT(config)
    control.init_weights()
    config2 = module.GPTConfig(**vars(config))
    torch.manual_seed(42)
    model = module.GPT(config2)
    model.init_weights()
    rng = torch.random.get_rng_state().clone()
    model.load_state_dict(control.state_dict(), strict=True)
    ids = torch.arange(32).reshape(2, 16)
    expected = control(ids)
    assert torch.equal(expected, model(ids))
    table = torch.arange(512, dtype=torch.int32) // 2
    table[::5] = -1
    model.prefix_table, model.prefix_weight = table, torch.tensor([0.25])
    assert torch.equal(expected, model(ids))
    y = ids.roll(-1, -1)
    logits = model(ids)
    loss = model(ids, y)
    primary = F.cross_entropy(logits.reshape(-1, 512), y.reshape(-1))
    auxiliary = (
        F.cross_entropy(
            logits.reshape(-1, 512),
            table[y].reshape(-1).long(),
            ignore_index=-1,
            reduction="sum",
        )
        / y.numel()
    )
    torch.testing.assert_close(loss, primary + 0.25 * auxiliary)
    loss.backward()
    assert model.lm_head.weight.grad.abs().sum() > 0
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    assert torch.equal(rng, torch.random.get_rng_state())
    # Zero coefficient retains the parent's objective and common gradients.
    model.zero_grad(set_to_none=True)
    control.zero_grad(set_to_none=True)
    model.prefix_weight.zero_()
    model(ids, y).backward()
    control(ids, y).backward()
    for (name, p), (_, q) in zip(model.named_parameters(), control.named_parameters()):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, rtol=2e-6, atol=2e-6, msg=name)
    checkpoint = folder / "prefix.pt"
    module.save_checkpoint(checkpoint, model, {})
    restored = module.load_for_eval(str(checkpoint), torch.device("cpu"))
    assert restored.prefix_table is None and restored.prefix_weight is None
    assert torch.equal(model(ids), restored(ids))
    adapter_path = folder / "inference.py"
    train_path = folder / "train.py"
    train_path.write_text(Path(module.__file__).read_text())
    adapter_path.write_bytes(
        (ROOT / "autoresearch/runs/06-norm-restore/inference.py").read_bytes()
    )
    checks = load(
        "_prefix_official_checks",
        ROOT / "autoresearch/runs/00-baseline/support/check_phase2.py",
    )
    checks.TRAIN_PATH, checks.INFERENCE_PATH = train_path, adapter_path
    checks.main()


def main():
    torch.set_num_threads(1)
    source = Path(__file__).resolve().parent
    receipts = []
    with tempfile.TemporaryDirectory(prefix="frontier-prefix-cpu-") as directory:
        folder = Path(directory)
        for parent_name in ["06-norm-restore", "14-ngram-embeddings"]:
            base = ROOT / "autoresearch/runs" / parent_name / "train.py"
            original = base.read_text()
            candidate = render(original)
            path = folder / (parent_name + ".py")
            path.write_text(candidate)
            # Existing kernel/optimizer/inference semantics are bytecode-AST identical.
            names = [
                "softcap_ce_fwd",
                "softcap_ce_bwd",
                "_SoftcapCE",
                "setup_optimizer",
                "load_for_eval",
            ]
            for name in names:
                a = next(
                    n
                    for n in ast.walk(ast.parse(original))
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name
                )
                b = next(
                    n
                    for n in ast.walk(ast.parse(candidate))
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name
                )
                assert ast.dump(a) == ast.dump(b), name
            module = load("_prefix_" + parent_name.replace("-", "_"), path)
            parent = load("_prefix_parent_" + parent_name.replace("-", "_"), base)
            cpu_model_checks(module, parent, folder)
            observations = instruction_checks(candidate, module)
            mp.spawn(
                worker,
                args=(str(folder / ("gloo-" + parent_name)), str(path)),
                nprocs=2,
                join=True,
            )
            receipts.append(
                {
                    "parent": parent_name,
                    "render_sha256": hashlib.sha256(candidate.encode()).hexdigest(),
                    "instruction_cases": len(observations),
                    "max_loss_absolute": max(
                        x["loss_max_absolute"] for x in observations
                    ),
                }
            )
    output = {
        "status": "passed-CPU-only",
        "variants": receipts,
        "checks": [
            "Actual original forward plus separate auxiliary instructions/address/ownership vsFP64; exact zero-weight arbitrary parent-result passthrough; weight0/.125/.25, invalid/duplicate targets, saturating logits, uneven LNC2tile shards",
            "Unchanged original kernels/optimizer/load_for_eval AST; initial sharedweights/RNG/logits",
            "Actual autograd wrapper with interpreted kernel launches, masked/duplicate corrections and saved runtime coefficient",
            "Actual two-rank Gloo SUM/world synchronization, full-batch gradient and reference Adam weights/moments at three coefficients",
            "Actual CPU model loss/common-gradient weightzero/checkpoint and official inference checks",
        ],
        "limitations": "NumPy instruction interpreter is not NKI simulation or device compilation; native fullshape/device gradients/rankhash/memory/speed/quality unmeasured",
    }
    (source / "draft-checks.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
