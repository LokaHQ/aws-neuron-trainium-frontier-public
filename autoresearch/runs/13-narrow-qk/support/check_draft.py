"""Check narrow-QK CPU architecture, autograd wiring and sharded optimizer contracts."""

import ast
import hashlib
import importlib.util
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from render_candidate import render

ROOT = Path(__file__).resolve().parents[4]
DRAFT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def load(name, path):
    """Load disposable source under an isolated module identity."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def analytic_check(source):
    """Compare 96-lane RMS/rotary/padding and VE derivatives against FP64."""
    generator = torch.Generator().manual_seed(42)
    config = source.GPTConfig(
        vocab_size=128,
        n_layer=9,
        n_head=8,
        n_embd=1024,
        sequence_len=512,
        value_embeds=1,
    )
    attention = source.CausalSelfAttention(config, 0)
    assert attention.c_qk.weight.shape == (1536, 1024)
    assert attention.c_v.weight.shape == (1024, 1024)
    for parameter in attention.parameters():
        parameter.data.normal_(0, 0.03, generator=generator)
    attention.ve_lambdas.data.copy_(torch.tensor([0.4, 0.6]))
    angles = torch.arange(5)[:, None] * torch.pow(
        100000.0, -torch.arange(0, 96, 2) / 96.0
    )
    cos = torch.cat((angles.cos(), angles.cos()), -1)[None, :, None, :]
    sin = torch.cat((angles.sin(), -angles.sin()), -1)[None, :, None, :]
    x = torch.randn(2, 5, 1024, generator=generator, requires_grad=True)
    ve = torch.randn(2, 5, 1024, generator=generator, requires_grad=True)
    output = attention.eager_preamble(x, cos, sin, ve)
    upstream = [torch.randn(a.shape, generator=generator) for a in output]
    variables = [
        x,
        attention.c_qk.weight,
        attention.c_v.weight,
        ve,
        attention.ve_lambdas,
    ]
    gradients = torch.autograd.grad(output, variables, upstream)
    reference = [a.detach().double().requires_grad_() for a in variables]
    rx, qkw, vw, rve, lam = reference
    projected = (rx @ qkw.T).reshape(2, 5, 16, 96)
    first, second = projected.chunk(2, -1)
    co, si = cos.double(), sin.double()
    rotated = torch.cat((first, second), -1) * co + torch.cat((second, first), -1) * si
    normalized = rotated / torch.sqrt(
        rotated.square().mean(-1, keepdim=True) + torch.finfo(torch.float32).eps
    )
    padded = F.pad(normalized, (0, 32)).transpose(1, 2)
    values = (lam[0] * (rx @ vw.T) + lam[1] * rve).reshape(2, 5, 8, 128).transpose(1, 2)
    expected = (*padded.chunk(2, 1), values)
    ref_gradients = torch.autograd.grad(
        expected, reference, [a.double() for a in upstream]
    )
    for actual, target in zip((*output, *gradients), (*expected, *ref_gradients)):
        torch.testing.assert_close(actual.double(), target, rtol=2e-5, atol=2e-5)
    assert torch.count_nonzero(output[0][..., 96:]) == 0
    assert torch.count_nonzero(output[1][..., 96:]) == 0
    assert all(torch.isfinite(a).all() and a.abs().sum() > 0 for a in gradients)


def model_check(source, temporary):
    """Check shapes, deterministic fresh initialization, optimizer registration and checkpoint."""
    config = source.GPTConfig(
        sequence_len=1024,
        vocab_size=128,
        n_layer=9,
        n_head=2,
        n_embd=32,
        use_bigram_hash=False,
        xsa_last_n=3,
        use_smear=True,
        use_ortho_init=True,
        value_embeds=1,
    )
    models = []
    for _ in range(2):
        torch.manual_seed(42)
        model = source.GPT(config)
        model.init_weights()
        models.append(model)
    model, repeat = models
    for key, value in model.state_dict().items():
        assert torch.equal(value, repeat.state_dict()[key]), key
    # No parent-RNG or initial-logit equivalence claim: Q/K shapes intentionally change.
    for block in model.blocks:
        qk, v = block.attn.c_qk.weight, block.attn.c_v.weight
        assert qk.shape == (48, 32) and v.shape == (32, 32)
        for q_or_k in qk.chunk(2):
            torch.testing.assert_close(
                q_or_k @ q_or_k.T, torch.eye(24), rtol=2e-5, atol=2e-5
            )
    optimizer = model.setup_optimizer()
    owners = {
        id(p): (group, split)
        for group in optimizer._anvil_groups
        for p, split in zip(group["params"], group["splits"])
    }
    assert len(owners) == 45
    for block in model.blocks:
        for parameter, shape, split in (
            (block.attn.c_qk.weight, (24, 32), 2),
            (block.attn.c_v.weight, (32, 32), 1),
        ):
            group, actual_split = owners[id(parameter)]
            assert group["unit_shape"] == shape and actual_split == split
    all_parameters = [
        id(p) for group in optimizer.param_groups for p in group["params"]
    ]
    assert (
        len(all_parameters) == len(set(all_parameters)) == len(list(model.parameters()))
    )
    assert set(all_parameters) == {id(p) for p in model.parameters()}
    with torch.no_grad():
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(0, 0.03)
            block.mlp.c_proj.weight.normal_(0, 0.03)
    model.eval()
    checkpoint = temporary / "learned.pt"
    torch.save(
        dict(model_state=model.state_dict(), model_config=source.asdict(config)),
        checkpoint,
    )
    restored = source.load_for_eval(str(checkpoint), torch.device("cpu"))
    ids = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
    with torch.no_grad():
        expected = model(ids)
        torch.testing.assert_close(restored(ids), expected, rtol=0, atol=0)
        changed = ids[:1].clone()
        changed[:, 4] += 1
        torch.testing.assert_close(
            restored(ids[:1])[:, :4], restored(changed)[:, :4], rtol=0, atol=0
        )
    loss = model(ids, ids)
    loss.backward()
    for block in model.blocks:
        for parameter in (block.attn.c_qk.weight, block.attn.c_v.weight):
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert parameter.grad.abs().sum() > 0


class Kernel:
    """Provide the explicit LNC2 indexing interface for CPU I/O stand-ins."""

    def __init__(self, function):
        self.function = function

    def __getitem__(self, grid):
        assert grid == 2
        return self.function


def wrapper_check(source, oracle):
    """Exercise actual wrapper and cat gradients with interpreted selected kernel bodies."""
    _, launch = oracle.namespace()
    generator = torch.Generator().manual_seed(71)
    shape = (1024, 1024)
    x = torch.randn(shape, generator=generator).bfloat16().requires_grad_()
    qk = (torch.randn(1536, 1024, generator=generator) * 0.03).requires_grad_()
    vweight = (torch.randn(1024, 1024, generator=generator) * 0.03).requires_grad_()
    ve = torch.randn(shape, generator=generator).bfloat16().requires_grad_()
    lam = torch.tensor([0.5, 0.5], requires_grad=True)
    angles = torch.arange(512)[:, None] * torch.pow(
        100000.0, -torch.arange(0, 96, 2) / 96.0
    )
    cos = torch.cat((angles.cos(), angles.cos()), -1).bfloat16()
    sin = torch.cat((angles.sin(), -angles.sin()), -1).bfloat16()
    recorded = {}

    def interpreted(name):
        def call(*args):
            tiles = [
                None
                if a is None
                else oracle.Tile(
                    a.detach().float().numpy(),
                    "bf16" if a.dtype == torch.bfloat16 else "fp32",
                )
                for a in args
            ]
            result = launch(name, *tiles)

            def convert(tile):
                tensor = torch.from_numpy(tile.array.copy())
                return tensor.bfloat16() if tile.dtype == "bf16" else tensor

            output = (
                tuple(convert(tile) for tile in result)
                if isinstance(result, tuple)
                else convert(result)
            )
            recorded[name] = (args, output)
            return output

        return Kernel(call)

    keys = (
        "nq_lin8rope_fwd_pm",
        "nq_ropenorm_bwd_pm",
        "nq_lin8_bwd",
        "nq_lin8ve_bwd",
        "_COMPILED_LIN8_PREP",
        "_COMPILED_LIN8_BWD",
        "_COMPILED_NQ_VE_WGRAD",
    )
    saved = {name: getattr(source, name, None) for name in keys}
    try:
        for name in keys[:4]:
            setattr(source, name, interpreted(name))
        source._COMPILED_LIN8_PREP = source._fp8_lin_prep
        source._COMPILED_LIN8_BWD = source._fp8_lin_bwd
        source._COMPILED_NQ_VE_WGRAD = source._nq_ve_qkv_wgrad
        for has_ve in (False, True):
            for parameter in (x, qk, vweight, ve, lam):
                parameter.grad = None
            weight = source._nq_pack_weights(qk, vweight)
            output = source._NarrowQkvRopePM.apply(
                x, weight, ve if has_ve else None, lam if has_ve else None, cos, sin
            )
            upstream = [
                torch.randn(a.shape, generator=generator).bfloat16() for a in output
            ]
            torch.autograd.backward(output, upstream)
            compact = recorded["nq_ropenorm_bwd_pm"][1]
            wb, _ = source._fp8_lin_prep(weight.detach())
            if has_ve:
                dw, dve, dlam = source._nq_ve_qkv_wgrad(
                    compact, x.detach(), ve.detach(), lam.detach(), wb
                )
                assert torch.equal(ve.grad, dve) and torch.equal(lam.grad, dlam)
            else:
                dw = source._fp8_lin_bwd(compact, x.detach())
                assert ve.grad is None and lam.grad is None
            assert torch.equal(qk.grad, dw[:1536]) and torch.equal(
                vweight.grad, dw[1536:]
            )
            assert torch.equal(
                x.grad, recorded["nq_lin8ve_bwd" if has_ve else "nq_lin8_bwd"][1]
            )
    finally:
        for name, value in saved.items():
            setattr(source, name, value)


def distributed_worker(rank, init_file, train_path):
    """Use real Gloo SUM/world and gathers to check independent Q/K/V matrix ownership."""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method="file://" + init_file, rank=rank, world_size=2
    )
    try:
        source = load("_narrow_qk_distributed", Path(train_path))
        torch.manual_seed(42)
        parameters = [
            torch.nn.Parameter(torch.randn(rows, 16) * 0.1)
            for rows in (24, 24, 24, 16, 16, 16)
        ]
        groups = [
            dict(
                kind="anvil",
                params=parameters[:3],
                splits=[2] * 3,
                unit_shape=(12, 16),
                lr=0.01,
                momentum=0.95,
            ),
            dict(
                kind="anvil",
                params=parameters[3:],
                splits=[1] * 3,
                unit_shape=(16, 16),
                lr=0.01,
                momentum=0.95,
            ),
        ]
        optimizer = source.AnvilAdamW(groups)
        reference = [p.detach().clone() for p in parameters]
        velocities = [
            torch.zeros(2, split, *unit)
            for split, unit in [(2, (12, 16))] * 3 + [(1, (16, 16))] * 3
        ]
        seconds = [
            torch.zeros(split, *((unit[0], 1) if unit[0] >= unit[1] else (1, unit[1])))
            for split, unit in [(2, (12, 16))] * 3 + [(1, (16, 16))] * 3
        ]
        generator = torch.Generator().manual_seed(100 + rank)
        for _ in range(3):
            for i, p in enumerate(parameters):
                p.grad = torch.randn(p.shape, generator=generator) * 0.03
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad.div_(2)
                split, unit = (2, (12, 16)) if i < 3 else (1, (16, 16))
                source._anvil_tensor_core(
                    p.grad.reshape(split, *unit),
                    reference[i].view(split, *unit),
                    velocities[i],
                    seconds[i],
                    torch.tensor(0.01),
                    torch.tensor([0.95, 0.95, 1.0]),
                )
            optimizer.step()
            for p, target in zip(parameters, reference):
                torch.testing.assert_close(p, target, rtol=2e-6, atol=2e-6)
            assert (
                groups[1]["_state"]["params_packed"].shape[0] == 4
            )  # odd three-V group exercises padding
    finally:
        dist.destroy_process_group()


def main():
    torch.set_num_threads(1)
    oracle = load("_narrow_qk_oracle", DRAFT / "check_kernels.py")
    errors = oracle.run()
    results = []
    with tempfile.TemporaryDirectory(prefix="frontier-narrow-qk-") as directory:
        temporary = Path(directory)
        for parent in ("06-norm-restore", "14-fp8-wgrad-internal"):
            parent_path = ROOT / "autoresearch/runs" / parent / "train.py"
            text = parent_path.read_text()
            candidate = render(text)
            before, after = ast.parse(text), ast.parse(candidate)
            for name in (
                "AnvilAdamW",
                "_anvil_tensor_core",
                "_fp8_mlp_prep",
                "_fp8_mlp_bwd",
                "_Fp8Mlp",
                "_FastAttentionPM",
                "_XsaMergePM",
                "_MergePM",
                "restore_group_norms",
            ):
                a = next(
                    n
                    for n in ast.walk(before)
                    if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name
                )
                b = next(
                    n
                    for n in ast.walk(after)
                    if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name
                )
                assert ast.dump(a) == ast.dump(b), name
            train_path = temporary / "train.py"
            train_path.write_text(candidate)
            (temporary / "inference.py").write_bytes(
                parent_path.with_name("inference.py").read_bytes()
            )
            source = load("_narrow_qk_candidate", train_path)
            source.COMPUTE_DTYPE = source.compute_dtype_for(torch.device("cpu"))
            analytic_check(source)
            model_check(source, temporary)
            wrapper_check(source, oracle)
            mp.spawn(
                distributed_worker,
                args=(str(temporary / f"gloo-{parent}"), str(train_path)),
                nprocs=2,
                join=True,
            )
            adapter = load(
                "_narrow_qk_adapter",
                ROOT / "autoresearch/runs/00-baseline/support/check_phase2.py",
            )
            adapter.TRAIN_PATH, adapter.INFERENCE_PATH = (
                train_path,
                temporary / "inference.py",
            )
            adapter.main()
            results.append(
                dict(
                    parent=parent,
                    rendered_sha256=hashlib.sha256(candidate.encode()).hexdigest(),
                )
            )
    result = dict(
        status="passed",
        verified_at_utc=datetime.now(timezone.utc).isoformat(),
        parents=results,
        instruction_errors=errors,
        checks=[
            "Independent FP64 QK96 rotation/RMS/padding and VE analytic gradients",
            "Nine-block fresh seed42 reproducibility; independent orthogonal Q/K/V shapes and complete optimizer registration",
            "Actual interpreted kernel addressing/write ownership/padding/compact gradients and last512-row dgrad tail",
            "Actual custom autograd wrapper with CPU ISA stand-ins; gradients through packing and VE/no-VE branches",
            "Actual two-rank Gloo SUM/world and all-gather against independently per-matrix parent tensor core; odd V padding",
            "Learned checkpoint exact logits, causal CPU inference and official batch/stateless adapter checks",
        ],
        limitations="CPU interpretation and CPU stand-ins only. Not NKI simulation/device compilation or device gradient parity. Gloo gradient AVG uses explicit SUM/world; native reduce-scatter is not tested. Full-shape selected-PM integration/device fixture,64-rank hashes,peak memory,whole-step speed and quality remain unmeasured. No canonical15 registration/launch.",
    )
    (DRAFT / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Narrow QK draft CPU checks: PASS")


if __name__ == "__main__":
    main()
