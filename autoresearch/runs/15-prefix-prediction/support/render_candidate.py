"""Render an isolated training-only prefix objective; keep original CE kernels."""

import ast
import textwrap
from pathlib import Path


def replace_once(text, before, after):
    """Reject changed source anchors instead of silently dropping integration."""
    if text.count(before) != 1:
        raise ValueError(f"Expected unique source anchor: {before[:90]!r}")
    return text.replace(before, after, 1)


def function_source(source, name):
    """Extract a decorated function without importing Neuron libraries."""
    node = next(
        n
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.FunctionDef) and n.name == name
    )
    first = min([node.lineno] + [d.lineno for d in node.decorator_list])
    return textwrap.dedent("\n".join(source.splitlines()[first - 1 : node.end_lineno]))


def render_kernels(source):
    """Clone selected CE instructions, sharing one normalizer for both targets."""
    fwd = '''@nki.jit
def softcap_prefix_aux_fwd(logits, auxiliary, auxiliary_valid, prefix_weight, primary_loss, lse,
                           cap=_ce2_DEFAULT_CAP):
    """Add the auxiliary term to the unchanged parent's materialized loss/LSE."""
    N, V = logits.shape
    _prefix_ce_check(logits, auxiliary, auxiliary_valid, prefix_weight)
    _ce2_kernel_assert(tuple(primary_loss.shape) == (N, 1), 'Parent loss must be [N,1]')
    _ce2_kernel_assert(tuple(lse.shape) == (N, 1), 'Parent LSE must be [N,1]')
    _ce2_kernel_assert(N % _ce2_P_TILE == 0, 'N must be partition-tile aligned')
    cap = float(cap)
    loss_out = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    first_tile, n_loc = _ce2__program_shard(N // _ce2_P_TILE)
    if n_loc > 0:
        row_base = first_tile * _ce2_P_TILE
        _, aux_flat = _ce2__target_offsets(auxiliary, row_base, n_loc, V)
        z_aux = _ce2__gather_targets(logits, aux_flat, row_base, n_loc, V)
        d_aux = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=d_aux, op=nl.tanh, data=z_aux, scale=1.0 / cap)
        nisa.tensor_scalar(dst=d_aux, data=d_aux, op0=nl.multiply, operand0=cap)
        parent_lse = _ce2__load_tile_major(lse, row_base, n_loc, nl.float32)
        loss_sb = _ce2__load_tile_major(primary_loss, row_base, n_loc, nl.float32)
        aux_loss = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=aux_loss, data1=parent_lse, data2=d_aux, op=nl.subtract)
        aux_coeff = _prefix_ce_coeff(auxiliary_valid, prefix_weight, row_base, n_loc)
        nisa.tensor_tensor(dst=aux_loss, data1=aux_loss, data2=aux_coeff, op=nl.multiply)
        nisa.tensor_tensor(dst=loss_sb, data1=loss_sb, data2=aux_loss, op=nl.add)
        nisa.dma_copy(dst=loss_out.ap(pattern=[[1, _ce2_P_TILE], [_ce2_P_TILE, n_loc]], offset=row_base), src=loss_sb)
    return loss_out
'''
    bwd = function_source(source, "softcap_ce_bwd")
    bwd = replace_once(
        bwd,
        "def softcap_ce_bwd(logits, targets, lse, gscale,",
        "def softcap_prefix_ce_bwd(logits, targets, auxiliary, auxiliary_valid, prefix_weight, lse, gscale,",
    )
    bwd = replace_once(bwd, 'fixup="scatter"):', 'fixup="dense"):')
    bwd = replace_once(
        bwd,
        "    n_chunks = V // chunk",
        "    _prefix_ce_check(logits, auxiliary, auxiliary_valid, prefix_weight)\n    _ce2_kernel_assert(fixup == 'dense', 'Prefix CE requires combined dense target correction')\n    n_chunks = V // chunk",
    )
    bwd = replace_once(
        bwd,
        "        tgt, flat = _ce2__target_offsets(targets, row_base, n_loc, V)",
        "        tgt, flat = _ce2__target_offsets(targets, row_base, n_loc, V)\n        aux_tgt = _ce2__load_tile_major(auxiliary, row_base, n_loc, nl.float32)\n        aux_coeff = _prefix_ce_coeff(auxiliary_valid, prefix_weight, row_base, n_loc)",
    )
    before = "                tgt_sh.append(sh)"
    bwd = replace_once(
        bwd,
        before,
        before
        + """
            aux_sh = []
            for k in nl.static_range(n_chunks):
                sh_aux = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=sh_aux, data=aux_tgt, op0=nl.subtract, operand0=float(k * chunk))
                aux_sh.append(sh_aux)""",
    )
    before = "                    nisa.scalar_tensor_tensor(dst=p_sb, data=iota_sb, op0=nl.equal,"
    extra = """                    aux_q = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=aux_q, data=iota_sb, op0=nl.equal,
                                              operand0=_ce2__col_view(aux_sh[k], n_loc, tile_idx),
                                              op1=nl.subtract, operand1=p_sb)
"""
    bwd = replace_once(bwd, before, extra + before)
    before = "                    nisa.scalar_tensor_tensor(dst=dz_sb, data=t_sb, op0=nl.subtract, operand0=g_col,\n                                              op1=nl.multiply, operand1=p_sb)"
    extra = """                    nisa.scalar_tensor_tensor(dst=p_sb, data=aux_q, op0=nl.multiply,
                                              operand0=_ce2__col_view(aux_coeff, n_loc, tile_idx),
                                              op1=nl.add, operand1=p_sb)
"""
    bwd = replace_once(bwd, before, extra + before)
    helpers = """def _prefix_ce_check(logits, auxiliary, auxiliary_valid, prefix_weight):
    _ce2_kernel_assert(tuple(auxiliary.shape) == (logits.shape[0],), 'Auxiliary targets must be [N]')
    _ce2_kernel_assert(tuple(auxiliary_valid.shape) == (logits.shape[0],), 'Auxiliary mask must be [N]')
    _ce2_kernel_assert(tuple(prefix_weight.shape) == (1,), 'Prefix weight must be [1]')


def _prefix_ce_coeff(auxiliary_valid, prefix_weight, row_base, n_loc):
    valid = _ce2__load_tile_major(auxiliary_valid, row_base, n_loc, nl.float32)
    weight = nl.ndarray((_ce2_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=weight, src=prefix_weight.ap(pattern=[[0, _ce2_P_TILE], [1, 1]], offset=0))
    coefficient = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=coefficient, data=valid, op0=nl.multiply, operand0=weight)
    return coefficient
"""
    dispatch = '''def softcap_prefix_ce_fwd(logits, targets, auxiliary, auxiliary_valid, prefix_weight,
                          cap=LOGIT_SOFTCAP, chunk=4096, mode="tanh"):
    """Reuse original primary reduction before the separate auxiliary kernel."""
    primary_loss, lse = softcap_ce_fwd[2](logits, targets, cap, chunk=chunk, mode=mode)
    combined_loss = softcap_prefix_aux_fwd[2](
        logits, auxiliary, auxiliary_valid, prefix_weight, primary_loss, lse, cap)
    return combined_loss, lse
'''
    return (
        "if _NKI_AVAILABLE:\n"
        + textwrap.indent(helpers + "\n\n" + fwd + "\n\n" + bwd, "    ")
        + "\n"
        + dispatch
        + "\n"
    )


def render(source):
    """Add training objective and initialization/progress hooks to a parent copy."""
    kernels = render_kernels(source)
    prefix_map = Path(__file__).with_name("prefix_map.py").read_text()
    prefix_map = prefix_map.split("\n\n", 1)[1]
    wrappers = Path(__file__).with_name("objective.py.in").read_text()
    fixture = Path(__file__).with_name("device_check.py").read_text()
    source = replace_once(
        source,
        "class _QkvRopeNorm(torch.autograd.Function):",
        kernels
        + "\n\n"
        + prefix_map
        + "\n\n"
        + wrappers
        + "\n\n"
        + fixture
        + "\n\nclass _QkvRopeNorm(torch.autograd.Function):",
    )
    source = replace_once(
        source,
        "        self.smear = SmearGate(config.n_embd) if config.use_smear else None",
        "        self.prefix_table = None\n        self.prefix_weight = None\n        self.smear = SmearGate(config.n_embd) if config.use_smear else None",
    )
    source = replace_once(
        source,
        "            return _SoftcapCE.apply(logits.view(-1, logits.size(-1)),\n                                    targets.reshape(-1).to(torch.int32))",
        "            if self.prefix_table is not None:\n                return prefix_objective(logits.view(-1, logits.size(-1)), targets.reshape(-1),\n                                        self.prefix_table, self.prefix_weight, native=True)\n            return _SoftcapCE.apply(logits.view(-1, logits.size(-1)),\n                                    targets.reshape(-1).to(torch.int32))",
    )
    source = replace_once(
        source,
        "        return _loss_tail_eager(logits, targets)",
        "        if self.prefix_table is not None:\n            return prefix_objective_eager(logits, targets, self.prefix_table, self.prefix_weight)\n        return _loss_tail_eager(logits, targets)",
    )
    source = replace_once(
        source,
        "        if targets is not None and self.compiled_tail is not None:",
        "        if targets is not None and self.compiled_tail is not None and self.prefix_table is None:",
    )
    source = replace_once(
        source,
        "    train_model = model",
        """    prefix_started = time.monotonic()
    prefix_cpu = torch.tensor(build_prefix_map(tokenizer.enc._mergeable_ranks, config.vocab_size), dtype=torch.int32)
    model.prefix_table = prefix_cpu.to(device)
    model.prefix_weight = torch.tensor([0.25], dtype=torch.float32, device=device)
    prefix_host_weight = torch.tensor([0.25], dtype=torch.float32)
    import hashlib
    prefix_digest = hashlib.sha256(prefix_cpu.numpy().astype('<i4', copy=False).tobytes()).hexdigest()
    if prefix_digest != '8b352e88468086bb9a71a03803e8cdf50b94e566ded8ae2a448b749ae425ee33':
        raise RuntimeError(f"Fixed tokenizer prefix map mismatch: {prefix_digest}")
    print0(f"prefix_map_build_seconds={time.monotonic() - prefix_started:.6f} eligible={int((prefix_cpu >= 0).sum())} sha256={prefix_digest}")

    train_model = model""",
    )
    source = replace_once(
        source,
        "        optimizer.zero_grad(set_to_none=True)\n        last_loss = None",
        "        prefix_host_weight.fill_(prefix_weight(synced_progress, max_train_seconds))\n        model.prefix_weight.copy_(prefix_host_weight)\n        optimizer.zero_grad(set_to_none=True)\n        last_loss = None",
    )
    source = replace_once(
        source,
        "    train_loader = make_stream_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, device)",
        '    if device.type == "neuron":\n        run_prefix_device_parity(globals(), device, args.device_batch_size, model, args.out_dir, rank)\n    train_loader = make_stream_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, device)',
    )
    source = replace_once(
        source,
        "prefix_weight(synced_progress, max_train_seconds)",
        "prefix_weight(synced_progress * max_train_seconds, max_train_seconds)",
    )
    source = replace_once(
        source,
        "f\"epoch {loader_state['epoch']}\",",
        "f\"epoch {loader_state['epoch']} | prefix_weight {float(prefix_host_weight[0]):.6f}\",",
    )
    return source
