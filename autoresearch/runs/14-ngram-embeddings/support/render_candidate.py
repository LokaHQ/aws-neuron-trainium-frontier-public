"""Render an isolated dense ngram adaptation against either selected parent."""

from pathlib import Path


def replace_once(source, before, after):
    """Fail on changed anchors instead of silently rendering a partial trainer."""
    if source.count(before) != 1:
        raise ValueError(f"Expected unique source anchor: {before[:100]!r}")
    return source.replace(before, after, 1)


def render(source):
    """Keep the selected embedding/norm-smear path and existing optimizer math."""
    feature = Path(__file__).with_name("feature.py.in").read_text()
    source = replace_once(
        source,
        "class BigramHashEmbedding(nn.Module):",
        feature + "\n\nclass BigramHashEmbedding(nn.Module):",
    )
    source = replace_once(
        source,
        "    use_bigram_hash: bool = USE_BIGRAM_HASH",
        "    use_ngram_hash: bool = True\n    ngram_rows: int = 8192\n"
        "    ngram_dim: int = 128\n    use_bigram_hash: bool = USE_BIGRAM_HASH",
    )
    source = replace_once(
        source,
        "        self.smear = SmearGate(config.n_embd) if config.use_smear else None",
        "        if config.use_bigram_hash and config.use_ngram_hash:\n"
        '            raise ValueError("Do not combine dormant bigram and dense ngram features")\n'
        "        self.ngram = (DenseNgramEmbedding(config.ngram_rows, config.ngram_dim, config.n_embd)\n"
        "                      if config.use_ngram_hash else None)\n"
        "        self.smear = SmearGate(config.n_embd) if config.use_smear else None",
    )
    source = replace_once(
        source,
        "        if self.smear is not None:\n            self.smear.gate.zero_()",
        "        if self.ngram is not None:\n            self.ngram.initialize(self.config)\n"
        "        if self.smear is not None:\n            self.smear.gate.zero_()",
    )
    source = replace_once(
        source,
        "        for proj in self.ve_proj:\n            matrix_specs.append((proj.weight, 1))",
        "        if self.ngram is not None:\n"
        "            matrix_specs.append((self.ngram.proj.weight, 1))\n"
        "        for proj in self.ve_proj:\n            matrix_specs.append((proj.weight, 1))",
    )
    source = replace_once(
        source,
        "        if self.smear is not None:\n            aux_params.append(self.smear.gate)",
        "        if self.ngram is not None:\n"
        "            embed_params.append(self.ngram.embed.weight)\n"
        "            aux_params.append(self.ngram.scale)\n"
        "        if self.smear is not None:\n            aux_params.append(self.smear.gate)",
    )
    source = replace_once(
        source,
        "            e = _EmbeddingNki.apply(idx, self.transformer.wte.weight)",
        "            e = _EmbeddingNki.apply(idx, self.transformer.wte.weight)\n"
        "            if self.ngram is not None:\n                e = e + self.ngram(idx).to(e.dtype)",
    )
    source = replace_once(
        source,
        "            x = self.transformer.wte(idx).to(COMPUTE_DTYPE)",
        "            x = self.transformer.wte(idx).to(COMPUTE_DTYPE)\n"
        "            if self.ngram is not None:\n                x = x + self.ngram(idx).to(x.dtype)",
    )
    source = replace_once(
        source,
        "    model.use_nki_glue = _NKI_AVAILABLE",
        "    model.use_nki_glue = _NKI_AVAILABLE\n"
        "    if model.ngram is not None:\n"
        "        model.ngram.use_nki_glue = _NKI_AVAILABLE\n"
        "        model.ngram.compiled_hashes = torch.compile(\n"
        "            lambda idx: ngram_hashes(idx, model.ngram.channel_rows),\n"
        '            backend="neuron", dynamic=False)\n'
        '        model.ngram.compiled_project = torch.compile(ngram_project, backend="neuron", dynamic=False)',
    )
    source = replace_once(
        source,
        "    model.use_nki_glue = False",
        "    model.use_nki_glue = False\n"
        "    if model.ngram is not None:\n"
        "        model.ngram.use_nki_glue = False\n"
        "        model.ngram.compiled_hashes = None\n"
        "        model.ngram.compiled_project = None",
    )
    fixture = Path(__file__).with_name("device_check.py").read_text()
    source = replace_once(
        source,
        "class BigramHashEmbedding(nn.Module):",
        fixture + "\n\nclass BigramHashEmbedding(nn.Module):",
    )
    source = replace_once(
        source,
        "    train_loader = make_stream_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, device)",
        '    if device.type == "neuron":\n'
        "        run_ngram_device_parity(globals(), device, args.device_batch_size, args.out_dir, rank)\n"
        "    train_loader = make_stream_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, device)",
    )
    return source
