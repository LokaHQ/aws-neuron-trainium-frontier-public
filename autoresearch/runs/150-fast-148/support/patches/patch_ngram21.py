"""(149 ngram21) Anchored edits: store v2.1 (see ngram21_block.py) on run 148's train.py (sha256 3f6ec9bd..., store v2).
Usage: patch_ngram21.py SRC DST. Every anchor must occur exactly once. New switches (default off; with both off every
code path is store v2's):
  R149_NGRAM_OVERFILL=1  single-choice overfill: the admission threshold offers the whole crossing priority bin (at
                         least R119_NGRAM_FILL, default 1.0, x the slots) and v2's build keeps each bucket's top 16;
                         the table format, the lookup and scoring are store v2's (ngram_format stays "v2")
  R149_NGRAM_2C=1        two-choice bucket placement (build, worker ranges, admission threshold as OVERFILL, lookup)
  R119_NGRAM_GATE=prev   the row-history trust gate G[cc, prev]
The saved model_config's ngram_format becomes "v2+2c", "v2+prev" or "v2+2c+prev" when one is on ("v2" otherwise)."""
import hashlib
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
text = src.read_text()
block = (Path(__file__).parent / "ngram21_block.py").read_text()
edits = []


def edit(old, new, name):
    edits.append((old, new, name))


# 1. the v2.1 block after the v2 block (before the scoring store section)
edit("# ---- (ngram1) the scoring store, the fit's held-out capture and the end-of-run finalize ----\n",
     block + "# ---- (ngram1) the scoring store, the fit's held-out capture and the end-of-run finalize ----\n", "block")
# 2. NgramStore2 reads its variant from ngram_format
edit("    def __init__(self, buckets: int, order: int):\n        super().__init__()\n        self.order = int(order)\n",
     "    def __init__(self, buckets: int, order: int, fmt: str = \"v2\"):\n        super().__init__()\n"
     "        self.order = int(order)\n"
     "        self.two_choice, self.gate_prev = ngram21_flags(fmt)   # (ngram21) both False: store v2\n", "store init")
edit("        return ngram2_mix_logits(logits, idx, self.table.numpy(), self.weights, self.order)\n",
     "        return ngram21_mix_logits(logits, idx, self.table.numpy(), self.weights, self.order, self.two_choice,\n"
     "                                  self.gate_prev)\n", "store mix")
# 3. GPT builds NgramStore2 for every v2 variant
edit("        self.ngram = ((NgramStore2(config.ngram_buckets, config.ngram_orders[0]) if config.ngram_format == \"v2\"\n",
     "        self.ngram = ((NgramStore2(config.ngram_buckets, config.ngram_orders[0], config.ngram_format)\n"
     "                       if config.ngram_format.split(\"+\")[0] == \"v2\"\n", "GPT store")
# 4. config construction
edit("        ngram_format=\"v2\" if NGRAM and NGRAM_V2 else \"v1\",\n",
     "        ngram_format=ngram21_format(NGRAM_2C, NGRAM_GATE == \"prev\") if NGRAM and NGRAM_V2 else \"v1\",\n",
     "config build")
# 5. switches
edit("NGRAM_GATE not in (\"full\", \"cc\")", "NGRAM_GATE not in (\"full\", \"cc\", \"prev\")", "gate values")
edit("R119_NGRAM_GATE full|cc, ", "R119_NGRAM_GATE full|cc|prev, ", "gate message")
edit("NGRAM_ALLOWANCE = 1 << 30      # prepare.CHECKPOINT_NON_PARAM_ALLOWANCE_BYTES",
     "NGRAM_2C = os.environ.get(\"R149_NGRAM_2C\", \"0\") == \"1\"   # (ngram21) two-choice placement (see the (ngram21) block)\n"
     "NGRAM_OVERFILL = os.environ.get(\"R149_NGRAM_OVERFILL\", \"0\") == \"1\"   # (ngram21) single-choice overfill\n"
     "if NGRAM and (NGRAM_2C or NGRAM_OVERFILL or NGRAM_GATE == \"prev\") and not NGRAM_V2:\n"
     "    raise ValueError(\"(ngram21) R149_NGRAM_2C / R149_NGRAM_OVERFILL / R119_NGRAM_GATE=prev need R119_NGRAM_V2=1\")\n"
     "if NGRAM and (NGRAM_2C or NGRAM_OVERFILL):\n"
     "    if \"R119_NGRAM_FILL\" not in os.environ:\n"
     "        NGRAM_FILL = 1.0   # offer at least the slots: the crossing priority bin whole, the placement drops the rest\n"
     "    if not 0 < NGRAM_FILL <= 4:\n"
     "        raise ValueError(\"(ngram21) R119_NGRAM_FILL in (0, 4] with R149_NGRAM_2C / R149_NGRAM_OVERFILL\")\n"
     "NGRAM_ALLOWANCE = 1 << 30      # prepare.CHECKPOINT_NON_PARAM_ALLOWANCE_BYTES", "switches")
# 6. worker: ranges of whole superblocks, the reach threshold, the two-choice build
edit("part = ngram_bucket_part(k, cfg[\"buckets\"], parts)",
     "part = (ngram21_part if cfg.get(\"two_choice\") else ngram_bucket_part)(k, cfg[\"buckets\"], parts)", "worker part")
edit("thr = ngram_threshold(total, cfg)",
     "thr = (ngram21_threshold if cfg.get(\"reach\") else ngram_threshold)(total, cfg)", "worker threshold")
edit("        hi = ((wid + 1) * cfg[\"buckets\"] + parts - 1) // parts\n",
     "        hi = ((wid + 1) * cfg[\"buckets\"] + parts - 1) // parts\n"
     "        if cfg.get(\"two_choice\"):   # (ngram21) the superblocks of this range\n"
     "            lo, hi = ngram21_range(wid, cfg[\"buckets\"], parts)\n", "worker range")
edit("        if v2:\n            sub, _st = ngram2_build_table(",
     "        if cfg.get(\"two_choice\"):   # (ngram21) builds only [lo, hi)\n"
     "            sub, _st = ngram21_build_table(cfg[\"buckets\"], rows[\"ctx\"][keep], rows[\"tok\"][keep], rows[\"occ\"][keep],\n"
     "                                           prio[keep], lo, hi)\n"
     "            sh.table[lo:hi] = sub.view(_np.uint32)\n"
     "        elif v2:\n            sub, _st = ngram2_build_table(", "worker fill")
edit("int((sub[lo:hi] != 0).sum())", "int((sh.table[lo:hi] != 0).sum())", "worker stat")
# 7. counter cfg
edit("\"ways\": NG2_WAYS if NGRAM_V2 else NG_WAYS}",
     "\"ways\": NG2_WAYS if NGRAM_V2 else NG_WAYS, \"two_choice\": NGRAM_2C,\n"
     "                    \"reach\": NGRAM_2C or NGRAM_OVERFILL}", "counter cfg")
# 8. finalize: two-choice lookup, the prev gate fit
edit("        hit, tok, cc = ngram2_lookup(table.numpy(), x.numpy(), orders[0])\n",
     "        hit, tok, cc = ngram21_lookup(table.numpy(), x.numpy(), orders[0], NGRAM_2C)\n", "finalize lookup")
edit("        W, fs = ngram2_fit(hit, tok, cc, y.numpy(), torch.exp(-cap[0]).numpy(), torch.exp(cap[1]).numpy(),\n"
     "                           cap[2].round().long().numpy(), tb[y].numpy(), iters=NGRAM_FIT_ITERS, gate=NGRAM_GATE,\n"
     "                           ridge=1e-6 if NGRAM_GATE == \"full\" else 1e-3)\n",
     "        if NGRAM_GATE == \"prev\":   # (ngram21) G[cc, prev] from the rows' own earlier hints\n"
     "            W, fs = ngram21_fit_prev(hit, tok, cc, ngram21_prev(hit, tok, x.numpy()), y.numpy(),\n"
     "                                     torch.exp(-cap[0]).numpy(), tb[y].numpy(), iters=NGRAM_FIT_ITERS)\n"
     "        else:\n"
     "            W, fs = ngram2_fit(hit, tok, cc, y.numpy(), torch.exp(-cap[0]).numpy(), torch.exp(cap[1]).numpy(),\n"
     "                               cap[2].round().long().numpy(), tb[y].numpy(), iters=NGRAM_FIT_ITERS, gate=NGRAM_GATE,\n"
     "                               ridge=1e-6 if NGRAM_GATE == \"full\" else 1e-3)\n", "finalize fit")
for old, new, name in edits:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"anchor '{name}': {n} occurrences")
    text = text.replace(old, new)
dst.write_text(text)
print(f"{dst}: {len(edits)} anchored edits; sha256 {hashlib.sha256(text.encode()).hexdigest()}")
