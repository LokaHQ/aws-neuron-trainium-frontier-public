"""(148 ngram2) Anchored edits: store v2 (see ngram2_block.py) on a train.py that carries ngram1 (run 147's train.py
83ee874d, or run 119's train_fp8n 06efdf34 for scoring derived checkpoints). Usage: patch_ngram2.py SRC DST.
Every anchor must occur exactly once; the default (R119_NGRAM_V2 unset) behaviour is unchanged."""
import hashlib
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
text = src.read_text()
block = (Path(__file__).parent / "ngram2_block.py").read_text()
edits = []


def edit(old, new, name):
    edits.append((old, new, name))


# 1. config field
edit("    ngram_topm: int = 0\n",
     "    ngram_topm: int = 0\n    ngram_format: str = \"v1\"   # (ngram2) \"v2\": NgramStore2\n", "config field")
# 2. GPT builds the v2 store
edit("        self.ngram = NgramStore(config.ngram_buckets, len(config.ngram_orders)) if config.ngram_orders else None\n",
     "        self.ngram = ((NgramStore2(config.ngram_buckets, config.ngram_orders[0]) if config.ngram_format == \"v2\"\n"
     "                      else NgramStore(config.ngram_buckets, len(config.ngram_orders)))\n"
     "                      if config.ngram_orders else None)\n", "GPT store")
# 3. the v2 block before the scoring store section
edit("# ---- (ngram1) the scoring store, the fit's held-out capture and the end-of-run finalize ----\n",
     block + "# ---- (ngram1) the scoring store, the fit's held-out capture and the end-of-run finalize ----\n", "block")
# 4. config construction
edit("        ngram_topm=NGRAM_TOPM if NGRAM else 0,\n",
     "        ngram_topm=NGRAM_TOPM if NGRAM else 0,\n        ngram_format=\"v2\" if NGRAM and NGRAM_V2 else \"v1\",\n",
     "config build")
# 5. switches (before the validation, so it checks the v2 values)
edit("NGRAM_ALLOWANCE = 1 << 30      # prepare.CHECKPOINT_NON_PARAM_ALLOWANCE_BYTES",
     "NGRAM_V2 = os.environ.get(\"R119_NGRAM_V2\", \"0\") == \"1\"   # (ngram2) store v2 (see the (ngram2) block)\n"
     "NGRAM_SRC_TOP = int(os.environ.get(\"R119_NGRAM_SRC_TOP\", \"6499\"))   # (ngram2) first shard read; the workers go down\n"
     "NGRAM_DOM = float(os.environ.get(\"R119_NGRAM_DOM\", \"0.5\"))   # (ngram2) top continuation's share of its context\n"
     "NGRAM_TIE = float(os.environ.get(\"R119_NGRAM_TIE\", \"0\"))   # (ngram2) priority tie-break by dominance\n"
     "NGRAM_GATE = os.environ.get(\"R119_NGRAM_GATE\", \"cc\")   # (ngram2) cc: G[cc] (target NLL only); full: G[cc, agree, pmax]\n"
     "if NGRAM_V2:\n"
     "    if \"R119_NGRAM_ORDERS\" not in os.environ:\n"
     "        NGRAM_ORDERS = (12,)\n"
     "    NGRAM_ORDER_WEIGHT = (0.0,) * len(NGRAM_ORDERS)\n"
     "    NGRAM_TOPM = 1\n"
     "    if \"R119_NGRAM_BITS1\" not in os.environ and \"R119_NGRAM_BITS2\" not in os.environ:\n"
     "        NGRAM_BITS1, NGRAM_BITS2 = 39, 37   # one order: 64 + 16 GiB of doorkeeper bits (ngram1: 5 x 20 GiB)\n"
     "    if \"R119_NGRAM_MAX_TOKENS\" not in os.environ:\n"
     "        NGRAM_MAX_TOKENS = int(30e9)   # the measured design point (148 build40: 31.2 B)\n"
     "    if len(NGRAM_ORDERS) != 1 or not 0 <= NGRAM_SRC_TOP <= 6499 or NGRAM_GATE not in (\"full\", \"cc\") \\\n"
     "            or not 1 <= NGRAM_WORKERS <= 24 or not 0 <= NGRAM_TIE < 0.4:   # control words 8+w (phases) and 32+w (tokens) of 64\n"
     "        raise ValueError(\"(ngram2) one R119_NGRAM_ORDERS order, R119_NGRAM_SRC_TOP in 0..6499, R119_NGRAM_GATE full|cc, \"\n"
     "                         \"R119_NGRAM_WORKERS in 1..24, R119_NGRAM_TIE in [0, 0.4)\")\n"
     "NGRAM_ALLOWANCE = 1 << 30      # prepare.CHECKPOINT_NON_PARAM_ALLOWANCE_BYTES", "switches")
# 6. threshold uses the table's ways
edit("    cap = cfg[\"fill\"] * cfg[\"buckets\"] * NG_WAYS\n",
     "    cap = cfg[\"fill\"] * cfg[\"buckets\"] * cfg.get(\"ways\", NG_WAYS)\n", "threshold ways")
# 7. shared files: the table's ways and dtype
edit("    def __init__(self, directory, n_orders: int, bits1: int, bits2: int, n_buckets: int, create: bool):\n",
     "    def __init__(self, directory, n_orders: int, bits1: int, bits2: int, n_buckets: int, create: bool,\n"
     "                 ways: int = NG_WAYS, tdtype=_np.uint64):\n", "shared sig")
edit("        self.table = arr(\"table.u64\", (n_buckets, NG_WAYS), _np.uint64)\n",
     "        self.table = arr(\"table.u64\", (n_buckets, ways), tdtype)\n", "shared table")
# 8. worker: groups, shared, select, priority, fill
edit("    sh = _NgShared(cfg[\"dir\"], nL, cfg[\"bits1\"], cfg[\"bits2\"], cfg[\"buckets\"], create=False)\n",
     "    v2 = bool(cfg.get(\"v2\"))\n"
     "    sh = _NgShared(cfg[\"dir\"], nL, cfg[\"bits1\"], cfg[\"bits2\"], cfg[\"buckets\"], create=False,\n"
     "                   ways=NG2_WAYS if v2 else NG_WAYS, tdtype=_np.uint32 if v2 else _np.uint64)\n", "worker shared")
edit("    groups = [g for i, g in enumerate(cfg[\"groups\"]) if i % cfg[\"world\"] != cfg[\"holdout_rank\"]][wid::nw]\n",
     "    groups = (cfg[\"groups\"][wid::nw] if v2 else   # (ngram2) unseen shards: nothing to hold out\n"
     "              [g for i, g in enumerate(cfg[\"groups\"]) if i % cfg[\"world\"] != cfg[\"holdout_rank\"]][wid::nw])\n",
     "worker groups")
edit("            rows.append(ngram_select(run[0], run[1], orders, i, cfg[\"topm\"], cfg[\"cmin\"]))\n",
     "            rows.append(ngram2_select(run[0], run[1], cfg[\"cmin\"], cfg[\"dom\"]) if v2 else\n"
     "                        ngram_select(run[0], run[1], orders, i, cfg[\"topm\"], cfg[\"cmin\"]))\n", "worker select")
edit("        prio = ngram_priority(rows, cfg[\"order_weight\"])\n",
     "        prio = ngram2_priority(rows, cfg[\"tie\"]) if v2 else ngram_priority(rows, cfg[\"order_weight\"])\n", "worker prio")
edit("        sub, _st = ngram_build_table(cfg[\"buckets\"], orders, rows[\"ctx\"][keep], rows[\"oi\"][keep], rows[\"tok\"][keep],\n"
     "                                     rows[\"occ\"][keep], rows[\"total\"][keep], prio[keep])\n"
     "        sh.table[lo:hi] = sub.view(_np.uint64)[lo:hi]\n",
     "        if v2:\n"
     "            sub, _st = ngram2_build_table(cfg[\"buckets\"], rows[\"ctx\"][keep], rows[\"tok\"][keep], rows[\"occ\"][keep],\n"
     "                                          prio[keep])\n"
     "            sh.table[lo:hi] = sub.view(_np.uint32)[lo:hi]\n"
     "        else:\n"
     "            sub, _st = ngram_build_table(cfg[\"buckets\"], orders, rows[\"ctx\"][keep], rows[\"oi\"][keep],\n"
     "                                         rows[\"tok\"][keep], rows[\"occ\"][keep], rows[\"total\"][keep], prio[keep])\n"
     "            sh.table[lo:hi] = sub.view(_np.uint64)[lo:hi]\n", "worker fill")
edit("                k, c = ngram_doorkeep(sh.b1[i], sh.b2[i], keys, cfg[\"bits1\"], cfg[\"bits2\"], locks[i])\n",
     "                k, c = (ngram2_doorkeep(sh.b1[i], sh.b2[i], keys, cfg[\"bits1\"], cfg[\"bits2\"], locks) if v2 else\n"
     "                        ngram_doorkeep(sh.b1[i], sh.b2[i], keys, cfg[\"bits1\"], cfg[\"bits2\"], locks[i]))\n",
     "worker doorkeep")
edit("        self.locks = [ctx.Lock() for _ in NGRAM_ORDERS]\n",
     "        self.locks = [ctx.Lock() for _ in range(NG2_STRIPES if NGRAM_V2 else len(NGRAM_ORDERS))]\n", "counter locks")
edit("    out = asdict(config)\n    if not out.get(\"hostmem_table_fp8\"):\n",
     "    out = asdict(config)\n    if out.get(\"ngram_format\", \"v1\") == \"v1\":   # (ngram2) off: the saved config is unchanged\n"
     "        out.pop(\"ngram_format\", None)\n    if not out.get(\"hostmem_table_fp8\"):\n", "config dict")
# 9. counter: groups, cfg, shared, finalize
edit("        bad = [p for p, _ in groups if not 0 <= int(Path(p).stem.split(\"_\")[-1]) < 6500]\n",
     "        bad = [p for p, _ in groups if not 0 <= int(Path(p).stem.split(\"_\")[-1]) < 6500]\n"
     "        if NGRAM_V2:   # (ngram2) shards NGRAM_SRC_TOP, NGRAM_SRC_TOP - 1, ... (row groups in order inside a shard)\n"
     "            groups = sorted((g for g in groups if int(Path(g[0]).stem.split(\"_\")[-1]) <= NGRAM_SRC_TOP),\n"
     "                            key=lambda g: (-int(Path(g[0]).stem.split(\"_\")[-1]), g[1]))\n", "counter groups")
edit("                    \"dir\": f\"{NGRAM_SHM_ROOT}/ngram1-{run_id}\"}\n"
     "        self.shared = _NgShared(self.cfg[\"dir\"], len(NGRAM_ORDERS), NGRAM_BITS1, NGRAM_BITS2, NGRAM_BUCKETS, create=True)\n",
     "                    \"dir\": f\"{NGRAM_SHM_ROOT}/ngram1-{run_id}\", \"v2\": NGRAM_V2, \"dom\": NGRAM_DOM, \"tie\": NGRAM_TIE,\n"
     "                    \"ways\": NG2_WAYS if NGRAM_V2 else NG_WAYS}\n"
     "        self.shared = _NgShared(self.cfg[\"dir\"], len(NGRAM_ORDERS), NGRAM_BITS1, NGRAM_BITS2, NGRAM_BUCKETS, create=True,\n"
     "                                ways=self.cfg[\"ways\"], tdtype=_np.uint32 if NGRAM_V2 else _np.uint64)\n", "counter cfg")
edit("        table = torch.from_numpy(_np.array(self.shared.table).view(_np.int64).copy())\n",
     "        table = torch.from_numpy(_np.array(self.shared.table).view(_np.int32 if NGRAM_V2 else _np.int64).copy())\n",
     "counter table")
edit("               \"stored\": int(st[:, 1].sum()), \"load\": float(st[:, 1].sum() / (NGRAM_BUCKETS * NG_WAYS)),\n",
     "               \"stored\": int(st[:, 1].sum()), \"load\": float(st[:, 1].sum() / (NGRAM_BUCKETS * self.cfg[\"ways\"])),\n",
     "counter load")
# 10. finalize: the v2 fit
edit("    if fit.ring:\n        x = torch.cat([b[0] for b in fit.ring]).to(torch.int64)\n",
     "    if fit.ring and NGRAM_V2:   # (ngram2) captures: NLL (gate cc) or [3, N] NLL, max log-prob, argmax (gate full)\n"
     "        x = torch.cat([b[0] for b in fit.ring]).to(torch.int64)\n"
     "        y = torch.cat([b[1] for b in fit.ring]).to(torch.int64)\n"
     "        if NGRAM_GATE == \"full\":\n"
     "            cap = torch.cat([b[2].float().cpu().reshape((3,) + tuple(b[0].shape)) for b in fit.ring], dim=1).double()\n"
     "        else:   # the gate reads only the count code: max log-prob / argmax unused (0 / -1)\n"
     "            nll = torch.cat([b[2].float().cpu().reshape(b[0].shape) for b in fit.ring]).double()\n"
     "            cap = torch.stack((nll, torch.zeros_like(nll), torch.full_like(nll, -1.0)))\n"
     "        hit, tok, cc = ngram2_lookup(table.numpy(), x.numpy(), orders[0])\n"
     "        tb = get_token_bytes(\"cpu\").to(torch.float64)\n"
     "        W, fs = ngram2_fit(hit, tok, cc, y.numpy(), torch.exp(-cap[0]).numpy(), torch.exp(cap[1]).numpy(),\n"
     "                           cap[2].round().long().numpy(), tb[y].numpy(), iters=NGRAM_FIT_ITERS, gate=NGRAM_GATE,\n"
     "                           ridge=1e-6 if NGRAM_GATE == \"full\" else 1e-3)\n"
     "        fs[\"fit_hits\"] = [round(float(hit.mean()), 5)]\n"
     "        with torch.no_grad():\n"
     "            model.ngram.weights.copy_(W)\n"
     "    elif fit.ring:\n        x = torch.cat([b[0] for b in fit.ring]).to(torch.int64)\n", "finalize")
# 11. captures
edit("            _ngram_capture(lambda: _compiled(\"head_tok_nll\", _head_tok_nll)(logits, lse, t32))\n",
     "            _ngram_capture(lambda: (_compiled(\"head_tok_nll2\", _head_tok_nll2) if NGRAM_V2 and NGRAM_GATE == \"full\" else\n"
     "                                    _compiled(\"head_tok_nll\", _head_tok_nll))(logits, lse, t32))\n", "capture fused")
text_count = None
for old, new, name in edits:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"anchor '{name}': {n} occurrences")
    text = text.replace(old, new)
# eager captures (softcapped logits): every F.cross_entropy capture lambda
old_e = ("_ngram_capture(lambda: F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),\n")
n_e = text.count(old_e)
import re
pat = re.compile(r"_ngram_capture\(lambda: F\.cross_entropy\(logits\.reshape\(-1, logits\.size\(-1\)\)\.float\(\),\n"
                 r"\s+targets\.reshape\(-1\)\.long\(\), reduction=\"none\"\)\)")
text, n_sub = pat.subn("_ngram_capture(lambda: _ngram_cap_eager(logits, targets))", text)
if n_sub != n_e or n_sub < 1:
    raise SystemExit(f"eager captures: {n_sub} replaced of {n_e}")
dst.write_text(text)
print(f"{dst}: {len(edits)} anchored edits + {n_sub} eager captures; sha256 {hashlib.sha256(text.encode()).hexdigest()}")
