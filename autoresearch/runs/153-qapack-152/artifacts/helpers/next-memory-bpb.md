# Memory and BPB levers to stack on f7b (, ~ Z)

Research sub-agent, CPU only. No device work, no training and no scorers ran. CPU jobs were nice 19, 4 threads and under 2 min each.
`T` = `autoresearch/runs/153-qapack-152/train.py` (source 69655f15, f7b's source). `P` = the prototype folder `/mnt/frontier-data/frontier-tmp/153-agents/memory/`. Composite: Δcomp = 0.97425·ΔBPB − 1.36722·ΔCORE. This builds on `arch-memory.md`, `arch-optim.md`, `bpb-gap-analysis.md` and `next-run-plan-20261103.md` and does not repeat them.

## 0. Answer first

- **Nothing here closes the composite gap.** f5's local composite is 0.0623, and 3rd place needs ≤ 0.0259. Everything safe to stack tonight adds about **−0.0005 to −0.0015 BPB**, which is −0.0005 to −0.0015 composite.
- **The safest real lever is the store gate (C4a, "run gate").** It changes neither training nor device code.
  - It is a 32-value gate G[cc, run-state] in the existing [4, 16] buffer, so stored bytes do not change. The in-run fit uses the target-NLL capture that already exists.
  - Training is bitwise f7b's, and the package stream hash should equal bef586a1.
  - Expected −0.0002 to −0.0008 BPB, CORE 0. A prototype patch and CPU checks are ready in `P/rungate/`.
- **The device measurement is designed and its tools are CPU-tested** (`P/dump/`).
  - One eval-public run (BPB only, about 6-10 min) on f7b's `final.pt`, using a read-only dump copy of the package.
  - That run gives exact cross-fitted val BPB for seven gate variants on the CPU in about 1 min. It also decides whether model-aware gates (agree/pmax/p_tok) are worth a later capture change.
- **New CPU finding on the store (f5's store, real tables):**
  - Count class 16+ (cc3) is 2.8% of slots and 22% of hits, but its fitted weight is σ(−1.52) = 0.18. It carries about 0.2% of the store's gain, because the model already knows those continuations.
  - About 70% of the gain comes from cc1 (counts 4-7).
  - Within the dominant prev=1 cell, the right-rate climbs from 0.83-0.89 (no adjacent right hint) to 0.98-0.99 (16+ consecutive right hints) for cc1-cc3. It **falls** from 0.96 to 0.58 for cc0. The current gate cannot see this, and C4a exploits it.
- **Training-side items (C3 row β1 = 0, WD ×0.75) each need evidence that does not exist yet.** At most one of them should enter the last four-hour run, and only under the rules in §4.
  - More memory heads are about composite-neutral at equal step time (BPB gain cancelled by the measured lambada/CORE loss). See §3.

## 1. Ranked table (expected four-hour deltas vs f7b; CORE effects as measured at four hours)

| # | Change | ΔBPB | ΔCORE | Δcomp | Evidence | Risk | Effort (file:line) | Validation |
|---|---|---|---|---|---|---|---|---|
| **1** | **C4a run-length store gate** `R119_NGRAM_GATE=run`, plus `R119_NGRAM_FIT_BATCHES=256` | **−0.0002 to −0.0008** (central −0.0004) | 0 (store v1 changed 0 of 91,037 CORE decisions) | **−0.0004** | §2.1: right-rate by state on f5's store. Constant-p proxy −0.00011 against a proxy total of −0.0014; the real in-run total is −0.0053, ×3.8 | **Very low.** Training bitwise unchanged, HBM 0, step 0, stored bytes +0 (columns 0-7 of the existing G). Finalize fit +~3 s CPU | 15 anchors in T: `ngram21_format` :17084, new `ngram21_state` next to `ngram21_prev` :17212, `ngram21_fit_prev` :17227 (nstate), mix :17277-17288, store flag :17011/:17022, finalize :17387, config :21687, validation :23653/:23659. Prototype `P/rungate/patch_rungate.py` | (a) CPU done: §2.3. (b) Device dump measurement §2.2 on f7b `final.pt` (V2 vs V0/V1). (c) Package build: stream == bef586a1, fold check. (d) If device time allows, a 1800 s package check: losses equal to f7b's check, the `store:` line shows `fit_prev_hits` with 8 entries |
| 2 | C4b model-aware gate G[cc, run, agree, pmax] (V5) | −0.0003 to −0.0015 | 0 | −0.0003 to −0.0015 | Oracle gap on v2: −0.0077 vs −0.0053 (`R148/report.md:33`). The dump measures it exactly | **Medium.** Needs the `_head_tok_nll2` capture graph (T:5584), which has never run on device (all 11 logged launches use `prev`). It runs on every 2nd update from progress 0.80. Buffer [4, 512] fp32 = 8 KB (headroom 0.79 MB) | M: capture switch, fit, mix | **Not tonight** unless the dump shows V5 − V2 ≤ −0.001. Even then it needs an 1800 s device check of the capture's step-time cost |
| 3 | C3 host rows β1 = 0 (`R153_ROW_BETA1` alias of T:408) | 0 to −0.001 | 0 ± noise | −0.0005 (wide) | Run 93 `b0-01`: −0.0015 to −0.0026 in loss windows 300-800, +0.0015 at 500-600. First-visit step rises from 2.8 lr to the cap of 5 lr (`MOM8_STEP_CAP`, T:24168) | Low to moderate. Untested together with the 0.4 floor (same direction: bigger rare-row writes). Watch the `fp8_sat_rows` counter | S: 1 line plus the alias (R97_* is refused by `run_full_pkg.sh`) | 1800 s package-check-style probe of f7b plus the switch. Deterministic device, so it is paired with `pkgcheck-1800-f7b-probe` (0.798370, 2,036 updates). Pass: ≤ 0.7976 at ±1% updates |
| 4 | WD ×0.75 (`R153_WD_MULT=0.75`, T:198, built) | −0.001 to −0.002 | 0 to −0.0025 | −0.002 to +0.0015 | 128: WD ×0.5 alone gave −0.0023 BPB and −0.0025 CORE officially. 137: WD ×0.5 with MATRIX_LR ×0.75 gave NaN. 141 (×0.75) is still unread | **NaN** (a lost four-hour slot); CORE (Singh et al.) | none (env) | Only if `sub-69569500` reads ≤ −0.0008 BPB vs sub-38a38700 with CORE ≥ −0.006. Do not stack with item 3 |
| 5 | 17-20 memory heads (`R119_HOSTMEM_NHEADS`, T:24162-24182; heads 17-20 are order 4) | −0.0004 (17) to −0.0016 (20) at equal step | −0.0003 to −0.0015 (lambada) | about 0 (±0.003) | §3 | HBM about +6-10 MB per head; checkpoint +12.9 GB per head (20 heads: 262 GB of 278); /dev/shm +21.5 GB per head; reserve +21 s per head; kernel width 1024 → 1280 is untested on R150/R152 kernels | env, but device-unproven | Only with the throughput agent's host-time proof plus a 600 s screen. Not for the last run |
| 6 | Drop cc3 contexts (count ≥ 16) from the store and refill with count-3 candidates | about −0.0001 | 0 | −0.0001 | §2.1: cc3 = 7.4 M slots with about 0 gain; a cc0 slot is worth more than 50× a cc3 slot per hit | Low | S (`ngram2_select` keep mask, T:~16866) | Not worth a package by itself |
| 7 | Row floor variants: F = 0.6 / 1.0 (rows exempt from the cooldown), per-head floor/LR (per-key step vector at T:15989) | unknown sign (+0.002 to −0.001) | 0 | — | No clean evidence. f7b's late phase cannot isolate the floor: its late lanes differ from f5's. Run 93 `lr2` (+0.002 at lrm 1) argues against simply larger row LR | moderate | S | Needs the `rlf` probe pair (support/rlf-probe.env vs q2). Not for the last run |
| 8 | C2 Engram residual, C5 learned gate key, wider rows / dim trade | −0.0005 to −0.002 each | ? | — | `arch-memory.md` §3 | HBM (> 50 MB), kernels | L | **Not tonight** |
| 9 | Cooldown floor, late-EMA blend changes | about 0 | 0 | about 0 | 130: floor 0 gave −0.0001 officially; 121: matrix EMA −0.00024 | low | env | Skip |

Side evidence on f7b's row LR floor:
- f7b − f5 training loss at matched updates (the same stream before the late start): −0.0023 (updates 0-999), then −0.0009 to −0.0014 in every 1,000-update window through 6,999. Step time is equal.
- The floor acts in the warmup (`max(lrm, 0.4)` at T:15982). That is consistent with faster early row learning paying a lasting −0.001, but a chaotic split at update ~20 could produce the same.

## 2. Output n-gram store (question 2)

### 2.1 What the CPU sees on f5's store (real table, no model)

- f5's store and gate were read with mmap from `final.pt` (`P/table.npy`, `P/weights.npy`). Fitted G[cc, prev], with prev = no earlier hint / right / wrong:

  | cc | no earlier hint | right | wrong |
  |---|---|---|---|
  | cc0 (count 3) | −0.42 | **1.97** | −0.005 |
  | cc1 (4-7) | −1.37 | 1.77 | −1.06 |
  | cc2 (8-15) | −1.37 | 0.92 | −1.02 |
  | cc3 (16+) | −2.30 | −1.52 | −2.33 |

- The store lookup was run on 2 M tokens each of the val shard 06542 and of training shard 00100 (`P/feat.py`, the f5 functions extracted by AST). The training shard gives hits 4.28% at 95.2% right, matching the in-run fit's 4.43% / 94.5%. The val shard gives 3.89% at 94.6%.
- **Slots by count class:** cc0 65.8 M (24.5%), cc1 161.4 M (60.2%), cc2 33.4 M (12.4%), cc3 7.4 M (2.8%); 0.15 M empty.
- **Val hits by count class:** cc0 7.2%, cc1 49.5%, cc2 21.0%, cc3 22.2%.
  - cc3's implied model probability on the right token is 0.94-0.95, so its gain is about 0.
  - Proxy gain shares: cc1 71%, cc0 20%, cc2 9%, cc3 0.2%.
  - **Selection is not the lever:** refilling cc3's 7.4 M slots with count-3 entries is worth about −0.0001 (item 6). Orders 6/8 add about 0 (`R146.../store.md` §64). Entries are already 32-bit (`arch-memory.md`). The 1 GiB is at its format's ceiling, and the gate is what remains.
- **prev=1 is 94% of hits.** Hits come in verbatim stretches shared with the store's source shards. Inside prev=1, the right-rate by run length r of consecutive right hints ending at t−1 (val shard 06542):

  | r | 0 | 1 | 2-3 | 4-7 | 8-15 | 16+ |
  |---|---|---|---|---|---|---|
  | cc0 | 0.965 | 0.961 | 0.914 | 0.611 | 0.543 | 0.625 |
  | cc1 | 0.889 | 0.926 | 0.947 | 0.964 | 0.978 | 0.982 |
  | cc2 | 0.843 | 0.909 | 0.924 | 0.951 | 0.967 | 0.987 |
  | cc3 | 0.901 | 0.925 | 0.936 | 0.944 | 0.961 | 0.978 |

  - Training shard 00100 shows the same pattern.
  - The error rate changes 5-10× across r inside a single current gate cell. The cc0 reversal fits long-run count-3 contexts being boilerplate variants that fork.
- **Proxy estimate of C4a:** model probability held constant per (cc, prev) cell and implied from f5's fitted G.
  - Refitting G[cc, prev, r] gains −0.00011 (val) and −0.00012 (train shard) on a proxy total of −0.0014.
  - The real in-run gain is −0.0053, 3.8× the proxy, because model probabilities are dispersed. Scaled: **about −0.0004 (−0.0002 to −0.0008).** The device dump below replaces this guess with an exact number.

### 2.2 The exact change (C4a) and the measurement

**Change** (`P/rungate/patch_rungate.py`, applies to T 69655f15; 15 anchors, default off):
- State s ∈ 0..7: 0 = no earlier hit in the row; 1 = the latest earlier hint was wrong; 2-7 = the latest was right, with r = 0, 1, 2-3, 4-7, 8-15, 16+.
- r is the number of consecutive right hints at t−1, t−2...; right[s] reads idx[s+1] ≤ t, so the state is causal, stateless and independent of the batch.
- w = σ(G[cc, s]) in columns 0-7 of the same [4, 16] buffer. Format `v2+prev+run`, so scoring reads it from `model_config`.
- In-run fit: `ngram21_fit_prev(..., nstate=8)` on the same captures. With nstate=3 the arithmetic is bitwise the parent's.
- `R153_NGRAM_RUN_RIDGE` (default 1e-6, as prev).
- Add `R119_NGRAM_FIT_BATCHES='256'`, an existing env, from 64. The ring then holds the last 256 captured fit batches: 4.2 M positions, about 180 k hits for 32 values.
  - Captures already run every 2nd update from 0.80 (f7b env), so there is no device change.
  - Rank-0 host RAM rises by about 80 MB.
- Env for the package: f7b-4h.env + `R119_NGRAM_GATE='run'` + `R119_NGRAM_FIT_BATCHES='256'`.

**Measurement** (device about 6-10 min, BPB only, after f7b's scorers finish ~time withheld):

1. `cp P/dump/scoredump_f7bpkg.py.txt <tmp>/scoredump_f7b.py`. This is f7b's package `train.py` plus a read-only `_ng_dump` in `ngram21_mix_logits`.
   - CPU check done: its mixture is bitwise equal to the package's on f5's real table.
   - It writes, per call: x, hit, tok, cc, lp_y, lp_tok, lp_max, agree and G.
2. Run `run_full_pkg.sh`'s `bpb_cmd` (`prepare.py eval-public ... --batch-size 1 --seq-len 1024 --eval-tokens 2097152 --timeout-seconds 1200`) with the same env, with two changes:
   - `--train-py <tmp>/scoredump_f7b.py` and `--checkpoint .../full-14400-f7b-20261103-01-02/final.pt`;
   - `R153X_STORE_DUMP=/mnt/frontier-data/frontier-tmp/153-agents/memory/dump/f7b`.
   - Under the device lock, with the coordination-file note, as the 119 ablations did. No checkpoint copy is needed.
   - **Check:** the printed val_bpb must equal f7b's own eval-public val_bpb exactly, since the dump only reads.
3. On the CPU (about 1 min): `DUMP=.../dump/f7b SRCFN=P/rungate/src_rungate.py.txt TB=/mnt/frontier-data/neuron_competition_r2/tokenizer/token_bytes.pt nice -n 19 <venv python> P/dump/gate_eval.py`.
   - It prints the model BPB and V0, the stored G[cc, prev], which must be within about 1e-4 of the scorer (it drops position T−1 of each row).
   - It then prints 2-fold cross-fitted variants: V1 refit G[cc, prev], **V2 G[cc, run8] = C4a**, V3 +agree, V4 run8+agree, **V5 run8+agree+pmax8 = C4b**, V6 run8+p_tok8, V7 run8+agree+p_tok8 (scoring-only features, an upper reference).
4. **Decision** (predeclared):
   - Ship C4a if V2 − V1 ≤ −0.0002.
   - V1 − V0 measures how much the in-run fit loses to the train/val domain shift. If it is ≤ −0.0005, a larger fit ring helps more, and FIT_BATCHES=256 is justified on its own.
   - Consider C4b for a later package only if V5 − V2 ≤ −0.001.

### 2.3 CPU validation already done (`P/rungate/test_rungate.py`, `P/dump/test_dump.py`, `P/dump/gate_eval.py` on a synthetic dump)

- The state function equals a brute-force loop on all positions.
- The fit with nstate=3 is **bitwise equal** to the parent's G and stats.
- The prev mixture through the patched code is **bitwise equal** to the parent's.
- The run mixture is normalised and causal: changing tokens after t at three cut points leaves log q[:t] bitwise unchanged.
- Format round trip `v2+prev+run` → (two_choice False, gate_prev True, run True); `v2+prev` → run False.
- The dump copy, built from both the source and the unparsed package text, parses. Its scores are bitwise the package's on f5's real store.
- `gate_eval.py` runs end to end on a 2,048-file synthetic dump. Its numbers are code-path checks only: the synthetic probabilities are not real.
- Still to do: package build (`build_pkg153.sh`) stream == bef586a1 and fold check; `make lint/check`; a finalize-path check (an 1800 s package check, or a CPU `ngram_finalize` unit test with a tiny store).

## 3. More heads if the host gets faster (question 3)

**Data:**
- 8 → 10 heads (108): −0.0057 loss at 2,000 matched updates; host +13 ms.
- 8 → 16 (111 s01 / 115): −0.0027 BPB at 2,000 updates. At four hours: −0.0004 with 9% fewer updates, about −0.0045 at matched updates; CORE −0.0069 raw, about −0.003 after the update correction; lambada −0.021/−0.018/−0.024 in all three measurements.
- 8 → 24 (111): −0.0034 at 2,000 updates. Official −0.0035 at four hours with 15% fewer updates, about −0.010 at matched updates.
- Heads 9-16 gave 81% of the 24-head gain at 2,000 updates.
- 148: 16 × 3·2^26 −0.024 loss at 1,000-1,500 updates, 0.916 vs 0.86 s.

**Model:**
- ΔBPB(n) = −b_h·log2(n/16) + 0.0004 per 1% of step + reserve.
- b_h is 0.0045-0.006 by the four-hour fits and about 0.002 beyond 16 heads by the 2,000-update split. I use 0.002-0.006, central 0.005.
- Heads 17-20 are order 4 (`_HM8_EXTRA_ORDERS`, T:24172).
- f5's host: `busy max` 662 ms of an approximately 800 ms step (aggregate 323 + apply 150 + gather 121 ms), about 41 ms per head. If linear, 19 heads fit in 786 ms and 20 heads (828 ms) bound the step unless the host gets faster.

| heads | ΔBPB at equal step (range) | +reserve (21 s/head) | ΔCORE (lambada) | Δcomp at equal step | break-even step increase |
|---|---|---|---|---|---|
| 17 | −0.0004 (−0.0002..−0.0005) | +0.00006 | −0.0004 | +0.0002 | ~0% |
| 18 | −0.0008 (−0.0003..−0.0010) | +0.00012 | −0.0008 | +0.0005 | ~0% |
| 19 | −0.0012 (−0.0005..−0.0015) | +0.00018 | −0.0011 | +0.0006 | ~0% |
| 20 | −0.0016 (−0.0006..−0.0019) | +0.00024 | −0.0015 | +0.0007 | ~0% |

- BPB alone: a positive result for 20 heads needs the step to stay within about +3%.
- **On the composite, more heads have not paid:** CORE fell in every head measurement (115's rule closed the line on composite).
- So even a free host gives about 0 composite. This is not a lever for the final run. It belongs to a BPB-only goal or to a design that fixes the lambada loss.

## 4. Training-side levers (question 4), risk-ranked

| Rank (safest first) | Lever | ΔBPB | Risk | Use |
|---|---|---|---|---|
| 1 | Late EMA blend/start tweaks | about 0 (121: −0.00024) | none | skip (no gain) |
| 2 | Cooldown floor (0.02 → 0 / 0.08) | about 0 (130: −0.0001 official; 121: −0.0008 at probe, confounded) | none | skip |
| 3 | C3 row β1 = 0 | 0 to −0.001 | low to moderate (stacking with the floor) | 1800 s probe; ship only if ≤ −0.0008 |
| 4 | WD ×0.75 | −0.001 to −0.002, CORE 0 to −0.0025 | NaN (137), CORE | only on a positive `sub-69569500`; never together with item 3 |

## 5. Tonight: top 2-3 to implement

1. **C4a run gate + FIT_BATCHES 256**:
   - add as section 20 (`P/rungate/patch_rungate.py`, ready);
   - build f8 = f7b-4h.env + `R119_NGRAM_GATE='run'` + `R119_NGRAM_FIT_BATCHES='256'`;
   - training stream must equal bef586a1;
   - decide with the 6-10 min dump measurement at ~time withheld (§2.2).
   - Zero training risk: if V2 does not pass, the final run is f7b unchanged.
2. **Dump measurement on f7b's checkpoint** (tools ready). It also prices C4b for any later package.
3. **At most one training-side change, chosen by evidence:**
   - WD ×0.75 if 141's official result has arrived and is positive;
   - otherwise C3 β1 = 0 only if its 1800 s paired probe (about 1 h device, e.g. time withheld Z) passes ≤ −0.0008.
   - If neither condition holds, keep f7b's training.

Prototype files: `P/feat.py`, `P/gate_proxy.py`, `P/slots.py`, `P/load_store.py` (store extraction); `P/rungate/{patch_rungate.py, src_rungate.py.txt, test_rungate.py}`; `P/dump/{patch_dump.py, scoredump_f7bpkg.py.txt, gate_eval.py, test_dump.py}`; `P/lossdiff.py` (f7b vs f5 loss windows).
