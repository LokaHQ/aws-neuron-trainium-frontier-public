# Run 104: Fused EP4 MoE on the run-92 backbone, 15 x 1536 with 2048-wide experts

## Idea

Replace each MLP of run 92 with four top-1 experts, one expert per rank in EP4 groups, keeping run 92's attention/residual backbone, unweighted next-token loss, Engram gates and 34.36B gradient-trained hashed memory. On date withheld the user also selected run 101's final native/re-laid text layouts and loader improvements, with ordinary unweighted CE on every target. The first design was 19 x 1536 with 4608-wide experts (dense-matching active compute). It did not fit HBM, so the shipped design is **15 x 1536 with 2048-wide experts**, 871.5M dense-side parameters and **588.3M active per token** (run 92's dense model: 800.7M active), plus the same 34.36B host-memory rows. The earlier "651M active" figure belongs to the 19-layer variant and was quoted for this model by mistake.

## Hypothesis

More conditional capacity improves BPB/CORE without the token deficit of deeper dense models or serial experts. The joint text hypothesis (run 101's layouts at 1536 width) had no isolated CORE result before this run. Predeclared learning falsifiers: step-20 loss above 7.5, or three consecutive 100-update samples after update 500 with dropped tokens above 0.5% or any layer's top-expert share above 60%.

## Changes

Final source SHA256 `669ee78ed4f6...` (full hash in [experiment-plan.json](artifacts/experiment-plan.json)); earlier hashes are in its `source_history`.

- **Fused layer** (`_MoeFused`, `dispatch="fused"`): explicit-backward custom autograd function. Each token owns at most one slot, so dispatch, combine and both backward passes are row gathers (no `index_add`). The slot plan is a two-level matmul scan instead of argsort/cumsum. Routing semantics (first `capacity/4` tokens per expert in row order, FP32 router logits, unbiased softmax gate, delayed loss-free balance bias) equal the eager all-to-all path, verified bitwise against it on device (output and expert gradients bitwise; input gradient 2.2e-3, router gradient 3.1e-3 relative L2).
- **Compiled glue islands**: logits+softmax, plan+gather, post (with the block's residual add), backward pre/post. The logits island is kept separate from the plan/gather island: fused into one graph they measured 30 ms instead of 2 ms.
- **Gather as clamp + mask** instead of `cat` + `index_select` (1.36 ms to 0.42 ms, bitwise identical).
- **Batched routing bookkeeping**: statistics as one op per layer, stacked `[L...]` state, vectorized bias update (about 35 ms to about 8 ms per step).
- **Router weights split into three bf16-exact parts** once per update so the compiled fp32 matmul stays accurate.
- **Collective prewarm** (ported from run 88) so the gradient-sync collectives load before activations fill HBM; **MOE_SAVE_HIDDEN_LAYERS = 4**; depth 15.
- **Controller fixes**: host-memory scratch root is created, the screen's stop guard no longer counts compile-era steps, routing evidence rows follow the model depth.
- **Predeclared gate waived once**: `MOE_DROP_GATE_FRACTION` 0.005 to 0.05, on the user's explicit order after probe-1800-02 stopped at step 700 (see Results). Recorded in the plan's `drop_gate_waiver` with its evidence. It is a post-hoc waiver, not a prediction.

Compliance is unchanged from run 92's: eligible weights start without corpus statistics and train only through the model's own output-loss gradients; non-parameter bytes stay below 1 GiB; training text comes from shards 00000-06499 with the run-101 layouts. The probe checkpoint is 72.2GB (`param_bytes` 72,205,319,156). No CORE content enters training.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

**1800 s probe `probe-1800-03`** (source `669ee78e`, native-22 and compile-26 as proofs; training charged 1766.4 s of 1800 s; both pinned scorers exited 0; CORE eval 802.5 s):

**1800 s probe:**

- **Dense 1536x19 (run 101 probe-03)** — val_bpb: **0.826006**; CORE: **0.194630**; step time: 0.787 s
- **Dense 1024x26 (probe-01)** — val_bpb: 0.831786; CORE: 0.184594; step time: 0.657 s
- **104 MoE 15x1536, 2048 experts** — val_bpb: **0.833837**; CORE: **0.184789**; step time: 0.863 s
- **Dense 2048x10 (probe-02)** — val_bpb: 0.836176; CORE: 0.192077; step time: 0.806 s

The probe made 1,946 updates (2,040,528,896 tokens). Against the dense 1536x19 the MoE is 0.0078 BPB worse and 0.0098 CORE lower. It trained about 8% fewer steps (1,946 against about 2,100) with 27% less active compute per token, so the gap does not isolate the MoE effect. Per-task CORE (centered): ahead of dense 1536x19 on 7 of 22 tasks (commonsense_qa +0.081, agi_eval_lsat_ar +0.033, winograd +0.029), behind on 14 (copa -0.100, bigbench_dyck_languages -0.079, openbook_qa -0.048, boolq -0.029, arc_easy -0.026). Several of these tasks are small and noisy (copa has 100 examples).

Smoothed training loss at matched wall-clock (same data order, same wall-clock LR schedule): the MoE led the dense 1536x19 by 0.06-0.09 through 600 s (3.314/3.064/2.903 against 3.403/3.124/2.990 at 200/400/600 s) and was level by 700-800 s. The routing gate readings stayed healthy: dropped tokens 2.08% (step 500) falling to 1.0% (step 1800), top expert share 26-29%.

**`probe-1800-02`** (source `cba684e5`) stopped itself at step 700 on the drop-rate falsifier (2.08%, 1.78%, 1.43% at steps 500/600/700 against a 0.5% limit; top share 28%, loss 2.99, no crash). The user waived that one gate to 5% and the probe was rerun as `probe-1800-03`; the first 700 steps were reproduced exactly.

**Step time** (300 s screens and probe logs): 0.963 s (first valid screen), 0.910 s (batched routing statistics), 0.863 s (final). Warmed device phases, uninstrumented (ms): forward 250, backward 470, gradient sync 52, optimizer 63, routing-bias update 7. Per-layer fenced timing (overstates absolute time): MoE forward 14.6 and backward 18.9 ms per layer, backbone forward 12.4 and backward 23.4 ms per layer. The backward tail is dominated by the embedding-table gradients (wte plus hashed n-gram tables, an FP8 one-hot GEMM shared with the dense lineage).

**Memory.** Depth 19 and 17 ran out of HBM or failed to load the gradient-sync collective at about 22.4 GiB reserved; depth 15 completes a step at 21.7 GiB reserved with no cache trim. Depths 10 and 14 also complete. Expert hidden 4608, 3072 and 2048 all failed at depth 19 at the same occupancy, so expert width was not the lever; the retained activations and allocator reserve were.

**Evidence caveat.** For several hours, three source changes (clamp-mask gather, logits in the island, statistics list) were believed to be running but were not: their refreshes failed a provenance check and the chain did not stop. The screens at 0.906 and 0.907 s were reruns of the batched-statistics source. This was found and fixed (refreshes now abort the chain), and those changes were measured afterwards.

**Evidence.** Plan, source history and waiver: [experiment-plan.json](artifacts/experiment-plan.json). Probe results and dense comparators: [probe-results-20261027-01.json](artifacts/probe-results-20261027-01.json). Local CPU checks: [local-checks.json](artifacts/local-checks.json), [router/provenance chain](artifacts/cpu-router-memory-20261026-02.json). Early attempts: native-01 receipt (`out/probe/native-01/native.json`), [native-01 handoff](artifacts/native-01-handoff-verification-20261026-01.json), [compile-01 handoff](artifacts/compile-01-handoff-verification-20261026-01.json). Final attempts (results-only, from the server; the 72GB checkpoint stays there): native-22 (`out/probe/native-22/native.json`), compile-26 status (`out/probe/compile-26/status.json`), probe-1800-03 status (`out/probe/probe-1800-03/status.json`), probe-1800-03 CORE (`out/probe/probe-1800-03/core.json`), probe-1800-03 scorer status (`out/probe/probe-1800-03/scorer-status.json`), probe-1800-02 (stopped) (`out/probe/probe-1800-02/status.json`). `out/` is git-ignored raw evidence kept locally and on the server; the tracked evidence is under `artifacts/`.

### Official submission

**Latest status: FAILED (`USER_TRAINING_CRASHED`)**, reported by the user after the organizers' four-hour retraining: `train.py crashed (exit=1, status=no_checkpoint): date withheld ... ERROR NRT:nrt_tensor_allocate Failed to allocate nrt tensor UNNAMED`. No official BPB or CORE exists. [Result receipt](artifacts/official-result-20261027-01.json).

**Suspected cause (inference, organizer log not read).** The crash came about 4 h 7 min after submission, at the end of the training budget. Probe-1800-03 logged 108 retried failed device allocations of 1,811,939,328 bytes during finalization, which is 64 x 7,077,888 x 4 B, the fp32 buffer `publish_masters` allocates; the probe recovered, the four-hour run did not. Run 104 held 22.2 GiB reserved with no headroom. [Run 113](../113-moe-fast-104/report.md) gathers into the dead gradient buffer instead and its 1800 s probe finalized with zero failed allocations.

On the user's explicit order, the exact completed-probe source (`669ee78ed4f6d4a081becd9f0eb28044285d05cbb81841e968ef553fce380532`) and unchanged inference wrapper were submitted through the visible side-panel portal as **`sub-b1958898`**, observed **REVIEWING**. Organizer retraining uses the full 14,400-second budget, fresh seed 42 and 64 ranks in LNC2. Official scores are pending; this does not promote the probe or launch work on the shared research server.

Launch command:

```bash
NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py
```

The command omits whole-model `--compile`: this MoE source installs its compiled islands itself and rejects whole-model compilation on Neuron. The upload is byte-identical to the completed 1800-second probe. The existing 5% token-drop waiver is retained. The probe's 76,425 non-parameter bytes were within the 1 GiB allowance; its CORE wall time, including scorer overhead, was 872.54 seconds (the report's 802.5 seconds is the evaluation interval). No local four-hour measurements are claimed.

Verification passed: `make lint`, `make check`, `make autoresearch-check`, the exact-source `prepare.py check` with this launch command, and `support/check_moe104.py` on disposable 4- and 8-rank CPU/Gloo fixtures (dispatch/gradient parity, optimizer reductions, consolidated four-expert reload and FP32 causal, batch-independent, state-preserving scoring). No new device test ran.

## Analysis

- **What was learned about speed.** The step is not limited by host launch count (the training thread idles at 15% CPU) nor by the glue islands alone: batching about 100 small eager ops saved about 50 ms; a gather rewrite that is 3.3x faster standalone saved little in the full pipeline. Async all-to-all did not overlap with kernels on this runtime (3.48 ms sequential, 3.49 ms with `async_op`). A 0.79 s step needs about 60 ms more, which no remaining MoE-glue change covers: the options are fewer or dense layers, an FP8 all-to-all payload (new NKI kernel), or shared-cost work (embedding gradients, gradient sync and optimizer at about 115 ms).
- **What the probe does and does not show.** At 1800 s the MoE is not ahead of the dense baseline on BPB or CORE. The probe covers about 2,000 steps; it cannot show whether conditional capacity pays off at 16,000. It also used 27% less active compute per token, which is a design handicap forced by HBM, not a property of MoE.
- **Limitations.** One seed, one probe per model; smoothed training loss differences below about 0.05 are noise; the dense comparison models differ in shape, not in data or recipe; the MoE scoring path ran all four experts per token in FP32 and took 802 s of the 3600 s CORE limit.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 54 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.


### Recorded evidence

- [official-submission-20261027-01.json](artifacts/official-submission-20261027-01.json)
- [official-status-20261027-01.json](artifacts/official-status-20261027-01.json)

## Conclusion

**Ledger decision:** `pending`.

Not promoted; no local four-hour run. The exact source was submitted on date withheld as `sub-b1958898`; its official four-hour retraining **FAILED** with `USER_TRAINING_CRASHED` (an HBM allocation at finalization is suspected; see the submission record in Results), so no official score exists. Implementation, native validation and a complete scored 1800 s probe exist and are reproducible from this directory. The MoE reaches 0.863 s per step at depth 15 with 2048-wide experts and trails the dense 1536x19 at 1800 s (0.8338 / 0.1848 against 0.8260 / 0.1946). Whether a larger or faster MoE changes that is open.

## Next Ideas

- Hybrid layers (dense MLP in about 6 of 15 layers, MoE in the rest): the cost model puts a MoE layer about 13 ms above a dense one, so this reaches about 0.79 s and raises active parameters per token. Needs a per-layer type flag, a dense branch in the optimizer groups, checkpoint and scoring, and per-layer routing evidence.
- Free HBM so wider experts or more layers fit: save activations selectively, shrink allocator slack, or move the first layers to dense.
