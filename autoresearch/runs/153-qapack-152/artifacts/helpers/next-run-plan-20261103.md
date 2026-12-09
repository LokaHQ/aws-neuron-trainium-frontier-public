# Next-run plan from the traces and four web reviews ( ~)

Sources: `web-mc-commonsense.md`, `web-reading-qa.md`, `web-symbolic.md`, `web-cross-task.md` (this folder), plus the
four-hour traces (f2, f2b, r148, r119; `../core-headroom-*.txt`, `../traces-*`).

## Common conclusion

Layout levers sum to about +0.005 to +0.015 CORE across the 22 tasks:
- multiple choice +0.002-0.008;
- reading/QA +0.003-0.007;
- symbolic +0.005-0.012;
- cross-task +0.005-0.015 (the ranges overlap).

No published result reaches +0.02 CORE from the layout of a fixed curated pool at ~1B. CORE 0.381 (composite < 0.025)
therefore also needs about −0.01 BPB. The four-hour gains so far came from removing answer biases (copying, priors),
not from more format tokens: extra late format dose is saturated (q3a < q2). Displacement is the main risk: run 119's
re-laid tokens cost LAMBADA −0.021 and Jeopardy −0.024.

## f6 = f5 (if qamc is not negative) + late-only, low-dose items, all on f2's stream before progress 0.75

| # | Item | Target | Expected 4 h ΔCORE | Tokens | Build |
|---|---|---|---|---|---|
| 1 | `R153_BRACKET_LATE=2` (late extra repeats of bracket items) | Dyck 0.84 -> 0.93-0.97 | +0.004-0.006 | +~0.6% late | env (built, CPU-checked) |
| 2 | `R153_QA_REPLAY='extqa,arith'` (late replay of the documents' own arithmetic) | operators | +0.0002-0.0009 | small | env (stream hash to verify) |
| 3 | late repeat of tutorial / how-to documents (regex, natural text) | HellaSwag x2, PIQA | +0.0005-0.0025 | capped | new switch, low effort |
| 4 | long eval-shaped letter/yes-no sessions (rows filled, some starting mid-item; same items) | cropped few-shot prompts (BoolQ, SQuAD, CSQA) | +0.002-0.006 | 0 | new switch, low-medium |
| 5 | long-passage yes/no items | BoolQ (P(yes) falls with passage length) | +0.001-0.002 | 0 within the cap | new switch, small |

Not now: BVALID v3 (could go negative, needs a probe), ANS_LOWERFIRST late (the forked miner makes late gating complex),
format-grouped packing (medium effort, speculative), language-id / repeat_copy (no natural supply), knowledge-recall
items (four-hour only, medium-high), topical regrouping, perplexity/RHO-1 selection, more format dose, WD x0.75
(Singh et al.: L2 helps in-context learning persist).

Decision after f5: if f5's CORE >= f2's − 0.002 at BPB <= f2 + 0.0015, f6 keeps qamc; otherwise f6 = f2r + items 1-5. Single four-hour runs resolve only about ±0.004 CORE, so read every change through paired traces.

## Architecture side (three more reviews, ~ Z: `arch-backbone.md`, `arch-memory.md`, `arch-optim.md`)

None of the three found a lever near −0.01 BPB at our scale in the time left:
- **optimizer and schedule:** −0.001 to −0.004 total. Our optimizer already is the year withheld speedrun record's: NorMuon,
  polynomial maps, cautious WD, momentum warmup;
- **memory tables:** −0.002 to −0.004. Host time limits us: table work takes ~620 of 800 ms per step, which closes the
  best per-byte lever, more heads;
- **backbone:** best three about −0.0023, at most −0.0055: partial key offset (needs kernel DMA changes), backout, gated
  attention on 2-4 layers. Combined, perhaps −0.004 to −0.008 if everything lands, each change near the ±0.002 noise.

Selected, by measurability and cost:

| Lever | Expected 4 h ΔBPB | Cost | Test |
|---|---|---|---|
| C1 `R153_ROW_LR_FLOOR=0.4`: rows keep >= 0.4 of their LR in the cooldown (section 19, built) | −0.0005 to −0.0015 | none (host-side scalar) | 1800 s probe `rlf`, exactly paired with q2 until lrm < 0.4 |
| WD x0.75 (`R153_WD_MULT`, built) | −0.001 to −0.002 | NaN risk; CORE risk (Singh et al.) | four-hour only; only with run 141's official result |
| Backout / partial key offset / gated attention | −0.0006 to −0.001 each | kernel or forward-path work, HBM | not in this window |

## Device schedule (reservation ends ; the last four-hour run starts by ~)

1. ~time withheld Z: f5 CORE -> qamc keep or drop.
2. ~time withheld Z: probe `rlf` (C1 vs q2: keep if val_bpb <= q2 − 0.0008 and CORE not worse beyond noise).
3. ~time withheld Z: four-hour f6 (or f6n), plus C1 if it passes (a rebuilt package).
4. ~time withheld Z: final-candidate decisions from f5/f6 and traces; four-hour #2 with every passing item (~time withheld -> ~time withheld).
5. ~time withheld Z: optional four-hour #3 (replicate the best, or add WD x0.75 if the portal result is positive) -> ~time withheld.
