# Moonshot data ideas ( ~ Z; CPU only, web review)

Brief: compliant data ideas, beyond the lanes and the earlier reviews (`web-cross-task.md` L1-L7, `next-core.md`,
`next-run-plan-20261103.md`), that could move the composite (0.97425·BPB − 1.36722·CORE − 0.12146) from ~0.06 toward
≤ 0.0259. Reference: f5 four-hour 0.696252 / 0.361754 (local composite 0.0623).

**Bottom line.** No data idea here plausibly reaches −0.036 by itself. Two cheap ideas (1, 2) have a central estimate
of −0.002 to −0.003 each. One genuine moonshot (0) could give ~−0.01 to −0.015 if it reproduces the leaders' "pay BPB for
CORE" trade, but our own record (runs 63 and 114) points the other way, so its probability is ~10%. The rest (3-5) are
either too slow to build in this window or expected to lose.

## 0. Facts used throughout

**Composite break-even.** ΔCORE must exceed 0.713·ΔBPB.

**Displacement cost, calibrated on our own four-hour and official runs:**

| Source | Change | BPB cost | Cost per 1% of tokens |
|---|---|---|---|
| Run 114 (official, `sub-dd22c259`) | late 25% of tokens replaced by cue-selected *natural* documents | +0.0044 | **~+0.00018** |
| Run 119 package-02 vs 103 (four-hour) | 6.7% *re-laid* (reformatted) tokens, whole run | +0.0029 | **~+0.00045** |
| f2b vs f2 (four-hour) | whole-run bracket items | +0.0035 | (bracket share not isolated) |

Shifting toward other *natural* shard documents costs about 2.5× less per token than re-laid text.

**Supply: the far-end reader already holds a 16× surplus of fresh documents.**
- `R119_RELAID_EXTRA=16` with `_extra_documents` / `_mined_in_process` reads about 496M far-end documents in a four-hour
  run, against ~31M stream documents. Today these documents feed only the miners.
- Promoting some of them whole into the stream costs no repetition and no new reader.
- The miner process (`_mine_extra`) would also return the document text when a rule fires. The packer takes promoted
  documents through the existing ordinary-document path: `repeats` / `_select_documents`, under a lane-style share cap
  (the `R151_LANE_CAPS_*` machinery, new lane name `promo`).

**Class counts.** Measured on shards 03217 and 05888, 30 row groups each (30,720 documents per shard), with nice 19 and
2 threads; scripts are in the session scratchpad. Shares are of documents / of whitespace words.

| Class (regex rule) | docs | words | Far-end supply in a 4 h run |
|---|---|---|---|
| Q→A pairs ≥ 3 (question line followed by an answer paragraph of ≥ 20 words) | 4.9% | 11.6% | ~24M docs |
| Q→A pairs ≥ 2 | 7.7% | 15.7% | ~38M docs |
| question title, ≥ 150 words ("ELI5-like") | 4.9% | 5.6% | ~24M docs |
| labelled Q/A ≥ 4 lines | 6.0% | 7.7% | ~30M docs |
| how-to / steps / imperative lists | 7.1-7.3% | 14-16% | plenty |
| first-person past narrative | 0.6-0.75% | 0.65-0.93% | ~3.5M docs |
| fiction-like (said/asked + 3rd person + quotes + past tense) | **0.08%** | **0.09%** | ~0.4M docs (~0.3B words) |
| synthetic-textbook signature (Cosmopedia-style openings and phrases) | 0.7% | 0.9% | ~3.5M docs |
| story openings ("Once upon a time", "Title:") | 0.24% | 0.25% | ~1.2M docs |
| fact-density top 3% (numbers + multi-word names + "is a / born in / located in") | 2.7% | 2.3-2.5% | n/a (repeat) |

Readings:
- **ClimbMix is narrative-starved.** Fiction is about 0.1% of words. LAMBADA (book passages), COPA, Winograd/Winogrande
  and HellaSwag's ActivityNet half are narrative.
- **ClimbMix is already QA/FAQ-rich.** 12-16% of words sit in documents with explicit Q→A pairs, mostly SEO
  explainers.
- **ClimbMix is already curated toward benchmarks.** CLIMB searched its cluster mixture against reasoning benchmarks,
  and its sources (Nemotron-CC, SmolLM corpus) are already classifier-filtered. That is why DCLM-style "select
  educational/instructional" moves give us so little (runs 63, 114, 126, the AutoData consensus).

## 1. Idea 0 (moonshot): "buy CORE with BPB" — post-warmup Q→A-document share of 20-35% from the fresh surplus

**Mechanism**
- From progress 0.25 to the end, replace a share s of stream documents with *fresh* far-end documents of the Q→A-pairs
  ≥ 2 or question-title class. Natural text only, whole documents, no reformatting.
- The positive class is DCLM's best one (OH-2.5 + ELI5: a question followed by an explanatory answer). Here it is chosen
  by rule, with no classifier needed.
- Before 0.25 the stream is f7b's bit for bit, which avoids q1's warmup bifurcation.

**Why it is the moonshot.** shiv's last step (+0.0204 CORE, +0.0095 BPB, constant model size) has this signature:
- at our natural-shift calibration (+0.00018 BPB per 1%), +0.0095 BPB is a ~50% shift of tokens;
- at our re-laid calibration (+0.00045 per 1%), it is ~20%.

If we get the same CORE/BPB exchange rate (2.1 CORE per BPB), s = 0.35 gives about +0.006 BPB and +0.013 CORE, so
**Δcomposite ≈ −0.012**.

**Evidence**
- *For:*
  - DCLM: instruction/ELI5 positives give the largest CORE gain of any filter, +2.7 CORE points at 1B-1x over
    heuristics; best 7B-1x 41.0 with uni+bigram fastText.
  - WebOrganizer (Wettig et al. year withheld, 1B): a format mixture alone lifts the average from 51.6 to 53.4 (HellaSwag 57.5 to
    60.9). Their MMLU-targeted mixture promotes "Q&A forum" and "academic writing".
- *Against:*
  - Run 63, whole run with explanatory cues: official CORE −0.014.
  - Run 114, late explanatory anneal: CORE −0.0098 and official BPB +0.0044. The CORE loss was in commonsense tasks
    (CSQA, Winograd, COPA, PIQA, ARC-C).
  - Our Q→A class overlaps that register: half the samples are SEO explainers.
  - ClimbMix already holds 12-16% of its words in this class, so s = 0.35 roughly triples it.
  - Run 119 four-hour: probe CORE gains from layouts vanished at four hours while their BPB cost stayed.

**Expected effect and probability**
- If it works: ΔBPB +0.004..+0.007, ΔCORE +0.008..+0.015, so Δcomposite −0.003..−0.016.
- If it fails (63/114-like): ΔBPB about +0.005, ΔCORE about −0.005, so Δcomposite about +0.012. It would not ship,
  because a probe and a four-hour run gate it.
- **P(net gain) ≈ 10%.**

**Effort.** About 3 h:
- add a promoted-document return to `_mine_extra`;
- add a bounded pool and the `promo` share cap in the packer, with a progress gate;
- CPU stream-hash identity to the gate; rank-0 audit of the delivered share.

**Probe.** Yes for BPB, partly for CORE. The BPB cost appears at 1,800 s. A CORE gain of +0.01 is about one probe-noise
unit, so it needs the paired traces (CSQA/ARC/OBQA soft p_gold) and the target/protected sums. Use s = 0.2 for the
probe. Go to four hours only with ΔBPB ≤ +0.004 **and** ΔCORE ≥ +0.008 against the f7b check (0.798370 / 0.249611).

**Compliance.** ALLOWED: selection and reordering of shard text. Q→A/quiz pages are the most likely place for CORE
items (ARC/OBQA/CSQA questions on quiz sites), so the existing 13-gram CORE audit must run on the promoted documents
of a CPU replay before any device run. Use it as an offline audit, not an in-run filter, so that no CORE-derived
n-grams enter the training code.

## 2. Idea 1: rare-register rebalance at small dose — narrative/fiction, stories, step tutorials, question-title explainers

**Mechanism**
- From progress 0.25, promote fresh far-end documents of the rare registers by large *relative* factors at a small
  *absolute* dose. Total +3% of kept words:

| Register | Natural share of words | Target share | Factor |
|---|---|---|---|
| fiction | ~0.09% | 0.8% | ~9× |
| first-person narrative | ~0.8% | 1.6% | 2× |
| story / step-tutorial openings | 0.25% | 0.75% | 3× |
| question-title explainers | 5.6% | 6.6% | small |

- The design principle is that BPB cost scales with the absolute shift, while a register skill should scale with
  relative exposure. Supply is fresh (0.3B fiction words available against ~0.1B needed), so nothing repeats.
- This differs from the next-run plan's item 3 (late repeat of how-to documents) in three ways: it runs the whole run
  after warmup, it uses fresh documents, and it aims at the narrative-starved tasks.

**Evidence**
- WebOrganizer format mixing: HellaSwag +3.4 at 1B; tutorials are promoted for HellaSwag.
- Run 114's per-task losses were the commonsense/narrative tasks when the stream narrowed toward explanatory prose. This is the mirror-image move.
- Our traces put LAMBADA's errors at the first content token, and the lanes cost LAMBADA −0.021 in run 119.
- ClimbMix has almost no fiction.

**Expected effect**
- LAMBADA +0.01..+0.04; HellaSwag ×2, COPA, Winograd, Winogrande, PIQA +0..+0.01 each. That is ΔCORE +0.001..+0.005
  (central +0.0025).
- ΔBPB +0.0003..+0.0008 (3% × 0.00018 = +0.0005 central).
- **Δcomposite −0.0066..+0.0004, central −0.0029. P(gain) ≈ 45%.**

**Effort.** About 2-3 h. It shares all the plumbing of idea 0; only the rules and the cap differ. Ideas 0 and 1 can be
one switch with two configurations.

**Probe.** Partly. LAMBADA has 5,153 items and is one of the stable tasks, so the mechanism can be read at 1,800 s
against the paired control; HellaSwag too. The CORE sum needs four hours.

**Compliance.** ALLOWED: register-level selection of shard text, with no authored text. Rules are chosen by design
(CORE scores may guide design choices; CORE content may not enter training). Web fiction can contain BookCorpus novel
text, which is LAMBADA's source, so the promoted fiction must pass the 13-gram CORE audit (offline replay).

## 3. Idea 2: spaced multi-epoch "knowledge core" (whole run, against forgetting)

**Mechanism**
- Bank the top ~3% of *stream* documents by an in-run fact-density score: numbers plus multi-word names per 100 words,
  plus 3× the definitional patterns. This is 2.3-2.5% of words, measured; add the junk gate.
- Replay each banked document twice: once ~0.2 progress later, once in 0.75-0.95. The late replay replaces L7.
- Use the existing `repeats` queue (as the textbook repeat does), or the `R153_QA_REPLAY` bank mechanism for the
  progress-scheduled second replay.
- Dose: about +4.8% of tokens are repeats.

**Evidence**
- Muennighoff et al. 2023: up to 4 epochs is nearly as good as fresh data.
- Fang et al., NeurIPS year withheld ("Datasets, Documents, and Repetitions"): up to 10 epochs of an aggressively filtered set
  beat one pass over a 10× superset, and setting *per-document* counts by value builds better datasets for a fixed token
  budget.
- Physics of LMs 3.3 (Allen-Zhu & Li): facts need ~100-1000 exposures, and junk dilutes knowledge capacity.
- Chang et al. year withheld: acquired facts are forgotten on a power law, so spacing matters.
- Our traces: Jeopardy, wikidata, CoQA, SQuAD and LAMBADA fail mostly at the first *content* token. This is a
  knowledge failure, not a format one.

**Expected effect**
- ΔCORE 0..+0.005 (Jeopardy, wikidata, ARC, OBQA, SQuAD); ΔBPB +0.0005..+0.0015.
- **Δcomposite −0.0064..+0.0015, central −0.0019. P(gain) ≈ 30%.** Fact-density rules are crude: run 126's lexical rule
  selected nothing useful.

**Effort.** About 1.5-2 h, using existing mechanisms. CPU stream identity to the first replay.

**Probe.** No. Knowledge tasks sit near the floor at 1,800 s and spacing needs the long horizon. Four hours only.

**Compliance.** ALLOWED (repetition of shard text).

## 4. Idea 3: in-run bootstrapped DCLM classifier as an AutoData-style "repair" selector (next window, not this one)

**Mechanism**
- Mirror our best AutoData probe recipe (`core_gemini3pro_step93`): 2/3 random backbone plus 1/3 chosen as the top 20%
  of 5× candidates within length cells.
- Use only in-run features, fitted on early stream text:
  - a hashed uni+bigram logistic regression whose positives are documents where our miners fired or with ≥ 2 Q→A pairs,
    and whose negatives are random documents;
  - a hashed 3-gram count log-perplexity from host count scratch, discarded (allowed: AWS date withheld answer 2);
  - n-gram distinctness, with the 5% tails dropped.
- Candidates come from the far-end surplus.

**Evidence**
- Our own probe results on this pool, with external features:
  - gemini +0.0126 CORE at +0.0006 BPB; gpt55 +0.012 at +0.0012; valbpb-gemini +0.010 at −0.0007;
  - against that, the three-recipe consensus −0.006 and the strong-perplexity recipe (opus47) −0.012 CORE at +0.005 BPB;
  - none of it is confirmed at four hours.
- An in-run n-gram and logistic-regression proxy is weaker than Qwen-0.5B perplexity plus WebOrganizer.

**Expected effect.** ΔCORE 0..+0.006, ΔBPB 0..+0.0015, Δcomposite central −0.003. P ≈ 20-25%.

**Effort.** 5-8 h. The host runs at load ~200 on 192 cores during training; CPU table work already takes ~620 of 800 ms
per step, and scoring 5× candidates competes with it. **Not feasible before time withheld.**

**Probe.** Partly (BPB, and a CORE sum at ±0.01).

**Compliance.** ALLOWED if every fit happens inside the timed run on permitted shards and nothing is saved.

## 5. Idea 4 (do not run): Dolmino-style decay mix from the cooldown start (progress 0.5) at a 25-50% share

- The "decay data" the request asks about. OLMo 2's Dolmino and SmolLM2's anneals get their gains from math,
  instruction and synthetic data we cannot use. The web part of Dolmino is DCLM top-fastText, which ClimbMix already
  reflects.
- Our record:
  - run 114 (late 25% explanatory): CORE −0.0098, official BPB +0.0044;
  - q3a (more late format dose): −0.011;
  - run 119 four-hour: probe gains vanished.
- Expected: ΔBPB +0.0045..+0.009 (25-50% × 0.00018), ΔCORE −0.01..+0.01, so **Δcomposite central about +0.007 (worse). P ≈ 10%.** The only cheap variant worth keeping is already L6 (spread the late lanes from 0.65).

## 6. Idea 5 (do not run): RHO-1 / self-distillation with an in-run reference

- RHO-1 masks 30-40% of tokens from the loss. Val BPB scores every token, so the dropped tokens' BPB degrades.
- A reference or EMA teacher forward costs about +33% of step time. By our throughput record that is about 25% fewer
  updates, ≈ +0.006..+0.01 BPB, before any gain.
- The free variant replays rows by their training loss (per-row loss on host, 16 floats per step). It has no good
  evidence: high-loss rows are mostly noise.
- **Δcomposite ≥ +0.005. P < 5%.**

## 7. Ranking (expected Δcomposite × probability) and fit to the window

| Rank | Idea | Central Δcomp if it works | P | Product | Probe-readable | Build | Fits before time withheld |
|---|---|---|---|---|---|---|---|
| 1 | 1 rare-register rebalance (+3%) | −0.003 | 0.45 | −0.0013 | mechanism (LAMBADA, HellaSwag) | 2-3 h | yes |
| 2 | 0 Q→A share 20-35% (moonshot) | −0.012 | 0.10 | −0.0012 | BPB yes, CORE barely | 3 h (shares 1's plumbing) | yes, one probe |
| 3 | 3 in-run DCLM repair selector | −0.003 | 0.22 | −0.0007 | partly | 5-8 h | no |
| 4 | 2 spaced knowledge core | −0.002 | 0.30 | −0.0006 | no | 1.5-2 h | four-hour only |
| 5 | 4 Dolmino decay mix | +0.007 | 0.10 | ≈ 0 / negative | yes | 1 h | do not run |
| 6 | 5 RHO-1 / self-distill | ≥ +0.005 | <0.05 | negative | yes | high | do not run |

**Suggested schedule**
1. Build the `promo` switch (ideas 0 and 1, default off) now. Check the CPU stream hash against f7b through
   progress 0.25 and audit the delivered shares on rank 0. Run the 13-gram CORE audit on the promoted documents.
2. Device free at ~time withheld Z: one paired 1,800 s probe, either idea 1 (safer, mechanism readable) or idea 0 at s = 0.2
   (the only one with a ≥ 0.01 payoff). Probing both needs two hours of device time the plan does not have, so choose
   by appetite for risk.
3. The final four-hour run (start ≤ time withheld) adds only the probed idea, under the predeclared gates: idea 1 needs
   LAMBADA up and BPB ≤ +0.001; idea 0 needs ΔBPB ≤ +0.004 and ΔCORE ≥ +0.008. Idea 2 enters a four-hour run only if a
   second slot exists.
4. Even with ideas 1 and 2 both landing, the expected total is about −0.005. Reaching ≤ 0.0259 still needs about
   −0.01 BPB from the model side, which these data ideas do not supply.

## Sources

- DCLM, Li et al. year withheld: https://arxiv.org/abs/2406.11794 (fastText OH-2.5+ELI5; 41.0 CORE at 7B-1x)
- WebOrganizer, Wettig et al. year withheld: https://arxiv.org/html/2502.10341v2 (Table 1: default 51.6, format 53.4, topic×format 54.6; HellaSwag 57.5 → 60.9)
- Muennighoff et al. 2023, Scaling data-constrained LMs: https://arxiv.org/abs/2305.16264
- Fang et al., NeurIPS year withheld, Datasets, Documents, and Repetitions: https://papers.neurips.cc/paper_files/paper/2025/hash/2aba6ec20299931d46ddeefd5ddcb442-Abstract-Conference.html
- CLIMB / ClimbMix, Diao et al. year withheld: https://arxiv.org/abs/2504.13161
- PreSelect, ICML year withheld: https://arxiv.org/abs/2503.00808 (fastText selection 10× compute claim; external scorer, not usable)
- Our record: runs 62/63/71/72 (selection, official), 114 (anneal), 119 (AutoData probes, package four-hour), 125, 126,
  153 (q1, q3a, f2, f2b, f5) reports.
