# Run 33: Hashed bigram value tables at 16 blocks

## Idea

Give the early layers bigram memory through lookups that cost almost no compute. [31-depth16-ve3](../31-depth16-ve3/report.md) showed that extra token tables in the attention values are the strongest lever found at 16 blocks: two more unigram tables gave -0.0024 BPB and +0.0088 CORE. This candidate adds tables indexed by the (previous, current) token pair, the conditional-memory idea of DeepSeek's Engram (multi-head hashed N-gram tables) carried in the value-embedding channel that 31 proved.

[14-ngram-embeddings](../14-ngram-embeddings/report.md) failed with a much smaller version. That run used one 8192x128 table at the input of the 9-block model, with a padded projection that cost 9.6% of updates. Here the tables are full-width, they act in the attention values of layers 0-2, and they reuse the existing table kernels and ZeRO tables.

## Hypothesis

At 1800 s, the bigram tables lower BPB by more than the cost of their lookups and table traffic, which is estimated at 4-6% fewer updates than 31. The [plan](artifacts/experiment-plan.json) predeclares the criterion against 31 `probe-1800-01`, with both trusted scorers at 1800 s, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB strictly below 0.822358;
- CORE at least 0.203543 (31 minus 0.005).

The falsifiers are a BPB at or above 31's, a CORE bound miss, or an early divergence: a logged loss above 7.5 at update 20, where healthy depth-16 runs are near 6.7.

## Changes

- `NGRAM_TABLES = 2` adds two zero-initialized [32768, 1024] tables.
  - Table k is indexed by `(a_k * token + b_k * previous_token) mod 32749`, with (a, b) = (31337, 27191) and (30011, 19997).
  - The first position of each row has no previous token and uses the reserved row 32767.
  - The hash is causal, per-row and stateless.
- The bf16 sum of the two tables is added to the value embedding of layers 0-2. Layers 13-15 keep 31's unigram value embeddings.
- The tables train in the value-table AdamW group and are sharded as ZeRO tables (7 tables of the same shape). The packed Muon plan is unchanged at 54 chunks.
- The table gradients use the existing full-row FP8 one-hot kernel on the hashed ids. The token-compact path would map the wrong rows, so it is never used for these tables.
- The tables are built without drawing from the RNG. The CPU checks in [local-checks.json](artifacts/local-checks.json) cover the following:
  - every shared initial weight is bitwise equal to 31's;
  - the initial logits are bitwise equal to 31's;
  - the int32 hash matches an int64 reference;
  - gradients reach exactly the hashed rows;
  - a checkpoint round-trips through the unchanged inference wrapper.

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

`probe-1800-01` completed training and both trusted scorers. It was launched on timestamp withheld by the user session, on the user's decision, while the collaborator's session was paused at a usage limit; precheck33 (time withheld) had passed. Against 31 `probe-1800-01`: 5,163 vs 5,479 updates (−5.8%, 0.346 vs 0.324 s per update), BPB 0.821058 vs 0.822358 (−0.0013) and CORE 0.205378 vs 0.208543 (−0.0032). Both predeclared bounds pass.

![Training loss and sampled step time](artifacts/probe-1800-01-training.png)

### Four-hour validation

`full-14400-01` was launched on timestamp withheld by the collaborator session, on the collaborator's explicit order. It ran 14,400 s from fresh seed 42 and completed both trusted scorers at time withheld. Its first updates repeat the probe exactly: losses 9.8561, 8.1829 and 6.7296 at updates 4, 10 and 20. The [recorded result](artifacts/full-14400-01.json) and [analysis](artifacts/full-14400-01-analysis.json) are exported with verified checksums: [transfer](artifacts/full-14400-01-transfer.json), 49 files.

**14400 s:**

- **Updates** — 33 (bigram tables): 41,682; 31 (four-hour parent): 43,926; 00-baseline: -
- **BPB** — 33 (bigram tables): 0.776292; 31 (four-hour parent): 0.778463; 00-baseline: 0.807847
- **CORE** — 33 (bigram tables): 0.251347; 31 (four-hour parent): 0.250173; 00-baseline: 0.205588

The last logged training loss, 4.88 at update 41,680, comes from the data, not from the model. 31's four-hour run shows the same spike at the same updates (41,660-41,690, up to 4.995) and was back to 2.61 by update 41,760. That fixed stretch of the data stream holds unusual documents, and 33's run ended inside it, at a learning-rate multiplier of 0.02. The scored checkpoint is unaffected.

## Analysis

At equal updates the logged loss stays about 0.02 below 31 from update 200 to 700, so the tables add information per token; the extra 22 ms per update gives back most of that per second. The CORE change is dominated by BoolQ (−0.217 centered); CommonsenseQA (+0.081), AGIEval LSAT-AR (+0.087) and OpenBookQA (+0.027) rise, Winograd (−0.044) and SQuAD (−0.027) fall. CORE took 390 s (31: 245 s) and the checkpoint is 1.6 GB. [Record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json), [transfer](artifacts/probe-1800-01-transfer.json) (45 files verified). Single seed 42.

At four hours the bigram tables beat 31 by 0.0022 BPB and 0.0012 CORE, despite 5% fewer updates. The BPB gain grew from 0.0013 at 1800 s to 0.0022 at 14400 s, consistent with lookup capacity paying off on more tokens.

## Conclusion

**Ledger decision:** `pending`.

Criterion passed. On date withheld the user selected 33 as the probe parent for new experiments; 31 remains the four-hour validated configuration. Most of the added step time is the two bigram-table gradients, which run the FP8 one-hot kernel over all 32,768 rows.

The four-hour validation beats 31, the current four-hour parent, on both trusted metrics. This makes 33 a KEEP candidate; any parent change awaits an explicit decision.

## Next Ideas

- 34: speed work on this source, starting with a compact bigram-table gradient and the fused head backward.
- A trigram head, tables on layers 13-15, or an Engram-style gate driven by the hidden state.
