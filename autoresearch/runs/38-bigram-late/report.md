# Run 38: Bigram tables on all six value-embedding layers

## Idea

Use the bigram memory where it predicts most directly. [33-bigram-ve](../33-bigram-ve/report.md) added two hashed-bigram tables to the value embeddings of layers 0-2. It beat [31](../31-depth16-ve3/report.md) at 1800 s, and at four hours by 0.0022 BPB (0.776292 against 0.778463). The value-embedding slots of layers 13-15, which sit next to the head, still receive only the unigram tables. This run adds the same bigram sum there too, at no parameter cost and almost no compute: three additions per update.

## Hypothesis

Bigram identity near the output lowers BPB at 1800 s at an unchanged step time. The [plan](artifacts/experiment-plan.json) predeclares the criterion against 33 `probe-1800-01`, with both trusted scorers at 1800 s, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB strictly below 0.821058;
- CORE at least 0.200378;
- loss at update 20 at most 7.5.

## Changes

- The bigram-table sum is added to the value embedding of every value-embedding layer (0-2 and 13-15), not only 0-2. The tables' gradient therefore sums six layers instead of three.
- The CPU checks in [local-checks.json](artifacts/local-checks.json) confirm:
  - the configuration, initialization, tables and Muon plan are bitwise 33's;
  - the initial logits are bitwise 33's, because the tables start at zero;
  - the bigram-table gradient changes;
  - the checkpoint round-trips exactly.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

`probe-1800-01` ran from time withheld to time withheld on date withheld with both trusted scorers. The [recorded result](artifacts/probe-1800-01.json) and [analysis](artifacts/probe-1800-01-analysis.json) are exported with verified checksums ([transfer](artifacts/probe-1800-01-transfer.json)). The [training figure](artifacts/probe-1800-01-training.svg) overlays 33.

- **Updates** — 38 (layers 0-2 and 13-15): 5,156; 33 (layers 0-2): 5,163
- **Loss at update 20** — 38 (layers 0-2 and 13-15): 6.7292; 33 (layers 0-2): 6.7296
- **Loss at update 1000** — 38 (layers 0-2 and 13-15): 3.0923; 33 (layers 0-2): 3.0636
- **Loss at update 5000** — 38 (layers 0-2 and 13-15): 2.6268; 33 (layers 0-2): 2.6144
- **BPB** — 38 (layers 0-2 and 13-15): 0.824658; 33 (layers 0-2): 0.821058
- **CORE** — 38 (layers 0-2 and 13-15): 0.206152; 33 (layers 0-2): 0.205378

## Analysis

The step time is unchanged, as expected for three extra additions. The training loss runs higher than 33's from about update 500 onward, ending with BPB 0.0036 worse. CORE is flat: BoolQ rose by 0.25, while CommonsenseQA fell by 0.09 and LSAT-AR by 0.08.

Feeding the bigram sum into the late layers' attention values does not help prediction; it competes with what those layers' unigram value tables and attention already carry. The bigram memory is useful in the early layers, as in Engram's early insertion.

## Conclusion

**Ledger decision:** `pending`.

Failed on BPB. 33's layer 0-2 placement stays.

## Next Ideas

More early lookup capacity is the open direction:
- trigram heads on layers 0-2;
- more bigram hash heads.
