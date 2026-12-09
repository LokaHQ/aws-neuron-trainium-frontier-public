# Are the training shards alike?

The question, raised by the user on date withheld: can a choice of shards, of token ranges inside them, or of data mixtures lower loss and raise CORE?

[support/shard_survey_2026_10_27.py](../support/shard_survey_2026_10_27.py) samples 29 of the 6,500 permitted shards: 0, 1, 2, every 250th, and 6499. From each it reads about 2,048 documents in two row groups, the first and the middle one, and computes simple hand-written text features. The numbers are in [shard-survey-2026-10-27.json](shard-survey-2026-10-27.json).

| Feature (share of documents) | Mean over shards | SD over shards | Binomial SD of a 2,048-document sample |
|---|---|---|---|
| under 100 words | 0.1124 | 0.0067 | 0.0070 |
| textbook-style first line (run 62's rule) | 0.0068 | 0.0017 | 0.0018 |
| Cosmopedia-like opening ("Chapter", "Course Unit", "Once upon a time", ...) | 0.0104 | 0.0018 | 0.0022 |
| Q&A layout (run 97's rule) | 0.0180 | 0.0026 | 0.0029 |
| code-like (3 or more code tokens) | 0.0077 | 0.0021 | 0.0019 |
| math-like (3 or more formula patterns) | 0.0459 | 0.0042 | 0.0046 |
| mostly non-ASCII | 0.0003 | 0.0004 | 0.0004 |

The mean document length is 485 words, with an SD of 17.7 over shards.

**Every spread across shards matches sampling noise.** Shards and row groups look like random draws from one shuffled corpus. That corpus is mostly English web text, with about 1% textbook-like documents, 2% Q&A layouts and 5% math-like text. Choosing shards or token ranges therefore cannot change the mix; only rules on individual documents can. An example is [run 114](../../114-anneal-103/report.md)'s data anneal, whose cue score keeps 19.5% of shard 0's documents and 37.1% of its words. Such rules have to be compared by held-out BPB and CORE of checkpoints at equal updates.
