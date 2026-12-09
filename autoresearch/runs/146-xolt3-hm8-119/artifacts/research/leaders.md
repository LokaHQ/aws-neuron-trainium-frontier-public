# What the leaders do: forensics and actions (, ~)

Author: research sub-agent (CPU only, no device). Sources:
- the live API (`lastUpdated date withheld`, saved as `leaderboard-20261031T2111Z.json`);
- 190 older snapshots from the repo and scratchpads, merged and deduplicated by submission ID into `all-submissions-merged.json` (103 submissions). The scripts that did this are `merge.py`, `deltas.py` and `mdtable.py`.

## 0. Bottom line

1. **The best-BPB team got its last −0.036 BPB from output-side tables.** Them Bones' checkpoint arithmetic fits one model exactly, across five submissions:
   - a fixed backbone of about 711 M fp32 parameters, the same size since date withheld;
   - 129 Gi fp8 hashed input tables;
   - about 980.4 MB of stored data, constant to within 2 KB since date withheld;
   - bf16 blocks that are exact multiples of 32768, the vocab size. These grew from 0 to 2.97 B to 7.27 B parameters (221,807 rows × 32768).

   Those output-side blocks took BPB from 0.7097 to 0.6715. A 64 Gi fp8 input-table addition was tried and dropped, and BPB improved without it. Eldrun (28,309 + 9,216 rows × 32768) and Bagers (4,608 × 32768) show the same signature. **Our date withheld equivalent is roughly our current model: 0.7097 for them versus 0.7115 for us.**
2. **Scaling the input tables gives about −0.003 to −0.004 BPB per doubling, and three teams agree on that rate:**
   - us: 34.4 B bf16 → 68.7 B fp8 rows, 0.715719 → 0.712663 with the store off;
   - Them Bones: 32 Gi bf16 → 129 Gi fp8, plus the store, −0.0073;
   - Bagers: 96 Gi → 198 Gi, −0.0045.

   Closing a 0.03–0.04 gap with rows alone would take about 10 doublings. Not viable.
3. **The ~1 GiB stored data is not a secret weapon for a model with big hashed tables.** Every leader stores 0.8–1.0 GB. The gain from adding it depends on whether the model already has large tables:

   | Team | Large hashed tables? | Gain from the store |
   |---|---|---|
   | Next Token | No (~10.7 B) | −0.017 and −0.024 |
   | shiv | Yes (116 B) | about −0.006 net (its two raw steps partly recovered a regression) |
   | Them Bones | Yes (129 Gi) | at most −0.003 (bundled with 4× tables) |
   | Us | Yes (68.7 B) | −0.0011 |

   Next Token's −0.024 is mostly a weak-base effect. Copying it would not buy us −0.024.
4. **Next action:** rebuild the output-side logit tables (our OLT/XOLT). Use an optimizer that suits logits: SGD on p − y with per-row decaying steps, not per-element Adam. Judge them at 4 h, where Them Bones did, not on 30-minute probes. Our XOLT's damage fits an Adam pathology (section 2.1).
5. **Runner risk for fp8x2ng.** The official runner re-trains `train.py`, and Them Bones' Slack question shows its RAM, /dev/shm, disk and core limits are not published.

   | | 34.4 B bf16 tables | fp8x2ng (68.7 B fp8) |
   |---|---|---|
   | /dev/shm needed | about 344 GB | about 756 GB |
   | Proven on the runner? | Yes, five scored submissions | No |

   Get the runner limits (AWS's answer to Them Bones, or ask) before submitting fp8x2ng.

## 1. Forensic table

The API fields are only `teamId, teamName, valBpb, submissionId, submittedAt, rank, core, composite, checkpointBytes, paramCount`. There are no descriptions, configs or eval timings, and only one entry per team: the current best. **The API cannot show failed or worse uploads.**

"ckpt−params" is checkpoint bytes minus parameter count, which is the non-param bytes only if every parameter is 1 byte. True non-param bytes come from the decompositions in section 2. "Δckpt−2Δparams" ≈ 0 means the added parameters are bf16; ≈ −Δparams means fp8. 2 Gi = 2^31.

#### Them Bones

| submitted (UTC) | id | params | ckpt bytes | ckpt−params (GB) | B/param | BPB | CORE | Δparams | Δckpt−2Δparams | ΔBPB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10-13 time withheld | sub-df35063e | 710,934,566 | 2,843,777,883 | 2.133 | 4.0001 | 0.7651 | 0.2544 | | | |
| 10-14 time withheld | sub-35e3ee4b | 35,071,066,161 | 71,564,829,115 | 36.494 | 2.0406 | 0.7353 | 0.2762 | +32 Gi (+393 k) | +788,042 → bf16 | −0.0298 |
| 10-15 time withheld | sub-1a248cdf | 139,224,023,089 | 142,431,789,827 | 3.208 | 1.0230 | 0.7280 | 0.2868 | +97 Gi exactly | tables → fp8 (129 Gi), +2^30+328 B stored | −0.0073 |
| 10-21 time withheld | sub-9a62dc5d | same | +1,024 B | 3.208 | 1.0230 | 0.7097 | 0.2903 | 0 | | −0.0183 (recipe) |
| 10-23 time withheld | sub-4c679728 | 142,197,227,569 | 148,284,817,551 | 6.088 | 1.0428 | 0.6970 | 0.2998 | +2,973,204,480 = 90,735 × 32768 | −93.4 MB → bf16, stored 1.0 GiB → 0.98 GB | −0.0127 |
| 10-24 time withheld | sub-d075af9f | same | same | | | 0.6948 | 0.3138 | 0 | | −0.0022 |
| 10-24 time withheld | sub-8ab65ff8 | same | same | | | 0.6949 | 0.3174 | 0 | | +0.0001 |
| 10-25 time withheld | sub-dbefae1b | 211,990,446,129 | 219,151,779,631 | 7.161 | 1.0338 | 0.6770 | 0.3190 | +65 Gi = 64 Gi fp8 + 1 Gi bf16 (32768 × 32768) | stored unchanged (+1,696 B) | −0.0179 |
| 10-25 time withheld | sub-d002f450 | same | same | | | 0.6779 | 0.3225 | 0 | | +0.0009 |
| 10-26 time withheld | sub-b3655928 | 146,492,194,865 | 156,874,754,239 | 10.383 | 1.0709 | 0.6715 | 0.3187 | −61 Gi = −64 Gi fp8 + 3 Gi bf16 | stored unchanged (+400 B) | −0.0055 |
| 10-27 time withheld | sub-f1714ab9 | same | same | | | 0.6721 | 0.3293 | 0 | | +0.0006 |
| 10-28 time withheld | sub-79f6f670 | same | same | | | 0.6690 | 0.3400 | 0 | | −0.0031 |

Exact decomposition of sub-79f6f670:

| Component | Params | Bytes |
|---|---|---|
| Input tables, fp8 | 138,512,695,296 (129 × 2^30) | 1 per param |
| Backbone, fp32 | 711,327,793 | 4 per param |
| Output blocks, bf16 | 7,268,171,776 (2,973,204,480 + 2^32) | 2 per param |
| Remaining non-param | | 980,404,219 (0.913 GiB) |

The same 980.40 MB residual falls out of 4c679728, dbefae1b and b3655928. Three independent submissions agreeing to about 2 KB is strong confirmation of the dtype assignment.

#### shiv

| submitted | id | params | ckpt | ckpt−params (GB) | B/param | BPB | CORE | note |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 10-12 time withheld | sub-e729c2a7 | 37,149,176,596 | 40,516,767,325 | 3.368 | 1.0907 | 0.7150 | 0.2832 | |
| 10-13 time withheld | sub-80394fc1 | 77,149,229,347 | 80,516,981,205 | 3.368 | 1.0437 | 0.6933 | 0.3117 | +40.00e9 fp8 (decimal-sized tables), −0.0217 |
| 10-14 time withheld | sub-e2fc0e4d | same | same | | | 0.7008 | 0.3350 | |
| 10-14 time withheld | sub-8810cfee | same | same | | | 0.6999 | 0.3567 | |
| 10-14 time withheld | sub-ee4dbc81 | same | +128 B | | | 0.6997 | 0.3455 | |
| 10-15 time withheld | sub-8150cb56 | 117,149,229,587 | 120,516,981,589 | 3.368 | 1.0287 | 0.6870 | 0.3531 | +40.00e9 fp8, −0.0127 |
| 10-15 time withheld | sub-92ef1d1b | 116,952,093,175 | 119,728,432,029 | 2.776 | 1.0237 | 0.6820 | 0.3629 | −197 M fp32 params |
| 10-16 time withheld | sub-9acee72c | 150,952,093,009 | 255,728,694,539 | 104.8 | 1.6941 | 0.6326 | 0.3632 | pre-ruling ~100 GB count tables (now non-compliant) |
| 10-17 time withheld | sub-d79dc397 | 90,952,044,333 | 255,728,497,683 | 164.8 | 2.8117 | 0.5890 | 0.3653 | pre-ruling, same |
| 10-20 time withheld | sub-13734653 | 116,952,093,175 | 119,728,694,503 | 2.777 | 1.0237 | 0.6790 | 0.2756 | back to compliant |
| 10-20 time withheld | sub-e2440fee | same | same | | | 0.6942 | 0.3460 | BPB regression for CORE |
| 10-22 time withheld | sub-a9eece92 | +24 | 120,318,954,747 | 3.367 | 1.0288 | 0.6866 | 0.3479 | **+590.3 MB non-param** |
| 10-22 time withheld | sub-0391ed0b | same | 120,784,993,787 | 3.833 | 1.0328 | 0.6734 | 0.3666 | **+466.0 MB non-param** (total ≈ 1.06 GB stored) |
| 10-30 time withheld | sub-0b3faebd | same | −768,832 B | 3.832 | 1.0328 | 0.6829 | 0.3870 | traded +0.0095 BPB for +0.020 CORE |

Read: about 116e9 fp8 table params, decimal sizes (e.g., 40e9 per block). The backbone is about 0.95 B params in mixed fp32/bf16, and about 1.0 GB is stored. Against the best earlier same-size entry (13734653, 0.6790), the store bought about −0.006 net.

#### Bagers

| submitted | id | params | ckpt | B/param | BPB | CORE | note |
|---|---|---:|---:|---:|---:|---:|---|
| 10-12 time withheld | sub-ecbc3501 | 771,752,189 | 3,088,102,811 | 4.0014 | 0.7672 | 0.2491 | fp32 dense |
| 10-13 time withheld | sub-059aab90-rq1 | 905,969,845 | 3,624,990,235 | 4.0012 | 0.7588 | 0.2736 | +2^27 fp32 |
| 10-14 time withheld | sub-f70e3b0e | 9,495,904,629 | 20,804,865,083 | 2.1909 | 0.7464 | 0.2676 | +8 Gi bf16 |
| 10-15..10-17 | b40ce102 / 9b5b7d54 / 60ea8ad8 / 131b7d29 | 52–126 B | 162–311 GB | 2.5–3.2 | 0.576–0.673 | | pre-ruling count tables (non-compliant now) |
| 10-19 time withheld | sub-c46b8bf7 | 9,395,241,189 | 20,402,209,067 | 2.1715 | 0.7447 | 0.2777 | |
| 10-22 time withheld | sub-802b98b3 | 69,526,394,718 | 140,668,791,219 | 2.0232 | 0.7241 | 0.2786 | +56 Gi bf16 |
| 10-22 time withheld | sub-98c56c54 | 103,988,369,246 | 210,778,346,667 | 2.0269 | 0.7061 | 0.2865 | +32.1 Gi bf16 |
| 10-23..10-27 | e6425c55, 3bb5baa3, 42c2fff6, 1cb682c6, bd50304f, 1499653e, 163d4c8d, 429f0f77 | ~104.0 B | ~210.78 GB | 2.027 | 0.7022–0.7092 | 0.287–0.336 | CORE work at fixed size |
| 10-29 time withheld | sub-a00e2e21 | 104,139,376,766 | 211,306,893,827 | 2.0291 | 0.6886 | 0.3710 | **+9·2^24 = 4,608 × 32768 params, −0.0136 BPB, +0.035 CORE** |
| 10-29 time withheld | sub-d7ad6232 | 213,661,042,814 | 217,798,774,019 | 1.0194 | 0.6841 | 0.3739 | +102 Gi; ~96 Gi bf16 → ~198 Gi fp8: −0.0045 |

Read:
- Backbone about 1.1 B fp32 with about 0.8 GB stored (solving the two last checkpoints together).
- Doubling the table gave −0.0045.
- The one big recent step coincided with a 4,608 × 32768 block, like the Them Bones and Eldrun ones. Its bytes (Δckpt−2Δparams = +225 MB) do not pin down the dtype.

#### Next Token

| submitted | id | params | ckpt | ckpt−params (GB) | B/param | BPB | CORE | note |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 10-15 time withheld | sub-486414fc | 1,140,867,132 | 4,563,500,967 | 3.423 | 4.0000 | 0.7606 | 0.2474 | fp32 dense |
| 10-19 time withheld | sub-b96926d6 | same | +1,280 B | | 4.0000 | 0.7400 | 0.2805 | recipe −0.0206 |
| 10-22 time withheld | sub-0621c137 | 2,365,894,728 | 9,463,626,123 | 7.098 | 4.0000 | 0.7293 | 0.2975 | +1.225 B fp32 |
| 10-23 time withheld | sub-4193076c | same | 10,463,627,043 | 8.098 | 4.4227 | 0.7124 | 0.2879 | **+1,000,000,920 B non-param** (1e9 + 920: a fixed-size buffer): −0.0169 |
| 10-24 time withheld | sub-ce488f89 | 11,544,051,772 | 12,353,380,979 | 0.809 | 1.0701 | 0.7181 | 0.2939 | rebuilt: ~10.7 B fp8 + ~0.8 B bf16, store dropped |
| 10-25 time withheld | sub-7da789da | same | same | 0.809 | 1.0701 | 0.7185 | 0.2962 | |
| 10-28 time withheld | sub-0e561fd9 | same | 13,342,645,851 | 1.799 | 1.1558 | 0.6948 | 0.3203 | **+989,264,872 B non-param** (= 8 × 123,658,109: entry count set by the data) −0.0237, +0.024 CORE |

Read: two separate adds of about 1 GB of non-param data each gave about −0.02. Both happened on a model with no or only small (~10 B) hashed tables. A 2.37 B fp32 model plus 1 GB stored reached 0.7124, about our 69.6 B model's level.

#### Eldrun

| submitted | id | params | ckpt | B/param | BPB | CORE | note |
|---|---|---:|---:|---:|---:|---:|---|
| 10-12 time withheld | sub-85d8030a | 780,582,960 | 3,122,389,323 | 4.0001 | 0.7480 | 0.2816 | fp32 dense |
| 10-13 time withheld | sub-e465cf88 | 1,082,573,712 | 3,726,375,835 | 3.4421 | 0.7435 | 0.2856 | +9,216 × 32768 (+864) bf16 |
| 10-15 time withheld | sub-2094c2e0 | 43,458,164,891 | 47,520,447,679 | 1.0935 | 0.7253 | 0.2961 | +~42 B fp8 tables |
| 10-21 time withheld | sub-3475f98a | 2,010,203,024 | 6,418,470,083 | 3.1929 | **0.6922** | 0.2916 | tables dropped; e465cf88 + **28,309 × 32768 bf16** + ~837 MB stored |
| 10-22 time withheld | sub-b206db29 | 86,491,182,599 | 93,462,402,739 | 1.0806 | 0.6874 | 0.3001 | +84.5 B (mostly fp8): only −0.0048 |
| 10-22 time withheld | sub-ac033bdd | 2,010,203,024 | 6,418,470,275 | 3.1929 | 0.6919 | 0.3258 | small model again |
| 10-28 time withheld | sub-2081df88 | 86,491,282,055 | 93,462,799,267 | 1.0806 | 0.6871 | 0.3001 | |
| 10-30 time withheld | sub-813098fa | 86,491,333,932 | 93,462,328,655 | 1.0806 | 0.6903 | 0.3035 | |

Read: **a 2.01 B-parameter Eldrun model scores 0.6922**. It is a 780 M fp32 backbone, 37,525 output rows × 32768 in bf16, and about 0.84 GB stored. The 86 B version is only −0.005 better. For Eldrun, hashed input tables are nearly worthless next to output tables plus a store.

#### Us, for reference

- Official best: sub-d69332f7, 35,160,328,011 params, 71.92 GB, BPB 0.7190, CORE 0.3468.
- Local fp8x2ng-01: 69.59 B params, 73.3 GB, BPB 0.711528, CORE 0.3522. This is about 0.98 GiB stored, 68.7 B fp8 tables, and an 871 M backbone.
- Official BPB has run about +0.0015 above local (maxcore-04: 0.718506 local, 0.720008 official).

### 1.1 What the API says about the runner

- Official runs re-train `train.py` on AWS's runner. The starter README says "Official runs mount only 00000–06499", and our blind submissions (sub-a8667b40, sub-ff830171) received portal scores.
- So host RAM, /dev/shm, local disk and cores bind training, not only scoring. That is why Them Bones asked.
- The API shows only each team's current best, so failed uploads are invisible. There is no field (status, eval seconds, error) to mine.

Upper bounds proven on the runner:

| Item | Largest scored | Team |
|---|---|---|
| Parameters | 276.8 B | Team Awesome sub-fa7b54e1-rq1 |
| Checkpoint | 310.5 GB | Bagers sub-60ea8ad8 (pre-ruling) |
| Host tables, compliant era | 129 Gi fp8 params | Them Bones |
| | 198 Gi fp8 params | Bagers |
| | 34.4 B params, about 344 GB of /dev/shm | Us (five scored submissions) |

Note: "-rq1" suffixes (Bagers, Team Awesome, us on date withheld) look like re-queued attempts, consistent with some first attempts failing.

Our footprint:

| | /dev/shm per 64-dim row | 34.4 B bf16 tables | 68.7 B fp8 tables |
|---|---|---|---|
| Bytes | 704 B (fp32 master + bf16 moments + bf16/fp8 shadows, about 11 B/param) | about 344 GB (proven) | about 756 GB of the local 1000 G tmpfs (not proven) |

Same-instance-type defaults (2 TB RAM, /dev/shm = 50% of RAM) would fit 756 GB. Them Bones' question is the warning that this is not guaranteed.

## 2. Hypotheses per leader

### 2.1 Them Bones (best BPB 0.669): output-side context→vocab logit tables

Evidence strength: **high** for the components (the byte arithmetic closes exactly). **Medium** for keys and optimizer.

What the bytes show:
- The 711 M fp32 backbone has not grown since date withheld.
- The 129 Gi fp8 input tables have not grown since date withheld. When they tried +64 Gi, they removed it in the next submission and BPB improved.
- The only additions after date withheld are bf16 blocks of rows × 32768:
  - first, 90,735 rows. That count is odd and looks data-selected: e.g., every multi-token context above a count threshold. The key list is a few hundred KB, inside their 0.98 GB stored data.
  - then 32768 × 32768, a full previous-token bigram logit table;
  - then three more 32768 × 32768 blocks. The natural reading is skip-bigram tables keyed by x(t−2), x(t−3), x(t−4), or 2^17 hashed contexts.
- Total: about 7.27 B bf16 parameters, 14.5 GB.

Where it runs: the natural home is **on device, vocab-parallel**. Each of 64 ranks holds rows × 512 columns, about 227 MB per rank in bf16, and needs only an all-to-all of row IDs. Fetching full rows host-to-device would be about 64 KB per position, which is infeasible.

BPB attributable: −0.0127 (2.97 B), then −0.0179 (+1 Gi, with the fp8 input tables that contributed ~0), then −0.0055 (+3 Gi). **About −0.036 in total.**

Why their host limits matter: the 129 Gi fp8 input tables live on the host (RAM / /dev/shm, CPU gathers and updates), the 157 GB checkpoint needs disk at the save path, and CPU cores drive the gather, scatter and counting threads. Their question fits this design exactly.

Why our versions failed: XOLT (exact bigram 32768², per-element AdamW) diverged at LR 0.02 and lost 0.017 BPB at LR 0.002. OLT (hashed order-2, SGD) helped up to about 600 steps, then hurt. A likely mechanism:
- Per-element Adam normalizes each logit's gradient, so every entry of a frequently hit row moves by about the LR per hit. That includes the thousands of never-observed next tokens, whose true gradient p_j is about 1e-6.
- Those logits drift steadily downward (sign-SGD behaviour). When such a token does occur, the loss spikes, which damages general LM tasks. That matches XOLT's "model damage" on HellaSwag, ARC-Easy and Winograd.
- Plain SGD on the softmax gradient (p − y) is naturally scaled: rare tokens get pushed by their p. Per-row step decay, e.g. lr_row = c / (1 + n_row/τ), behaves like Polyak averaging and removes the late-phase noise that hurt OLT.
- Both changes are explicitly allowed ("any update rule … full-size first steps, row-wise updates"). The words "full-size first steps" in AWS's text hint that a team asked exactly this.

Our 30-minute probes also understate an output table, whose rows improve with data. Them Bones' gains are 4 h numbers.

### 2.2 Eldrun (0.690): small backbone, output rows and store

High evidence for the composition. Their 2.01 B model (0.6922) is 780 M fp32 + 37,525 × 32768 bf16 + about 0.84 GB stored. Big input tables add only 0.005. This is the strongest single argument that output-side tables plus a strong backbone recipe, not table rows, drive BPB at this budget.

### 2.3 Bagers (0.684, CORE 0.374)

Medium evidence.
- About 1.1 B fp32 backbone and about 0.8 GB stored.
- Hashed tables of about 96 Gi bf16, then about 198 Gi fp8: −0.0045 for 2×.
- The big date withheld jump (−0.0136 BPB, +0.035 CORE) came with a 4,608 × 32768 block. That is probably also an output table; 4,608 = 9 × 512 could be 9 shards × 512 rows, or count-selected contexts.
- They spent date withheld on CORE at fixed size (0.287 → 0.336).

### 2.4 shiv (0.683, CORE 0.387)

Medium evidence.
- Decimal-sized fp8 tables totalling about 116e9.
- Backbone about 0.95 B, part fp32.
- About 1.06 GB stored, added in two steps (590 MB, then 466 MB) on date withheld: −0.006 net against their best same-size entry, plus CORE.
- No 32768-multiple blocks are visible in the deltas. If shiv has output tables, they were there from date withheld, or their decimal sizes hide them.
- Their newest entry deliberately trades BPB (+0.0095) for CORE (+0.020).

### 2.5 Next Token (0.695): what does ~1 GB buy?

High evidence for the size, low for the content. Two independent adds of about 1 GB each gave −0.017 and −0.024:
- **4193076c: exactly 1e9 bytes + 920.** A fixed-size buffer, e.g., a hashed slot table of 1e9 uint8 or 5e8 int16 entries. It could even be a gradient-trained table saved as a buffer rather than an `nn.Parameter`, which then counts as non-param bytes.
- **0e561fd9: 989,264,872 = 8 × 123,658,109.** An entry count set by the data, at 8 B per entry: almost certainly a count-pruned (context, next-token) store like ours (96.8 M entries).

Why theirs pays 20× more than ours: **redundancy**. Their model has small tables (about 10.7 B fp8), so a 1 GB n-gram store adds information. Ours has 68.7 B hashed rows, about 0.144 BPB of memory inside the model (store+tables-off ablation, 0.857), which already holds the same n-gram statistics. The cross-team pattern is monotone in table size (see the store-gain table in section 0).

Our store also has structural limits:
- It hits only 5.3% of fit positions (top-2 candidates; orders 6/8/12/16/24 at 4.0%, 1.6%, 0.6%, 0.75%, 1.1%).
- It drops (context, next-token) pairs seen fewer than three times (the doorkeeper bitsets).
- Its mixture weight depends only on order and count bucket, not on the model's confidence.

The things it could be, and whether we may do them:
- **Count-pruned n-gram store (likely).** Compliant up to 1 GiB if built in-run from shards 00000–06499. We already have one.
- **Index or key table for collision-free rows (Over-tokenized / Engram exact keys).** Compliant if selected in-run; only the key list is stored data.
- **Gradient-trained table saved as a buffer (possible, given the round 1e9).** Compliant; it just spends the 1 GiB on trained bytes.
- **kNN-LM datastore of hidden states.** Compliant if built in-run; 1 GiB holds only about 4 M 256-B keys. Gains in-domain are small (kNN-LM's Wikitext-103 gain mostly vanishes when overlapping n-grams are removed).
- **Cross-example eval cache (parameter-golf style n-gram cache over scored validation tokens, −0.09 BPB there).** **Not allowed for us** (stateless, batch-independent inference).
- **Dynamic evaluation / test-time training.** **Not allowed** ("no hidden adaptation").
- **Quantization scales or codebooks.** Too small to matter.

### 2.6 Duplication, and why "size to the machine" is not about memorizing near-duplicates

- ClimbMix: 39.6% of documents have at least one near-duplicate (5-gram Jaccard ≥ 0.7); exact copies are 3.04%. These are "overwhelmingly … extraction failures and website boilerplate" (CMASS, arXiv 2608.20317, App. I).
- My compliant proxy (word 13-grams of 4,000 docs from training shard 06499, looked up against shards 00000–00011): each extra shard covers about 0.1% more held-out positions and about 0.07% more documents ≥ 50% covered. See section 6 for the exact numbers.
- A 4 h run streams only about 5% of the corpus. A whole-corpus counting pass (tokenizing about 400 B tokens needs most of 192 cores, which is one more reason core count matters) would expose many more long matches.
- But 1 GiB holds only about 100 M entries, orders of magnitude fewer than the duplicated n-grams. So this route is capacity-bound. Expected value for us is small (≤ −0.002) unless entries are chosen far more cleverly. Shown here as a ceiling check, not a recommendation.

### 2.7 Behaviours we must not copy

- The pre-date withheld entries with 100–200 GB of non-param data (shiv 9acee72c / d79dc397, Bagers b40ce102 / 9b5b7d54 / 60ea8ad8 / 131b7d29, our run 80): count tables, ruled non-compliant and gone from the board.
- Any eval-time state across examples, or adaptation on validation text.
- Count-initialized tables, even if trained afterwards: they count as stored data.
- Count-selected keys, priors or thresholds computed outside the run (the feature-bank ruling).
- CORE-derived training text.

Leaders' current ~1 GB stores and output tables are copyable when built in-run from shards 00000–06499 and zero-initialized.

## 3. Literature (–), at this scale

- **Over-tokenized Transformers** (Huang et al. year withheld, arXiv 2501.16975). Hashed multi-gram input vocabularies; loss falls log-linearly with input vocab size (0.1 M → 12.8 M). This is the same diminishing-returns shape as our ~−0.003 per doubling. A larger output vocabulary hurt small models. That differs from context-keyed output biases, which leave the vocab unchanged.
- **Engram** (DeepSeek, date withheld). Hashed n-gram tables with multi-head hashing, projection and gating, placed deep (e.g., layers 2 and 15). Host-offloadable with <3% overhead at 100 B; beats iso-FLOP MoE at 27 B. Our run 47 / e1 Engram fusion was neutral; the gains are in gating and placement, not size.
- **Memory Layers at Scale** (Meta, ICML year withheld). Product-key memory up to 128 B params; large factual-QA gains (>100%), compute-efficient. That is a CORE lever more than a BPB lever.
- **Infini-gram** (Liu et al. year withheld). ∞-gram interpolation cuts perplexity "up to 73%". It needs the full suffix array, trillions of tokens on disk at inference, which is impossible under 1 GiB.
- **kNN-LM** (Khandelwal 2020) and adaptive λ (Drozdov 2022). Gains grow with datastore size and depend on n-gram overlap. With overlap removed they mostly vanish. Confidence-adaptive interpolation adds about 4% perplexity.
- **parameter-golf** (OpenAI, year withheld) eval-time n-gram caches: entropy-adaptive α = 0.05 + 0.35·σ(2(H − 4)) beat a fixed 5-gram mix by 0.018 BPB. The cache itself is cross-example (not allowed for us). **Entropy-adaptive mixing applies to our in-run store.**
- **Softmax bottleneck** (Yang et al. 2018). A d = 1536 output layer is low-rank over 32768 tokens. Context-keyed full-vocab logit rows are full-rank corrections, a plausible reason output tables pay even with an 871 M backbone.

Ranking by measured win at our scale (4 h, ~1 B backbone):
1. Output-side context→vocab tables: −0.036 (Them Bones), plausibly −0.02 to −0.03 for Eldrun and −0.014 for Bagers.
2. Recipe and backbone: Them Bones −0.018 at fixed size; Next Token −0.021.
3. A 1 GiB store on a small-table model: −0.02. On ours: −0.001 to −0.006.
4. Input-table doubling: −0.003 to −0.004 each.

## 4. Ranked actions for us

| # | Action | Expected BPB | Effort | Risk | Compliance |
|---|---|---|---|---|---|
| 1 | **Output logit tables, done right.** Rebuild XOLT/OLT (code exists: train_xolt1 f7834794, OLT v4 kernels, 107 ms/update, fits at fp32 state). Keys: x(t−1) full 32768² first, then x(t−2..t−4) skip tables, then about 100–200 k count-selected trigram contexts. Zero-init bf16, vocab-parallel on device. **Optimizer: plain SGD on p − y, no weight decay, no per-element Adam**, per-row step c/(1 + n_row/τ). Add to the final logits after softcap, or exempt from it. | −0.015 to −0.035 at 4 h | Medium (code exists; needs an optimizer swap and an LR/τ sweep; 300-update screens, then a 4 h decision) | Medium (30-min probes mislead; earlier divergence) | Eligible params (zero-init, model-loss gradients); count-selected keys are stored data, about 1 MB, built in-run |
| 2 | **Get the runner limits** (Them Bones' Slack thread or AWS) before submitting fp8x2ng: /dev/shm ≥ 760 GB, RAM, disk at the checkpoint path ≥ 2× 73 GB, cores. If unknown, submit the bf16 34.4 B tables, which are proven on the runner. | protects −0.004 | Low | High if ignored (a failed official run) | n/a |
| 3 | **Spend fewer bytes per host row.** Row-wise AdaGrad or SGD (state per row, not per param) with bf16 master: about 3 B/param instead of 11. Frees /dev/shm for safety, or allows 2^28 rows. | −0.003 per doubling | Medium (e3r has rowwise AdaGrad; CPU-sim only) | Low–medium | Eligible |
| 4 | **Repurpose or upgrade the 1 GiB.** Make the store's mixture model-aware: W indexed by (order, count bucket, model entropy or p_max bucket), fit in-run as now. Admit count-2 pairs. Or give part of the 1 GiB to the output-table key list. | −0.0005 to −0.002 | Low (CPU code) | Low | Stored data ≤ 1 GiB, in-run |
| 5 | **Recipe/backbone at fixed size.** Their −0.018/−0.021 recipe steps are unexplained. Candidates from our own list: the d22 speed work (each 3% more updates ≈ −0.001), LR schedule. | −0.003 to −0.01 | Medium | Low | Fine |
| 6 | Within-example copy/n-gram cache over the current 1024-token context: a stateless, causal function of the input. | ≤ −0.002 (induction heads already do most of it) | Low–medium | Low | Allowed |
| 7 | More input-table rows (2^28, 137 B fp8) | about −0.003 | High (1.5 TB shm at today's 11 B/param) | High (runner limits) | Eligible; only after #3 |
| ✗ | Eval-time caches across examples, TTT/dynamic eval, count-initialized tables, outside-run key lists | | | | **Not allowed** |

Suggested sequence: #2 now (a question, not compute). Build #1's SGD/row-decay variant on CPU and screen it with 300-update device runs when the device is free. Add #4, which is cheap and independent. Only then spend the next authorized 4 h on #1 stacked on fp8x2ng, or on bf16 tables if the runner limits are unknown.

## 5. Sources

- Public leaderboard API (read-only GETs) and repo/scratchpad snapshots, date withheld..31.
- Over-Tokenized Transformer: https://arxiv.org/abs/2501.16975
- DeepSeek Engram: https://github.com/deepseek-ai/Engram and https://www.analyticsvidhya.com/blog/2026/01/deepseek-engram/
- Memory Layers at Scale: https://arxiv.org/abs/2412.09764
- Infini-gram: https://arxiv.org/abs/2401.17377
- kNN-LM: https://arxiv.org/abs/1911.00172 ; adaptive λ: https://arxiv.org/abs/2210.15859
- parameter-golf n-gram cache PR: https://github.com/openai/parameter-golf/pull/702
- ClimbMix duplication (CMASS App. I): https://arxiv.org/abs/2608.20317

## 6. Duplication proxy result (shards 00000..K−1 vs 4,000 docs of shard 06499, word 13-grams)

See `dupcov.py`; the raw log is `dupcov13.log`.

Training shards only (compliant). Stopped at 12 shards to spare CPU.

| shards scanned | held-out positions whose 13-word context recurs | docs ≥ 50% covered | exact doc copies |
|---:|---:|---:|---:|
| 1 | 0.17% | 0.05% | 0 |
| 2 | 0.25% | 0.10% | 0 |
| 4 | 0.49% | 0.27% | 1 |
| 8 | 0.81% | 0.60% | 1 |
| 12 | 1.10% | 0.73% | 3 |

Growth is sublinear, about K^0.75. Crude extrapolation:
- **about 10–12% of held-out positions** have a 13-word exact context match within the ~280 shards a 4 h run streams;
- **a large fraction** across all 6,500 shards.

Our in-run store sees only pairs counted at least 3 times, about 20 B tokens, keeping top-2 entries, and hits 5.3% of positions. A 1 GiB store (about 100 M entries) cannot hold corpus-wide duplicates. So this is a capacity-bound lever, not the leaders' secret.
