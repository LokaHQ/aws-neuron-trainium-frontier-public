# Run 100 probes: width 1536 vs width 1024 (1800 s, seed 42, 64 ranks, live weights)

Attempts probe-1800-02 (1536) and probe-1800-03 (1024) of run 100; probe-1800-01 failed at finalization (no scores). Both probes lost time to stalls (see below). Loss is the *weighted* training loss, not comparable across runs; public BPB and CORE are.

| Measure | 1536 | 1024 | 1024 − 1536 |
| --- | ---: | ---: | ---: |
| Public BPB (lower is better) | 0.8620 | 0.8676 | 0.0056 |
| CORE (22 tasks, higher is better) | 0.1642 | 0.1515 | -0.0127 |
| Updates | 1370 | 1538 | 168 |
| Tokens (B) | 1.44 | 1.61 | 0.18 |
| Final logged loss (weighted) | 2.868 | 2.824 | -0.045 |
| Mean of last 10 logged losses | 2.838 | 2.838 | -0.000 |
| Mean loss, steps 100-500 | 3.434 | 3.478 | 0.044 |
| Update time, median (s) | 0.91 | 0.75 | -0.16 |
| Update time, mean (s) | 1.17 | 0.98 | -0.18 |
| Update time, 10th percentile (s) | 0.84 | 0.61 | -0.23 |
| Update time, 90th percentile (s) | 2.09 | 1.88 | -0.21 |
| Sampled updates stalled (>1.5 s), % | 20 | 17 | -3 |
| Median tokens/s | 1.15M | 1.40M | 0.25M |
| Final backout lambda | -0.142 | -0.249 | -0.107 |

## CORE per task (raw accuracy; centered score = (acc − baseline)/(1 − baseline))

| Task | Raw 1536 | Raw 1024 | Centered 1536 | Centered 1024 | Centered diff |
| --- | ---: | ---: | ---: | ---: | ---: |
| bigbench_dyck_languages | 0.2740 | 0.1390 | +0.2740 | +0.1390 | -0.1350 |
| boolq | 0.5765 | 0.5361 | -0.1146 | -0.2208 | -0.1062 |
| winogrande | 0.5485 | 0.5012 | +0.0971 | +0.0024 | -0.0947 |
| agi_eval_lsat_ar | 0.2826 | 0.2435 | +0.1033 | +0.0543 | -0.0489 |
| copa | 0.6000 | 0.5800 | +0.2000 | +0.1600 | -0.0400 |
| arc_challenge | 0.2901 | 0.2765 | +0.0535 | +0.0353 | -0.0182 |
| squad | 0.1814 | 0.1652 | +0.1814 | +0.1652 | -0.0162 |
| winograd | 0.5714 | 0.5641 | +0.1429 | +0.1282 | -0.0147 |
| coqa | 0.1838 | 0.1692 | +0.1838 | +0.1692 | -0.0145 |
| jeopardy | 0.0151 | 0.0043 | +0.0151 | +0.0043 | -0.0109 |
| hellaswag_zeroshot | 0.3853 | 0.3774 | +0.1804 | +0.1699 | -0.0105 |
| bigbench_language_identification | 0.2591 | 0.2514 | +0.1849 | +0.1765 | -0.0085 |
| lambada_openai | 0.3284 | 0.3202 | +0.3284 | +0.3202 | -0.0082 |
| bigbench_qa_wikidata | 0.2921 | 0.2840 | +0.2921 | +0.2840 | -0.0080 |
| hellaswag | 0.3771 | 0.3713 | +0.1695 | +0.1618 | -0.0077 |
| openbook_qa | 0.3160 | 0.3140 | +0.0880 | +0.0853 | -0.0027 |
| bigbench_repeat_copy_logic | 0.0000 | 0.0000 | +0.0000 | +0.0000 | +0.0000 |
| piqa | 0.6882 | 0.6899 | +0.3765 | +0.3798 | +0.0033 |
| bigbench_operators | 0.0952 | 0.1048 | +0.0952 | +0.1048 | +0.0095 |
| arc_easy | 0.5627 | 0.5787 | +0.4169 | +0.4383 | +0.0213 |
| bigbench_cs_algorithms | 0.3659 | 0.4098 | +0.3659 | +0.4098 | +0.0439 |
| commonsense_qa | 0.1835 | 0.3333 | -0.0207 | +0.1667 | +0.1873 |
| **CORE (mean of centered)** | | | **0.1642** | **0.1515** | **-0.0127** |

Excluding BoolQ and CSQA (the two label-bias-prone tasks), the other 20 tasks average -0.0180 centered (1024 − 1536); 1024 is higher on 5 tasks, lower on 16, tied on 1.

Composite check (0.984·BPB − 1.448·CORE, constants from the date withheld leaderboard fit, lower is better): 1536 0.6105, 1024 0.6344 (difference +0.0239).

## Probe-1800-04 (final source 67b4275f44f7806e, width 1024, packer v2 + host-path speedups), added

2,733 updates, 2,865.8M tokens, charged training time 1,455 s, median step about 0.52 s, no stalls; public val_bpb **0.8386352636** (live weights, `R98_PROBE_SAVE=1`); CORE **0.1782309507** (core.json, 64 workers, 770 s wall). Composite 0.984·BPB − 1.448·CORE = 0.5672 (probe-02 0.6105, probe-03 0.6344; older 1800 s probes 42/47/40: 0.507 / 0.545 / 0.507). No run 99 1800 s control exists, so no change is attributed to the run 100 switches. Local checkpoint handoff of the probe `final.pt` not done.

| Task (centered) | 02 (1536 v1) | 03 (1024 v1) | 04 (1024 final) | 04 − 03 |
| --- | ---: | ---: | ---: | ---: |
| agi_eval_lsat_ar | 0.1033 | 0.0543 | 0.0924 | +0.0381 |
| arc_challenge | 0.0535 | 0.0353 | 0.0694 | +0.0341 |
| arc_easy | 0.4169 | 0.4383 | 0.4680 | +0.0297 |
| bigbench_cs_algorithms | 0.3659 | 0.4098 | 0.3917 | -0.0181 |
| bigbench_dyck_languages | 0.2740 | 0.1390 | 0.1710 | +0.0320 |
| bigbench_language_identification | 0.1849 | 0.1765 | 0.1806 | +0.0041 |
| bigbench_operators | 0.0952 | 0.1048 | 0.1238 | +0.0190 |
| bigbench_qa_wikidata | 0.2921 | 0.2840 | 0.3779 | +0.0939 |
| bigbench_repeat_copy_logic | 0.0000 | 0.0000 | 0.0312 | +0.0312 |
| boolq | -0.1146 | -0.2208 | -0.2562 | -0.0354 |
| commonsense_qa | -0.0207 | 0.1667 | 0.0602 | -0.1065 |
| copa | 0.2000 | 0.1600 | 0.2400 | +0.0800 |
| coqa | 0.1838 | 0.1692 | 0.2208 | +0.0516 |
| hellaswag | 0.1695 | 0.1618 | 0.2040 | +0.0422 |
| hellaswag_zeroshot | 0.1804 | 0.1699 | 0.2076 | +0.0377 |
| jeopardy | 0.0151 | 0.0043 | 0.0383 | +0.0340 |
| lambada_openai | 0.3284 | 0.3202 | 0.3402 | +0.0200 |
| openbook_qa | 0.0880 | 0.0853 | 0.1280 | +0.0427 |
| piqa | 0.3765 | 0.3798 | 0.3798 | +0.0000 |
| squad | 0.1814 | 0.1652 | 0.2291 | +0.0639 |
| winograd | 0.1429 | 0.1282 | 0.2161 | +0.0879 |
| winogrande | 0.0971 | 0.0024 | 0.0071 | +0.0047 |
| **CORE** | 0.1642 | 0.1515 | **0.1782** | +0.0267 |

## All-probe per-task CORE (centered)

Columns: 42/31/40 = older 1800 s probes (runs 42-width1536-fast, 31-depth16-ve3, 40-hostmem; ledger artifacts); R100-02/03/04 = run 100 1800 s probes (1536 v1, 1024 v1, 1024 final); 97-04 (control), 97-03, 98-01 = 800-update probes on the 14,400 s schedule; 92/97/99 4h = local four-hour scores. Sources: local probe artifacts and server `core.json` files. Different budgets, widths, update counts and scoring weights (live vs tail average); indicative only.

| Task | 42·1800s | 31·1800s | 40·1800s | R100-02 | R100-03 | R100-04 | 97-04 | 97-03 | 98-01 | 92 4h | 97 4h | 99 4h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| agi_eval_lsat_ar | 0.022 | 0.043 | 0.136 | 0.103 | 0.054 | 0.092 | 0.076 | 0.071 | 0.049 | 0.049 | 0.054 | 0.098 |
| arc_challenge | 0.110 | 0.101 | 0.121 | 0.053 | 0.035 | 0.069 | 0.048 | 0.053 | 0.042 | 0.201 | 0.213 | 0.212 |
| arc_easy | 0.507 | 0.496 | 0.501 | 0.417 | 0.438 | 0.468 | 0.412 | 0.405 | 0.415 | 0.633 | 0.627 | 0.618 |
| bigbench_cs_algorithms | 0.428 | 0.424 | 0.418 | 0.366 | 0.410 | 0.392 | 0.385 | 0.367 | 0.339 | 0.452 | 0.423 | 0.427 |
| bigbench_dyck_languages | 0.111 | 0.084 | 0.059 | 0.274 | 0.139 | 0.171 | 0.092 | 0.171 | 0.177 | 0.060 | 0.177 | 0.219 |
| bigbench_language_identification | 0.171 | 0.178 | 0.174 | 0.185 | 0.176 | 0.181 | 0.182 | 0.178 | 0.182 | 0.176 | 0.192 | 0.183 |
| bigbench_operators | 0.114 | 0.138 | 0.181 | 0.095 | 0.105 | 0.124 | 0.110 | 0.086 | 0.062 | 0.176 | 0.176 | 0.181 |
| bigbench_qa_wikidata | 0.381 | 0.381 | 0.415 | 0.292 | 0.284 | 0.378 | 0.195 | 0.214 | 0.234 | 0.566 | 0.563 | 0.562 |
| bigbench_repeat_copy_logic | 0.031 | 0.031 | 0.031 | 0.000 | 0.000 | 0.031 | 0.000 | 0.000 | 0.000 | 0.031 | 0.062 | 0.000 |
| boolq | -0.168 | -0.111 | -0.149 | -0.115 | -0.221 | -0.256 | -0.364 | -0.268 | -0.360 | 0.050 | -0.004 | -0.132 |
| commonsense_qa | 0.228 | 0.157 | 0.048 | -0.021 | 0.167 | 0.060 | 0.043 | 0.121 | 0.099 | 0.089 | 0.290 | 0.265 |
| copa | 0.240 | 0.300 | 0.320 | 0.200 | 0.160 | 0.240 | 0.240 | 0.280 | 0.280 | 0.380 | 0.340 | 0.340 |
| coqa | 0.228 | 0.230 | 0.222 | 0.184 | 0.169 | 0.221 | 0.142 | 0.147 | 0.158 | 0.340 | 0.325 | 0.334 |
| hellaswag | 0.276 | 0.252 | 0.253 | 0.169 | 0.162 | 0.204 | 0.151 | 0.150 | 0.153 | 0.454 | 0.451 | 0.453 |
| hellaswag_zeroshot | 0.275 | 0.260 | 0.263 | 0.180 | 0.170 | 0.208 | 0.159 | 0.163 | 0.160 | 0.446 | 0.446 | 0.448 |
| jeopardy | 0.027 | 0.034 | 0.048 | 0.015 | 0.004 | 0.038 | 0.009 | 0.009 | 0.014 | 0.212 | 0.201 | 0.214 |
| lambada_openai | 0.392 | 0.396 | 0.372 | 0.328 | 0.320 | 0.340 | 0.333 | 0.307 | 0.302 | 0.472 | 0.463 | 0.482 |
| openbook_qa | 0.117 | 0.115 | 0.128 | 0.088 | 0.085 | 0.128 | 0.083 | 0.096 | 0.085 | 0.205 | 0.189 | 0.216 |
| piqa | 0.411 | 0.416 | 0.409 | 0.376 | 0.380 | 0.380 | 0.347 | 0.329 | 0.345 | 0.516 | 0.502 | 0.505 |
| squad | 0.202 | 0.303 | 0.292 | 0.181 | 0.165 | 0.229 | 0.128 | 0.142 | 0.149 | 0.481 | 0.433 | 0.448 |
| winograd | 0.326 | 0.289 | 0.216 | 0.143 | 0.128 | 0.216 | 0.143 | 0.143 | 0.136 | 0.443 | 0.333 | 0.421 |
| winogrande | 0.048 | 0.069 | 0.053 | 0.097 | 0.002 | 0.007 | 0.048 | 0.056 | 0.054 | 0.163 | 0.155 | 0.170 |
| **CORE** | **0.2037** | **0.2085** | **0.2050** | **0.1642** | **0.1515** | **0.1782** | **0.1346** | **0.1464** | **0.1398** | **0.2998** | **0.3006** | **0.3028** |
