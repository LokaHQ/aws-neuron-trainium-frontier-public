"""Phase 2 baseline, adapted for 64 LNC2 ranks.

This 195,036,182-parameter model uses SmearGate, deep-layer exclusive
self-attention, OrthoInit, ReLU² MLPs, Muon+AdamW, and a compiled
``log_softmax``/NLL loss tail.  The tokenizer, data loader, evaluator and
Neuron graph boundaries are fixed by the competition contract.
"""

from __future__ import annotations

import argparse
import atexit
import base64
import gc
import hashlib
import math
import os
import queue
import re
import signal
import struct
import tempfile
import threading
import time
import zlib
from collections import deque
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path

# Proxy for process launch, captured before the heavy imports below. Used to
# align the self-managed budget clock with the runner's startup allowance.
_PROCESS_STARTED = time.monotonic()

# Run 75 launch configuration, applied before Neuron runtime imports.
os.environ["TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG"] = (
    "kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
)
os.environ["NEURON_CC_FLAGS"] = (
    os.environ.get("NEURON_CC_FLAGS", "") + " --logical-nc-config=2"
).strip()

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from prepare import _document_batches  # fixed document reader and per-rank sharding
from prepare import (
    EVAL_TIMEOUT_SECONDS,
    TOKENIZER_VOCAB_SIZE,
    TRAIN_STARTUP_ALLOWANCE_CAP_SECONDS,
    TRAIN_STARTUP_STEPS_EXCLUDED,
    TRAIN_TIME_BUDGET_SECONDS,
    causality_check,
    ensure_tokenizer,
    evaluate_bpb,
    get_dist_info,
    print0,
    record_step_boundary,
)


# -----------------------------------------------------------------------------
# Hyperparameters

SEQ_LEN = 1024
DEPTH = 19
N_EMBD = 1536
HEAD_DIM = 128

DEVICE_BATCH_SIZE = 16
TOTAL_BATCH_SIZE = 1_048_576
TARGET_WORLD_SIZE = 64
NUM_STEPS = 1_000_000
# The official runner charges wall time only after the first five completed
# optimizer steps (the startup/compilation allowance, capped). The budget clock
# restarts at that boundary so the full charged budget is usable even when
# compilation makes the first steps slow.
MAX_TRAIN_SECONDS = TRAIN_TIME_BUDGET_SECONDS
# Final averaging/gathers and checkpoint are charged; reserve explicitly.
CHECKPOINT_RESERVE_SECONDS = 15.0
# Covers the launch -> module-import gap this process cannot observe when
# checking its startup time against the allowance cap.
STARTUP_LAUNCH_MARGIN_SECONDS = 30.0

# 10.0, bracketed by measurement. The cap is not a safety rail: on the trained model the
# RMS logit is ~15.3, 27% of logits exceed C and the peak reaches 8x it, so softcap(z) =
# C*tanh(z/C) compresses the typical logit by a quarter. It turns out that compression is
# BENEFICIAL -- loosening to C=30 cost +0.005337 of quality, tightening to C=10 gained
# -0.0010097 across two seed-42 runs, with tokens unchanged in both. Verified to hold on
# disjoint halves of public_val (-0.00085 and -0.00129) as well as end to end.
LOGIT_SOFTCAP = 10.0

EMBEDDING_LR = 0.5625
UNEMBEDDING_LR = 0.0075
MATRIX_LR = 0.04375
SCALAR_LR = 0.25
AUX_SCALAR_LR = 0.0625
WEIGHT_DECAY = 0.0299

# Frontier-positive architecture/training additions.
# BigramHash is off: leave-one-out at seed 42 measured its quality contribution at
# 0.000124 bpb -- one noise floor -- while it cost 3.19% of every step. Removing it was
# worth -0.0014694 across two runs. The table cannot be grown out of the problem either:
# it is already saturated at 261 distinct bigrams per bucket, and widening 3072 -> 65536
# costs 16.7% of the step for identical gather/scatter work. XSA, by contrast, is worth
# 0.007514 for zero parameters and stays.
USE_BIGRAM_HASH = False
BIGRAM_VOCAB_SIZE = 3072
BIGRAM_DIM = 128
# 3, not the 4 inherited from the CUDA record. Bracketed on both sides at seed 42:
# 7 is +0.0029171, 4 is the old baseline, 3 is -0.0028905 over two runs, 2 is -0.0016857,
# 0 is +0.0022527. Layer 3's XSA is ACTIVELY HARMFUL -- removing it is worth -0.002041 of
# quality on top of +1.44% tokens -- while layer 4's is worth +0.001993 and stays. Campaign
# 1 recorded "the optimum is at or below 4" and never tested below it; 4 rode through 141
# runs and five submissions untested.
XSA_LAST_N = 3
# Softmax temperature on top of 1/sqrt(head_dim); QK-norm fixes |q|,|k|, so this sets sharpness.
QK_SOFTMAX_GAIN = 1.5
# Value embeddings (modded-nanogpt): extra token tables mixed into v, U-shared across layers.
# 3 at 16 blocks: tables on layers 0-2 and 13-15 (1 reached only layers 0 and 15).
VALUE_EMBEDS = 3
# None: VE tables train in the embedding group; a float gives them their own AdamW LR.
VALUE_EMBED_LR = 0.1875
# 0: full-width tables; r > 0: [vocab, r] tables with a learned r -> n_embd projection each.
VALUE_EMBED_DIM = 0
# Hashed bigram value tables (Engram-style multi-head hashing): NGRAM_TABLES [vocab, n_embd] tables, each
# indexed by its own hash of the (previous, current) token pair. Their sum is added to the value
# embedding of the first VALUE_EMBEDS layers. Zero-initialized; trained in the value-table group.
NGRAM_TABLES = 2
NGRAM_PRIME = 32749
NGRAM_HASHES = ((31337, 27191), (30011, 19997))
# Host-memory n-gram tables (Engram-style, 40-hostmem): one [HOSTMEM_ROWS, HOSTMEM_DIM] table per head, indexed by
# (sum_j c_j * token[p - j]) mod HOSTMEM_PRIME over the head's multipliers (two: bigram (t-1, t); three: trigram
# (t-2, t-1, t)). Positions without a full window use the reserved rows HOSTMEM_ROWS-1 (no previous token) and
# HOSTMEM_ROWS-2 (trigram position 1). The rows of all heads, concatenated (head k feeds attention head k's value
# slice), are added to the bigram sum on the value embedding of the first VALUE_EMBEDS layers. Zero-initialized.
# Training keeps fp32 master tables and bf16 Adam moments in host shared memory (HostMemory); the checkpoint
# stores the tables as bf16 parameters `hostmem.{k}.weight`. An empty HOSTMEM_HEADS restores 42 exactly.
# 48-hostmem-rows67m: the same pipeline as 44 with 16x the rows per head (2**26 = 67,108,864; 8 heads x 64 values =
# 34.4B parameters; about 344 GB of /dev/shm with fp32 masters, bf16 moments and the bf16 copy). The touched rows
# per step, and so the host work, are unchanged. The prime is the largest below 2**26 - 1; the multipliers are
# uniform draws in [prime/8, prime) from random.Random(48), one tuple per head (four bigram, four trigram).
# 75 (66 on 62): the last two bigram heads become 4-gram heads (66's multipliers, random.Random(66), uniform in
# [prime/8, prime)); orders 2, 2, 4, 4, 3, 3, 3, 3. Same head count, rows and host work per step.
HOSTMEM_HEADS = ((45174856, 29558340), (17239693, 45761885), (13140513, 29325663, 37553297, 24914149), (61200178, 38298074, 28121377, 25574369),
                 (42299560, 21321716, 56295449), (59524555, 37638516, 19504623),
                 (18766443, 62532714, 67015473), (52503613, 15604122, 41478665))
# Memory lookup keys only: ASCII byte case is shared in the selected heads.
# The tokenizer, input IDs, targets, whitespace and non-ASCII bytes are unchanged.
HOSTMEM_CASE_HEADS = (0, 1, 2, 3, 4, 5, 6, 7)
HOSTMEM_CASE_MAP_SHA256 = '4b18f39abadf09a0cd00793f5cf0b70af14082ccd1ecf743eb5e8d6ea2d6e01a'
# Generated from the SHA-verified fixed tokenizer by support/render_candidate.py.
_HOSTMEM_CASE_MAP_B64 = (
    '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'
    'E+JJ8Rw6LZ4Rz4rnxPPiVXRRvCReFo+iq+I18bp4Q7wpDkK3xTviXfGeeF9MDB6Kj8TH4hPxqfhMfC6+EF+Kr8TX4hvxrfhOfC9u'
    'BB/FT+Jn8Yv4Vfwmfhd/iD9FDH6Lf0RCAhKUkISldIiSaGkBZCVO4iVBEiVJkiVFUiVN0iVDMiVLsqU2yJU8yZcCKZQcEEsJUiIp'
    'sZRESiolk5JLKaSUUioptTQIppXSSemlDFJGKZOUWcoiZZWySdmlHFJVmEvKLeWR8kr5pKeggFRQKiQVlopIRaViUnGphFRSKiWV'
    'lspIZaVy0nVYQaooVZIqS1WkqlI1qboUkDWlWlJtqY5UV2qE6ksNpL7wJWwsNZGaSs2k5lILqaXUSmottZHaSu2k9lIHqaPUSeos'
    'JYVdpW7SP1J3qSU9G/WSekt9pK+wn9RfGiBZcJA0WBoiDZWGScOlEdJIaZQ0WhojbYbjpPHSBGmiNEmaLE2RpkrTpOnSDGmmdALO'
    'luZIc6V50nxpgbRQWiQtlpZIS6Vl0nJphbRSWiWtltZIa6V10nppg7RR2iQNhlukY3CbtF0qhv6VHgs7pV3SbmmP9J+0V9on7ZcO'
    'SAelQ9Jh6Yh0VDomHZdOSCelU9Jp6Yx0VjonnZcuSBeltuCyhMFV6Zp0Xboh3ZRuSbelO9Jd6Z50X3ogPZQeSY+lJ9JT6Zn0XFqB'
    'XkqvpNfSePBWeie9lz5I3eAn6bP0RfoqfZO+Sz+kn9Iv6bf0RyJkIEP5KIllUqZkWmZkVuZkXhZkUZZkWa6DVFmTddmQTdmSbXkt'
    'cGVP9uVADuVFdCwnyInkxHISOamcTE4up5BTyqnkjzCNnFZOJ6eXM8gZ5UxyZjmLnFXOJmeXc8jLUC45t5xHzivnk/PLBeSC8hu+'
    'sFxELioXk4vLJeSScim5tFxG1lA5ubxcQa4oV5Iry1XkqnI1ubpcQ64p15Jry3XkunI9ub7cQG4op8SN5SZyU7mZ3FxOj1rKreTW'
    'chu5rdxObi93kDvKneTOche5q9xN/kfuLveQe8r3YW+5j9xX7if3lwfIA+Wi5GC5GTlUHiYPl0fII+VR8mh5jDxWHiePlyfIE+VJ'
    '8mR5ijxVLoCmyzPkmfIsebY8R54rz5PnywvkhfIiebG8RF4qL5OXyyvklfIqebW8Rl4rr5PXyxvkjfJ6vFneIm+Vt8nb/1KZhnbI'
    'O+Vd8m55j/yfvFfeJ++XD8gH5UPyYfmIfFQ+Jh+XT8gn5VPyafmMfFY+J5+XL8gX5UvyZfmKfFW+JjeAN+Sb8i35tpwX35Xvyffl'
    'euCh/Eh+LD+Rn8rP5OfyC/ml/Ep+Lb+R38rv5PfyB/mj/En+LBdHX+Vv8nf5h/xT/iX/lv/IhAIUqCAFK6RCKbTCKKzCKbzylRQV'
    'SZEVRVEVTfkCDcVULMVWHMVVPGU1FSihEimxkqAkUhIrzUFSJZnSG00FKZVUSmolI0yrpFPSKxmUjEomJbPShMyqZFOyKzmUnEou'
    'JbeSR8mr5FPyKylBQaWQUlgpohRViimluRJKSaWUUlopo5RVyqLySgWlolJJ6QmqKCVRNaW6UkOpqdRSsoM6Sl2lnlJfaaA0VBop'
    'jZUmSlOFws2VFkpLpZXSWmmjtFXaKe2VDkpHpZPSWemidFW6Kf8o3ZUeSk+ll9Jb6aOcJ/sp/ZUBykBlOxisDFGGKjYeroxQRio3'
    'wGhljDJWGaeMVyYoE5VJymRlijJVmaZMV2YoM5VCYLYyR5mrzFNyk+3wQmWRkgksUZYqy5TlygplpbJKWa2sUdYq65T1ygZlo7JJ'
    '2axsUbYq25TtSin0r7JD2ansUnYre5T/lL3KPmW/ckA5qBxSDitHlKPKAnBcOaGcVE4pp5UzylnlnHJeuaBcVC4pl5UrylXlmnJd'
    'WcPeVG4pt5U7yl3lnnJfeaA8VB4pj5UnylPlmfJceaG8VNZSr5U3ylvlnfJe+aB8VD4pn5Uvylflm/Jd+aH8VH4pv5U/CqECFapI'
    'xSqpUiqtMuoFtEXiVUEVVUmVVUWtjTRVVw2Vpy3VVh3VVT3VVwM1VCM1VhPURGpiNYmaVE2mJldTqCnVVGpqNY2aVk2nplczqBnV'
    'TGpmNYuaVc2mZldzqDnVXGpuNY+ak86n5lcLqAXVQmphtYhaVC2mFlfrMCVVBZRWy6hl1XJqebWCWlGtpFZWP8E5sJpaXa2h1lRd'
    '1BrUUeuq9dT6agO1odpIbaw2UZuqzdTmagu1pdpKzUO3Uduq7dT2age1o9pJ7ax2Ubuq3dR/1O5qD7Wn2k7prRbDEein9lcHqAPV'
    'QepgdYg6VB2mDldHqCPVUepodYw6Vh2njlcnqBPVSepbNEWdqk5Tp6sz1JnqLHW2Okedq85T56sGWqguUherS9Sl6jJ1ubpCXamu'
    'Ulera9S16jp1vbpB3ahuUhPjLepWdZv6D/if+q9aEe9Ud6m71T3qf+pedZ+6Xz2gHlQPqYfVI+pR9Zh6XL3HnFRPqafVM+o65px6'
    'Xr2gXlQvqSLqTn5WrqnX1RtqTXBLva3eUe+q99T76gP1ofpIfaw+Uf9HPVOfq7XxS/WVug+9Ud+q79ST6IP6Uf2kfla/qF/Vb+p3'
    '9Yf6U/2l/lb/qIQGNKghDWukRmljEKOxGqfxmgRFTdJkTdFUTdPOAUMzNUtLhxzN1TzN136RoRZpsZagLUSJtSRaUu2aklxLoaXU'
    'UmmptTRaWi2dll7LoGXUMmmZtSxaVi2bll3LoeXUcmm5tXwwr5ZPy68V0ApqhbTCmg2KasW04loJraRWSiutldHKauW08loFraJW'
    'SausVdGqatW06tohuqZWS6ut1dHqavW0+loDraHWSGusNdGaas205loLraXWSmuttdHaau209loHraPWSeusddG6at20f7TuWg+t'
    'p9ZL66310fpq/bT+2gBtoLaNnA6HaEO1YdpwbYQ2UhulhXiMNlYbp43XJmgTtUnaZG2KNlWbpk3XZmgztVnabG2ONlebp83XFmgL'
    'tUXaYm2JtlRbpi3XVmgrtVXaam2NtlZbp63XNmgbtU3aZm2LtlXbpm3X3qFewg5tp7ZL263t0SozezUf7tcOaAe1Q9ph7Yh2VDum'
    'HddOaCe1U9pp7Yx2VjunndcuaBe1S9pl7Yp2VbumXdduaDe1W9pt7Y52V7un3deuoIfaI+2x9kR7qk1Bz7UX2kvtlfZae6O91QL8'
    'XvugfdQ+aZ+1LvxX7Zs2Wvyh/dR+ab+1PxqhAx3qSMc6qVM6rTM6q3M6rwu6qEu6rCu6qrNY1w3d1C3d1h3d1T3d1wP9Hoz0xXSC'
    'nkg/hJPoSfVkenI9hZ5ST6Wn1tPoafV0eno9g55Rz6Rn1ttTWfVsenY9h55THwhz63n0vHo+Pb9eQC+oF9IL60X086iYXlwvoZfU'
    'S+ml9TJ6Wb2cLoIKekW9kl5Zr6JX1TNT1fUaek29ll5br6PX1evp9fUGekM9D2qsN9Gb6s305noLvaXeSm+tt9HLgnZ6e72D3lHv'
    'pHfWu+gtpWvwH7273kPvqffSe+t99L76QdxfH6AP1Afpg/Uh+lk0TM+ER+il4Ci9Ihijj9XH6aPgBH2iPkmfrE/Rk+Np+nR9jzxT'
    'n6XP1ufoc/V5+nx9gb5QX6Qv1pfoS/Vl+j5lhb5SX6Wv1hOotfo6fb2+Qd+ob9I361v0ZGCbbqP/6RnQDn2nvkvfre/R/9OX4n36'
    'fj3gDuqH9MP6Ef2ofkw/rp/QT+qn9NP6Gf2sfk4/r1/QL+qXdBlUwlf1a3oj4YZ+U7+l39bv6Hf1e/p9/YH+UH+kF8FH0FP9mf5c'
    'f6G/1EvC1/ob/a3+Tn+vf9A/6le0z/oX/av+nvyu/9CTM7/03/ofnTCAAQ1kYIM0KIM2PgiswRm8IRiiIRmyoRiqoRm6YRimYRm2'
    '4Riu4Rm+ERihERmxQcJERmIjiZHUSGYkN1IYKY1URmojjZHWSGekNzIYGY3sYmYji5EbZzOyGzmMnEYuYyCfx8hr5DPyGwWMgkYh'
    'o7BRxChqFDOKGyWMkkYpo7RRxihrlDPKGxWMJVQlo7JRxahqVDOqGzWMmkYto7ZRx6hr1DPqGw2MhkYjo7HRxGhqNDOaGy2MlsZF'
    '1NpoY7Q1CsCq5FDc0ehk1Ca7GF2NbsY/Rnejh9HT6GX0NvoYfY1+Rms4wBhoDDKQOMQYagwzhhsjjJHGKGMDHmOMNcYZ441uykRj'
    'kjHZSEJWQ+PJ6cYMY6Yxy5htzDHmGvOM+cYCYyTdHC82lhhLjWXGcmOFsdJYZaw21hhrjZZovbHB2GggtNnYYmw1thnbjf8Z/xo7'
    'jJ3GLmO3scf4z9hr7DP2GweMg8Yh47BxxDDwMeO4ccI4aZwyThtnjLPGOeO8ccG4aFwyLhu96KtGC3jduGHcNG4Zt407xl3jnnHf'
    'eGA8NB4Zjw2de2o8MyrRL4zW1CvjtfHG2AHfGe+ND8YY/pPxFn4xvhrfjO/GD+On8cv4bfwxCBOY0EQmNkmTMmmTMUsxnMmb5ZBo'
    'SqZsKqZqaqZuGqZpWqZtOqZreqZvBmZoRmZsJpj1qcRmEjOpmcxMbmYG09RUZmozjZnWXE6mNzOYGc1MZmYzi5nVzGYORjnMnGYu'
    'M7eZx8xr5jPzmwXMgmYhs7CZDBU1i5l3mBJmSbOUWdosY5Y1y5nlzQpmRbOSWdmsYlY1q5nVzRpmTbOWWdusY9Y165n1zQZmQ7OR'
    '2dhsYjY1m5nNzRZmS7OV2dpsY7Y125ntzZGoo9nJ7Gx2Mbua3cx/zO5mD7On2cvsbfYx+5r9zP7mAHOgOcgcbA4xh5rDzOHmCHOk'
    'uR2PNseYY81x5ngzNTnRzAQmm1PMqeY0c7o5Fs40Z5l7wBxzrjnPnG8uMBeai8zFZnW01FxmLjdXmCvNVeZqc4251lxnrjc3mBvN'
    'TeZmc4u51dxmbjf/Z/5r7jB3mrvM3eYe8z9zr7nP3G8eMA+ah8zD5hHzqHnM7IkXkSfNU+Zp84x51mxLnTcvmBfNS+Zl06OumtfM'
    '6+YN86Z5y7xt3jHvmvfM++YD86H5yHxsPjGfms/M5+YL86WZFOyFb8z26J353vxgfjQ/mZ/N6tijJ6Dv5g/zpzkR/zb/mIQFLGgh'
    'C1ukRVm0xVisxVm8JViiJVmPFcVSLc3SLcMyLcuyLcdyrVrItwIrtCIrthKsRFZiK4mV1EpmJbdSWCmtVFZqK42V1kpnpbcyWBNw'
    'JiuzlcXKamWzsls5rJxWLiu3lcfKa+Wz8lsFzYJWIauwVcQazhezilslrJJWKau0VcYqa5WzylsVrIpWJauyVQpXtapZ1a0aVk2r'
    'KF3bqmPVtepZ9a1TVEOrkdXYamI1tXbh5lYLKzvdympttbHaWonJ9lYHq6PVyepsdbG6Wt2sf6zuVg+rO+pl9bb6WOvIg6i/NcAa'
    'aC03BltDrLTkMGu41RKPtEZZxcAYa6w1zhpvTbAmWpOsydYUa6o1zZpuzbBaoFnWbGuONdeaZ823kooLrUXWYstgtvHLrOXWCmul'
    'tcpaba2x1lrrrPVWKX6jVQW9gVusmdw2a7v1P2uVusPaae2ydlt7rP+svdY+C1AHrIPWIeuwdcQ6ah2zjlsnrJPWKeu0dcY6a2Hy'
    'vHXBumhdsi5bV6yr1jXrunXDumndsm5bCfiudc+6bz2wHlqPrMfWE+up9cx6br2wXlqvrNfWG+utlQ+9tz5YH61Z6LO1AX21vlnf'
    'rR/WT+uX9dv6YxE2sKGNbGyTNmXTNq22wpzN24It2pIt24q9VdBs3TZs07Zs2z5Bu7Zn+3ZgL4aRHdsJdiI7sZ3ETmons5PbKeyU'
    'dio7tZ3GTmuns9PbGeyOOJNNyVnsrHY2ezHIYee0c9m57Tz2ITafnd/eSBa0C9lV2CJ2UbuYXdwuYZe0S9ml7TJ2WbucXd6uYCdG'
    'lezKdhW7ql3Nrm7XsGvatezadoTq2vXs+nYD2wSN7Mb2WNTUbmY3t1vYLe1Wdhm6jd3Wbme3tzvYHe1Odme7i52G7Gb/Y3e3e9g9'
    '7btMb7uP3dfuZ99FA+yB9iB7sD3EVvEweyEeYY+0R9mj7YdorD3OHm9PsCfak+zJ9hR7qj3Nnm7PsGfas+zZ9hx7rj3Pnm+/oBba'
    'i+zF9hJ7qb3MXm6vsFfaq+zV9hp7rb3OXm9vsMfzm+zN9hZ7q73N3m6PFf61+4Gd9i57t73H/s/ea++z99sH7IP2IfuwfcQ+ah+z'
    'q1In7JP2Kfu0fcY+a5+zz9sX7Iv2JfuyfcW+al+zfeqGfdPeId6279h37Xv2ffuB/UN+ZD+2n9iPuGf2c/uF/dJ+Zb+2Dfat/c5+'
    'b2cmP9qf7M/2F/ur/c3+bv+wf9q/7BnkH5twgAMd5NxlSYdyaIdxWIdzeEdwRKcwkB3FUZ2xeBcyHNOxHNtxHAp6ju8ETugc0drA'
    'BCeRk9hJ4iR1kjnJnRROSieVk9pJ46R10jnpnQxORieTk9nJ4mR1sjnZnRxOTieXk9vJ4+R18jn5nQJOQaeQU9hJxRZ1ijnFnRJO'
    'SaeUU9op45R1DlD/2BWcik4lp7JTxanqVHOqOzWcmk4tp7ZTx6nr1HPqOw2cpmQjp7EjUU2dZs5GpoXT0nlItnbaOG2ddk57p4Oz'
    'DnVyOjtdnK5ON2cq093p4fR0ejm9nT5OX6ef098Z4Ax0BjmDnSHOUGeYkxSMcEY6o5w65BhnrFMSjHcmOBOdSc5kZ4oz1ZnmDOVM'
    'cqYzy6HAHGeuM8+Z7yxwFjqLnMXOEmeps8xZ7qxwVjqrnNXOGmets85Z72xwNjqbHJfc4pTB25xBdEP2X2eHs9NpjHY7e5z/nL3O'
    'Pme/c8A56BxyDjtHnKPOMee4c8I56Zz6++6Mc9Y555x3LjgXnR70ZeeKc9W55lx3YnDTueXcdu44u+A9577zwHnoPHIeO0+cp84z'
    '57nzwnnpvHLSUW+ct847573zwfnofHI+O1+cr843Z43xw/np/HJ+O38cwgUudJGLXdKl3FYk47Iu5/Ku4Iqu5Mqu4qqu5uqu4Zqu'
    '5dqu4y4Fnuu7gRu6DXHsJriJ3MRuEjepm8xN7qZwy+EJbGo3jfsSpXPTuxncjG4mN7Pb0crqZnOzuzncnG4uN7ebx83r5nNfCAXc'
    'gm4ht7BbxC3qFnOLuyXckm4pt7Rbxi3rpuTLuxXcim4lt7Jbxa3qtqCqu9eomm4tt7Zbx63r1nPru3lwQ7eR29ht4jZ1m7nN3SVk'
    'S7eV29pt4/YE7dz2bge3o9vJ7ex2cbu63dzyXHe3h9vTHQR6u0nJvm4/t787wB3oDnIHu0Pcoe4wd7jrMyPdK9Rod4w71s2Cxrv/'
    'w5dQfjDZneIuF6e5093ucKY7y53tznHnuvPc+e4Cd6GbjV/sLnGXusvc5e4Kd6U70FztrnHrievc9e4Gd6O7yd3sbnG3utvc7W4v'
    '5193h7vT3eXudve4lLLX3efudw+4B91D7mH3iHsYHHOPu++Yk24ITrtn3LPuOfe8e8G96F5yL7tX3KvuNfe6+xjcdG+5t9077l33'
    'nnvffeA+dB+5j90n7lP3mfvcfeG+dF+5r929+K37zn3vfnA/up/cz+4X96v7zf3u/nB/ur/c3+4fl/DWcdBD3jlIepRHe5cg63He'
    'G1LwRE/yZE/xVE/zdK+Qanp5KdtzSNfzPN8LvNAjqNjbgRJ5ib0kXlIvmVeFSuGl9FJ5qb003noynVeCHIwzepm8zF4WL6uXzetI'
    '5fByerm83F4eL6+Xz8vvFfAKeoW8wl4Rr6j3ExX3SnglvVJeaa+MV9Yr55X3KngVvUpeZa+KV9Wr5lX3ang1vVqe7Zq4rlfPq+81'
    '8Bp6jbzGXhMvid7Ma+4NIFt6rbzWXhuvrdfOa+918Dp6nbzOXhevq9fN+8fr7u02enq9vN6ehvt6/bz+3gBvoDfIG+wN8YZ6w7zh'
    '3ghvpDfKW4vGeGO9cd54b4I30ZvkXYVTvKleE2u6946e6c3yZntzvJTGPG++t9Jc6C3yFntLvKXeMq8uXuGt9FZ5zdk13lpvnbfe'
    '2+Bt9DZ5m70t3lZvm7fd22j86+3wdnq7vHl4j/eft9fb5+33RpIHvUPeYe+Id9Q75h33TngnvVPecvOMd9Zbhc57F7yL3iXvsnfF'
    'u+pd8657N7yb3i3vtnfHu+uNIu97D7yH3iPvsffEe+o98557L7yX3ivvtffGe+u98957H7yP3icvE/fF++p98757P7yf3i/vt3eT'
    'InzgQx/52Cd9yqd9xmf9TCLvj8OiL/myr/iqr/m6vxubvuXbfnnW9T3f9wM/9CM/9hP8RH5iP4lvMsn85H4KP6Wfyk/tK2RaP52f'
    'GmfwM/pJQGY/i5/Vz+Zn93P4Of1cfnkyj5/Xz+dXUQr4Bf1iZmG/iF/UX0kX90v4F+hSfmm/jF/WL+eX9yv4Ff1KfmW/il/Vr+Yn'
    'omv4Nf06wm9Yx6/r1/Pr+w38hn4jv7HfxG/qN/Ob+y38ln4rv7Xfxm/r5wbt/Q5+R7+T39nv4nf1u/n/+N39Hn5P/wLT2+/j9/X7'
    '+f39Af5Af5D/BQ3xh/rD/OH+CH+kP8of7Y/xx/rj/PH+BH+iP8mf7Ddjp/rT/On+DH+mP8tvzM3xl6B5fgK4ySz0u5KL/cfMUr8m'
    'tdxf4bdDq/yGYI2/1l/nr/c3+Bv9Tf5mf4u/1d/mx/h//lZ6h7/T3+Uf1/b4E5i9/j5/v3/AP+gf8g/7R/yj/jH/uD8fnPRP+af9'
    'M/5Z/5x/3r/gX/Qv+Zf9K/5V/5p/3b/h56Zu+bf9O/5dv6R233/gP/Qf+Y/9J/5T/5n/3H/hv/Rf+a/9N/5b/53/3v/gf/Q/+Z/9'
    'LPRXX4Hf/R/+T/+X/9v/4xMBCGCAAhyQARXQAROwARfwwXNSDKRADpRADbRAD4zADATBDpzADbzAD4IgDKIgDhKCREHiQGKSBsmC'
    '5EGKIGVQGqUO0gRpgzY4fZAhuChnChZLWYJfVLYge5AjIOVcQe7glpE3yBfkDwoEBYNCQeGgSFA0KBYUDzZyJYNSQemgTFA2KBeU'
    'DzKRFYNKQeWgShCSpF49qBHUDGoFtYM6Qd2gXlA/6AfnOo2CxkGToGnQLGgetAhaBq2C1kGboG3QLmgfdAhy052CzkGXoGvQLfgn'
    '6B70CHoGvYIHdp+gb9Av6B8MCAYG18jBwZBgaDAsGB6MCEYGo4LRwZhgbDAdjQ8mBBODScHkYEowNZgWTA9mBDODWcHs4DyYG8wL'
    '5gcLgoUBhIuD83BpsCxYHqwIVgargtXBmmBtsC5YH2wINgabgs3BlmBrsC3YHvwv+DfYEewMdgURtSfoSO8N9gWj8IFgI3soOBwc'
    'CY4Gx4LjwYngZHAqOB2cCc4G54LzwYXgYnApuBychVeDa8H1ICO4GdwKbgd3grvBveB+8CB4GDwKqjtPgj7Ks+B58CJ4GbwKXgdv'
    'grfBu+B98CH4GHwKPgfPxa/Bt+B78CP4GfwKfgd/AiIEIQxRiMOdAhXSYRHAhlzIh0IohlIoh0qohlqoh0dBH9oK7dAJ3dAL/bAz'
    'E4al3Id8QkhyicMkYdLwgZQ8TBGaTqowK5MmTBumC2+hkU7GMFNYAfxAWcNsYfYwR5gz3MDkDvOEecN8Yf4wM25OFgoLh0XComGx'
    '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'
    'HCwhEiphEi4REilREi3VyGIlTuIlQRIlSZIlRVIlTcqOux26HmNJtuRIruRJVWJzpMJSEamoVEwqLpWQSkoXE0tLZaSyUjmpvFRB'
    'qihVkipLVaQZSdWk6qEaUk2pllRbapnvfKSeVF9qIDWUGkmFY5pITaUxKf0TomMWB1tJO6PaSG2ldlJ7qXN8R6mTtCTYReoqdZO6'
    'Sz2kntKWuN5SH6mv1E/qL/0lDZAGSn54sDREGioNk4ZLI6SR0pngaGmMVD86J368NEGKD0+SJktTpKnSNGm6NEOaKc2SZktzpLnS'
    'PGm+tEBaKC2SFktLpKXSMmm5tEJaKa2SVktrpLXSOmm9tEHaKG2SNks7Y+nMrdI2abs0IbBD2intknZLe6S90j5pv3RAWhQ4JB2W'
    'jkj/SkelY9J/0nHphHRSqkefls5IZ6Vz0nnpgnRRuiRdlq5IV6UdqdelG1JU5JZ0W7ojtU+9J92XHkgbA4+kx9IT6an0THouvZBe'
    'Sq+k19Ib6a30TnovfZA+Sp+kz9IX6av0Tfou/ZB+Sr+k39IfKZcckKPkaDlGnh8blIvHLImPyMeDtYAEOVFOkpPlFDlVTpPT5Qw5'
    'U84tZ8l55Gw5r5xPzi8XkAvKtxMAGZQhGZZvJKIyJuMyIZMyJdMyIx9O5mReFmQpbmCWLCuyKmuyLhty0wAYsWVHdmVP9uX8ocLy'
    'tTy/YorJxeVbqS3ZtLTSchm5rFxOLi9XkCvKleTK8qWMqnL97Ory8GBNuZZcWz6VWlfeEaovN5BrFWgkF05sIjeVm8nN5RZyS7mV'
    'fCzQRm4rt5Pbyx3kjnInubPcRe4qd5MnRHrIPeWo1N5yH/liqJ/8Pe4veYA8UB4kD5aHyAmxw+SKoRHyRXiUPFoeI4+Vx8nj5Qly'
    'BjhJ7h4zRZ4qT5OnyzPkmfIsebY8R54rz5MjyQvkhfIiebG8RF4qL5OXyyvklfKq/9M1cqv4dfJ6OS4hl7RJ3ixvkangb6ln/kqB'
    'f+Qd8k7Zzdwt75GP5N4nLyMOyAflQ/Jh+Yi8NuqofEz+Tz4un5BPyqfk0/IZ+ax8Tj4vX5Avypfky/IV+ar8OHJdviHflG/Jt+U7'
    '8l35nnxffiAXT3skP5afyE/lZ/Jz+YX8Un4lv5bfyG/ld3K7+A/yR/mT/Fn+IqeGvsnf5R/yT/mX/Fv+I+dSpueJUqKVGCVWCSoh'
    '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'
    '9dPV7n4P/31aL7+338fv6/fz+/t/+QP8gf4gf7DfBWyVb5g/3B/hj/RH+aP9MX561ji/a8YE/2vKJH+yP8Wf6k/zp/sz/Jn+LH+2'
    'P8ef68/z5/sL/IX+In+xv8Rf6i/zl/sr/I5xq/zVfl9mrf8LW+9v8C9Eb/JHxw2C/vZ/ZG3zt/v/+Dv8nf4uf0D8Hn+vv8/f7x/w'
    'D/pdA4f9I/6//lH/mD8/KoKc8E/6p/zTfijMpZ7zpUJboy/6l/zL/hX/qn/NHxm84d/0b/m3/Tv+Xf+ef99/4D/0H/mP/Sd+n7Rn'
    '/nP/hf/Sf+W/9t/4b/13/nv/g4/GP9A++1/8r/43/7v/w//pnwn99kfDuXICOfljo3NuhCeiwZxQTjgnknMyJj4nIScxJyknOScl'
    'JzUnLWd4wYyczJzVwaS4PDnZOXlz8uUMFwrkFMwplAMgYA6UA+cgOWgOlvPRJXLInNIhOofJYXO4HD5HyBFzpBw5R8lRc+Zl6TlG'
    'jplj5dg5Ts7/GCinwCwbBoC2t2bbbdWWVi0b72PbXrZt27Zt27aNL9s2/v/6XJyrc+r5J8U08Pv9gB/0Q37Yj/hRP+bH/XJ8rapQ'
    'aEQY42f9nJ/3C37RL/llv+JX/cWTdf/nWNNv+W2/43f9nr/A39DfyN/YnxpXULRIzdI5Lfwt/a38N0q18bf1lw1v7+/g7+jv5O/s'
    '7+Lv6q8W3N3fw9/T38vfpngff19/P39//wD/QP++wMH+If6h/mH+4f4R/pH+Uf7R/jH+sf5x/vH+Cf6J/kn+loFT/FP9X8PCgmb4'
    'Z/pn+Wf75/hLhd2Nm+9f4F/oX+Rf7F/iX+p3o+ZlrPCv9KfHrvav8a/1r/Ov97+ov9G/yb/Zv8W/Lnybf7t/h3+nf5f/QrgUcimy'
    'Sep+/wG/7jvkP+w/4j/qjwzKzD3hP+k/5Z+ceMZvJp7zn/df8F/0X/Jf9l/xX/Vf87+odcN/03/Lf9t/x/+f/67/nv++35/10P/I'
    '/9j/xP/U/8z/3P/C70W+8r/2v/G/9b/zv/d/8I+O+OT/7P/i/+r/5v/u/+F/Fv7L/9v/x//X/89fCAgAfEBhoAgQCAQBwcCdCqHA'
    '55hwIAKIBKKAaCAGiAXigDnlEoBEIAlIBlKAVCANSAcygD9hRYEsIBsoBhQHSgA5QC5QEigFlAbKAGWBPOBLhFy3ApAPVAQqARMT'
    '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'
    'hUpiZbGKWFWsJlYXa4g1xS5htcU6YnpgPZH0rQ/3i4AIipAIiyV9c5MwERe3B5IiJdIiI25P5UReFERRlMT1eYqoipqoi8vrV0nD'
    'y9ni2oT1aZ5YIDYUG4mNxSbi1uhmYnOxhdhSbCUOi24jthXbie3FDmJHsZPYWewidhWJjO5i8QrHoyfxvcU+Yl+xn9hfHCDuLT1I'
    'HCyejRkqDhOHiyPEkeIocbQ4RhwrjhPHixPEieIkcbI4RZwqFhQW8maIM8VZ4mxxjjhXnCfOFxeIC8VF4mJxibhUXCYuF28krxSf'
    'J6wW14g7yq0T14sbxI3iJnGzWCh6q3gjb7u4QywRsUvcLe4Rk2P3iV3DDoizgg+Jd1OPiEfFY+JxsVjgSfGUeFo8I54Vz4ktMy6I'
    'F8VL4mXxipgTfSD1unhDvCneEm+Ld8T/xLviPdHIeyA+FB+Jj8Un4lOxXtDUIi/El+Ir8bX4RnwrvhNr1/ggfhQ/iZ/FWflfxW/i'
    'd/GH+FOsWum3+EdcVDghtpAUIPmkwtKjtEApSAqWNtcMlcKkcClCGpQQJUVLMVKsFCfFSwlSopQkJUspUqqUJqVLGVKmVFS6HvAx'
    'rJhUXCoh5Ui5UkmplFSmVKFqZaX1tctJpTIrSPlSRamSVFnKr1w44DNaXaoh1YysJdWW6kh1pfmJt7N2BvolQAKl0HhYelP0SSwm'
    '4RIhkRIlTUhZU4+VOImXBEmUjsXJkiKpkibpkiGZkiXZkiOdjPSkAikztpHUWGoiNZWaSc2lFlJgbCuptdRGaiu1k9pLHaSOUq4v'
    'OLGL1FXqJnWXekg9pV5Sb6lkcl+pn9RfGiANlAZJg6Uh0oHYYdJwaYQUFTFKGi0tAEKSxknjpQlS2+BJ0mRpijRVmiZNl2ZIM6VZ'
    '0mxpWl02dJ7UJ3yBtFBaJC2WlkhLpcZ5y6VtzEpplbRaWiOtldZJ66UN0kapVkSof4u0VVIStkslU/pH7JJ2S3ukvdI+ab90QDoo'
    'fYuflXBEOiodk45LJ6R+UbeYA+FnpLPSOem8dEG6KF2SLktXpIroNem6dEO6Kd2SKoZ9a/CfdFe6J92XHkgPpUfSY+lHyMgiz6Tn'
    '0gvppfRKei29kd5K76S6aR+kj1L/6M/SF+mr9E36Lv2Qfkq/pN/SH+mv9E8qJCdn+uTCchE5UA6SXyeGyKFymBxSJ0KOlKPkaLlS'
    'dKycUyFeTpAT5ST5uJQip8pp8jcwQ86U5yZ2KJwtF5OLyyXkHDlXLimXkkvLOVWbpufJ5eTycgU5X+6XV0muLFeRq8rV5OpyDbmm'
    'XEuuLdeR68r15PpyA9kvx0aDcqWI6JKIjMqYjMuETMqUTMtnC7PyS5CXBVmUJVmWFVmVH1fUZUP+FPwx1JYd2ZU9eWvJn/UbyY3l'
    'tv6mcjO5oa+F/ABtJbeW28hfgjdFtpd3hneUO8md5S5yV7mb3F3uIfeUe8m95T5yX7mf3F8eIOfXGyQPltthQ+Vh8nB5hPwqcJQ8'
    'Wr5aaax8Nv1kjQnyrZz1UZPlKfJUeZo8XZ4hb0mcJc+W58hzZTt+vgyF8f5F8vjIV+FL5WXycnmFvFJeJa+W18hr5XXyevl50EbZ'
    'qL1Z3iK7idvk7fIOeae8S94t75H3yvvk/fIB+aB8SE5KPSJPzzomH5frVTopn5JPy2fks/I5+bx8Qb4obxMuy1fkq3J78bp8Q74p'
    'd5UelkoPfRJwV74n35cfyA/lR/LoLDMuLvB6xHP5hfxSfiW/lt/Ib+V38nv5g/xR/iR/lr/IX+Vv8nf5h/xT/iX/lv/If+UNsYWU'
    'AMWnSJlFlEAlSAlWQpTaJcKU7UF1mUglSolWYpRYJU6JVxKURCVJSVZSlFTlX0C6kqFkKkUVKzZb2ZpQXCmhcKG5SkmllFJaKaOU'
    'VfKUckp5pYKSr1RUvpasrOytUVWpplRX7gQEZ9RSait1lLpKPaW+0ivCrywFQAVSsMo7yqMKpuDK3kQ0nlJohVFYhVN45VCKqEiK'
    'rChKzQRN0RVDMRVLsRVHcRVP2RDeUGmkNFaaKE2VZkpzpX3OKL6V0lppo9QLaxvfXpnfoKOSlNRZuR83OKab0l3pofRUeim9lT5K'
    'X6Wf0l8ZoAxUBimDlSHKUGWYMlwZoXRMGaUE82OUscrruPHKBCW6zCQlO3SK8q/UptTpygxlpjJLma3MUeYqBUnzlQXKQmWRsliZ'
    'HbdUWaYsV1YoK5VVympljbJW2RuwXtmgbFQ2KZuVLcqFqBGlTtTaoexUdim7lT3KXmVI/Eb/EXhe3UPKYeWIclQplnVcOaHMzzml'
    'nFYOR59VzinnlQvKReWSclm5olxVBkddV24oN5Vbym3ljvKfcle5p9xXHijTwx4pj5UnylPlmbKqPBHwUnmlvFbeKG+Vd8p75YPy'
    'UfmkfFa+KF+Vb8rRrB/KT+WX8lv5o/xV/iktAwJUnxofUUQNVL+GBKshan58mBquRqiRapQarcaoCb44NV51fIlqkpqspqipapqa'
    'rmaomWpRNUvNVoupxdVtsTlqrlpSLaVezi2jlk3LU//FllcrqPlqRbWSWlmtogaEjQk4m11DranWUmurddRBkfXU+moD1a8CKqju'
    'y/wRg6ioiqm4ejmVVCmVVhmVVTmVVwVVVCX1Xayiqqqm6qoSbaqWaquO6qqeWqCWLd1Ibaw2UZuqzdTmagu1pdpKba22Uduq7dT2'
    'age1o9pJ7ax2UUN93dTuag+1p9pL7a32Ufuq/dT+6gB1oDpIHawOUYeqw9Th6gh1pPolsQUwRh2rjlMrhE1Qb/kmqZPVKepUdZo6'
    'XbV8M9VZ6mx1jjpXnafOVxf5FqqL1MXqEnWWL8W3XF2hrlRXxqxW16hr1XXqenWDOrniJnWzukXdqm5Tt6s71J3qLrVI0oOkveo+'
    'db96QD2oHlIPq0fUo+ox9bh6Qj2pnlIb1T6jnlX3hJ1XiZiL6iX1snpFvapeU6+revRN9ZYan3hHPRN7V72n3lcfqLfLJJV8rD5R'
    'n6rP1Odq4biX6iv1tfpGfau+U9+rH9SP6if1s/pF/ap+U7+rP9Sf6i/1Rvwf9a/6Ty2kBWg+rbBWRAvUgrRllUO0lf6GzKqMCC1S'
    'i9KitRitSsLApHgtQUvUkrRkLUVL1dK0dC1Dy9SKallatlZMK66V0HK0XK2kVkorrZXRymp5WjmtvFZBy9cqapW0yloV7WR+NQ0s'
    'WkOrqdXSnjJ1tLpaPa2+1kD7UAXQQK2SCGuIhmrtiuBafD1Se5JEa4zGav/l8pqgiZqkyZqiqZqm6ZqhmVqJ0rbmaFtD/6tRoDXU'
    'GmmNNdHXVGumNdc6lkiKbaW11iYEttUGV22vddA6aoUTOmtdtK5aN6271kPrqfXS9iX20fpq/bSE1Hsl/6YP0gZrQ7Sh2jBtuDZC'
    'G6nFRY7WxmgZiesajNcmaOPqzvZP1qZoU7Us/3RthjZTm6XN1uZoc7V52nxtgbZQW6Qt1tb6lmrvI5ZrK7SV2ipttfYvaa22Tluv'
    'bdC6Jm3SNmtbtK3a2KrbtR3aTm2Xtlvbow0qtU/brx3QctMOaVn0Ee2odkw7rp3Q1IhT2mktIuusdk47r13QLmqXtMvaFe2qdk27'
    'rt3QbmoA8yH9jrYr6a52T7uvPdAeahjxWHuiPdWeac+1F9pL7ZX2WnujvdXeae+1D9pH7ZP2WfuifdW+aQlxP7Sf2i/tt/ZH+6v9'
    '0wrpAbpPL6wX0QP1IP1RSogeqi9LDdcj9Eg9So/WY/QGsXF6vJ6gF6u6t0iynqKfx9P0v9jiuEy9qJ6lZ+vF9OJ6CT1Hz9WpqFJ6'
    'ab2MXlbP08vp5fXNMXuTR5fxIo5kVtGr6tX0dbE19Jp6Lb22Xkevq9fTu0Q00P06oIM6pMM6oqM6puM6oZM6pdN6q0hWl0N5XdBF'
    'XdJlXdFVfVL6m7TvyWfiLH2bz9Fd3dML9IZ6I72xnsQ31ZvpW0Jb6F9qttJb6230tno7vb0eh3bUO+md9S56V72b3l3voffUt2Ue'
    'zumj99X76Q1KDtAH6oP0wfoQfag+TB+uz40ZqY/SR+tj9LH6OH28PkGfqE/SJ+tT9Kn6NH152Ax9pr4xd1SpOfpcfZ5+J2mBvlA/'
    'H7lYX6Iv1Zfpy/UV+kp9lV6x6ho9r3y5yPX6Bn2jvknfrG/Rt+rb9O36Dn2nvkvfre/R9+r79P36lhgi4ZB+WD+iz/Ud00NTTugn'
    '9VP6af2Mvj7pnH5ev6AfqnVJ7514RccqH029rt/Qb+q39Nv6Hf0//a5+T7+vP9Af6o/0x/oT/an+TH+uv9Bf6q/01/qwUm/1d/qk'
    '7A/6R/2T/ln/on/Vv+nf9R/6T/0b81v/o//Va+UXMgIMn1HYaFYs0Agygo0QI9QIM8KNzRmRRpQRbcQkxRo1E+ONBCPRWJyUbDzN'
    'SzXSjHQDKpJpFDWyjGyjmFHcKGHkGLlGbDyaXtooY5Q18ox9qY9TKhj5RkWjklHZCA+eFF/NGJM1NLumUcuobdQx6hpnffWNBobf'
    'AAzQgAzYQAzUwAzcWFaLNCiDNhiDNTiDN8wI0ZAMLkAxVpfRDN0wDNOwDNtwDNd4WbSi0NBoZDQ2mhhNjWZGc6OF0dJoZbQ22hht'
    'jXZGe6OD0dHoZHQ2uhhdjW5Gd6MP1dO4LfyN7WP0NfoZ/Y0BxkBjkLErYIgx1BhmDDdGGCONUcZoY4wx1liKjDcmGFNDJxmTjeCU'
    'qcY0Y7qxN2mmMcuYbcwx5hrzjPnGAmOhschYbCwxlhr1+OVGUp2VxirjT9wao1HcOmO9scHYaGwyNhtbjK3GNmO7scPYaewydht7'
    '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'
    'BkUfUcYFf0WOKyeUk8oppXYa0/Gsck5JDbugnJcuKZeVK8pV5ZpyXbmh3FRuKf8ot5U7SlT8wtj7ygPloYImPVaeKE+Vf5UlgRHA'
    'C+Wl8kp5rbxR9mW8U94rH5SPypaoz8oX5Xalb8p35Yfyn/JTQbHfyh/lRFk/1V8NUAPVkmqQWkotrZZRy6q7M+rGhaphargaoUaq'
    'UWq0GqPGqnEq6Z+gJqpJarKaoj5KTVPT1Qw1U81Ss9XAmrnq7f7l1Hz1QoUKakW1klpZLVCrqFXVamqAfw21pvqqSS01Kzm5+8uE'
    'emp9tYG6uUaL7MZqE7Wp2kxtrrZQh6S3UlurbdQita3aTm2vdlA7qp3UzmoXtVjtqkYmdld7qPX8e6m91T5qX7Wf2l9d4jdQ9amA'
    'CqqQCquIiqqYiquESqqUSquMyqqcyquCKqqSKquKqqolYnTVUE3VUm3VUV3VUwepg9Uh/yMbpg5XR6gj1VFq56Ax6lh1nDpenZw6'
    'UZ2kTlanqFPVaep0dYZ6ts8sdbb6lzpHnas+Z+erX8IXqovUxeoSdam6TF2urlBXqqvU1eoadQS5Tl2vblD3+G1SN6tDY7eq29Tt'
    '6g71b3Wnukvdre5RC/P2qfvVA+qn1ildD6tH1KPqMfW4ulc8qUbnnla/x51Vz6nn1ZOtL6qX1Mvqvp5X1WvqdfWGelO9pf6j3lbv'
    'qPcb3FPvq43LPVTjKjxWJ6U8Vf9Vn6ltA1+oL9XZ/V6rb9S36jv1vPRBdcI/qZ/VL+pX9Zv6Xf2hPs/8qf5Sf6t/1BKanwZ0CNAC'
    'tZJakFZK25RTRiur/Rt2qlL1mDCtTVyEFql9bxWtHcmI1eK0eC1BS9SStGQtRUvV0rR0LaiwYessLVv7UiNXy9PKaflaea2CVlGr'
    'pFXWCrTcClW1aloxVUOrqRVqtbTaWh2trhYr1NcaaA21RlpjbWn7plozrbmW172l1kr7L66NVqS11dpp7bUOWketk9ZZ66IVa121'
    'nNLdtR5aer1eWun8Plr/mH5af+0vbKB2O2FxOVB7nAJriIZqmIZrhEZqlEZrEYwRw2m8JmiiJmmypmiqVj5T146Emdpm3NaaRLia'
    'pw3SWkYP0YZqw7Th2ggN6XE5ZbQ2RsNDxmkhYRO0idokbbI2RVsZME1bMHCGNlObpZ0r9Zc2R5urzdM2Mwu0hdrArL6JS7T1/qer'
    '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'
    'ARZoQZYTi1iohVm4NSiGD6OstDzGYi3O4i3BEi3/ANla2ku1NEu3DMu0LMu2HMu1PGuQNdgaYg21hlnDrRHWSGuUNdrKzB5rjbPG'
    'WxOsidaZ8ueaTLGq955mTbdmWDOtWdZs60L8olpzrUO96lVaYC20TvGLrSXWUmuZtdxaYa20VlmrrTXWWmudtd7aYG20eqZvtrZY'
    'W61t1nZrh/W3lVpBaLvb2mPttfZZ+60D1kHrkHXYOmIdtY5Zx601cSetLQ1OW2esTz3OWfPKXLAuWpesyxaY+TR1gP91i6tTK/iW'
    '9avcbeuOdde6Z923HlgPrUfWY+uJheT+az2znlsvrBkhj5q/tt5YTTu8s95b37WP1ifrs/XF+mp9s9jyP6yX+T+tX9Zv649Vwvaz'
    '/e0AO9Bu0TDILmWXtsvYZe1gO8QOtcPsuIAIO9LeWO1tdIwda8fZ8XaCnWgn2cl2ip1qp9mX5Qwbz8mys+0cO9fOs8vZ+XZ5u4K9'
    'DqxkV7YLbLNwE1rN7pK0F6xpF9pXwkqE1bHr2vXs+nYDu6HdyG5sN7H1zGZ2c7uF3atOK7u1XS2nyLbD29nt7Q52R7uT3dm+k1Rs'
    'd7Wlvoea9rAb9tR69Lb72MOr97PvlhpgD7R9NmCDNmTD9pcE1MZs3C7duW8WZdM2Yx9sydm8LdiiPa92o/rX01Vbs3XbsE3bsm3b'
    'sV37VuIge1byEHuoPcyukjbCHlB+lD3aHmOPtcfZ4+0JdnFi4xSyxhT7Q6Vp9nT7f/vPnmWnFPxlz7Hn2vPs+fYCe37OInuxvcRe'
    'ai+zl9sr7JX2Kjs8eo291l5nr7c32BvtTTaQuMXeam+zt9s77L/tnfYue7e9x95r77Mp/529NzReIN8EjthH7XLljtsn7JP2Kftb'
    '2Bn7rH3OPm9fsLGKnXIu21fsq/Y1+7pdKfCm3bHPP/Zt+4591/Yi+zR4n/DQZgc+tp/YT+1/7Quhz22geGXGK/u1/camar2z39vZ'
    '6R/tT/Znu03EV/ub/d3+YfdMbZXyy/5t/7FLOEf6+DsBzmK8pBPklHJKO2Wcsk6wE+J0Sg9zwp1X6ZFOlBPtxDixTpwT7yQ4FfyT'
    'nGQnxUl10px0J8PJdLKcbCfHyXXynHJOvlPeqeBUdCo5lZ0Cp4pT1anmVHdqODWdQqeWU9up49R16jn1nQZOQ2dLy6r9Wpdt6jRz'
    'mjstnPc5rZzqyZ3Ti5y2zjf+dJqW1dHp5HR2IoOKna5ON6e708OBkno50c36OH2dfk5/Z4BTMtHnAA7oQA7sIA7qYA7ujCWnB5zO'
    'px3GYR3OScwXHNGRHNmJKhiRpTm7q+3JNx3LsZ2qMa7jOYOcwc4QZ6gzzBnujHBGOqOc0c4YZ6wzzhnvTHAmOpOcyc4UZ6ozzfGv'
    'OcOZ6cxyZjsPzTnOzQ5ze893FjgLnUXOYmeJs9RZ5ix3VjgrnVdZq51O7f/OmlxqvRNTY6OzydnsbHG2OvVbbXfG2lniTiet+EbQ'
    'HmevY6fFZBxwDjqHHCb+iHPUyY0/7pxwTjqnnNMO04Q1KtUF2QvOReeSU5x/xbnqXHOuOzecm84tJ7fGbeffGnede85954Hz0Hnk'
    'PHaeOE+df51nznPne+JL55Xz2nnjvHXeOe+dD85H55Pz2fniVKnyzdlbUBD/n/PT+eX8dv44JVw/198NcAPdfaVHCqXc0m4Zt6x7'
    'iv2vYqgb5oa7J0PvC1FutBvjxrpxbryb4F5qn+Qmuyluqpvmprs5uZlulpvt5ri5bmdxCJjvlncruBXdSm5RVoFbxf0BVHOruzXc'
    'mm6hW8ut7Y6KruvWc+u73/s0dKMH5tdq4jZ1m7nZYgu3dEErt7Xbxi1y27o7O7Z3O7gd3U7uqowubrHb1e3mdnd7uD3dXm5vt4/b'
    '1+3n9ncHuANdnwu4oHt0AOx2zymKrlcVd5+E/GkwnRvViHFZl3N516+U6Eru8lTFVV3N1V3DNV3LtV3HdV3PHeQeLDfEHeoOc4e7'
    'I9yR7ij3cEgj31h3nDveneBOdCe5k90p7lR3mjvdvRc8053lznb/cue4c915bnbMAnehu8hd7BYweONl7nJ3hbvSXeWudte4a911'
    '7gRgg1vYepO72d3ibnW3ub26z004W5HO2OXuds2Uve4+9yd3wD3oHnI/UEfco+4xNz/9hPtX9ij/0+4Z96x7zj3vXnAvupfcy+4V'
    '96p7zb3u3nBvurfcf9zb7rm8u+499777wD1ZmJz+2H3iPnXR6Jrxz90X7kv3lfvaPZRc1P6d+95t1vej+8ltF9066av7zf3u/nD/'
    'c3+6v9zf7h+3hHcp298bnBPolfSCvFJeaa+MV9YL9kK8UC/MC/civEgvyov2YrxYL86L9xK8dX5JXrKX4t1k0rx0L8PL9CKpbC/H'
    'y/XyvHJevlfeq+BV9Cp5lb0Cr4pX1avmVfdqeDW9Qq+WV9ur49X16nn1vfVNG3pa9cZeE+8U3cx7kt/Ca+m18opKtvGKvLZeO6+9'
    '18Hr6HXyOntdvGKvq9fN6+718JaovbzeXh8vKKGf198b4A30fB7g/aoKebD3BSbqfUjCPcIjvRmd3tdlvKiYrtnHOs+tLnqDMmVP'
    '8VTvW6LuBaWYnuU90M+Xdj3If5A32BviDfWGecO9Ed5Ib5TXO2aMN9ZjU343m+BN9CZ5k70pnpk1zZvuzfCmlprlzfb+8uZ4c715'
    '3nxvUNemEYu8xd4Sb6m3zMss/yF0pbfKW+2t8dZ667z13gYvv8omb7O3xdvqbfO2ezu8v72d3rryu7093l5vn7ff+5By0DvkHfaO'
    'eEe9Y95x74R30jvlnfbOeGe9c96wiAveRe+Sd9m74t0rXTLjunfD65N9y0sqvu3d8b4MuOdFhj3wHnqPvMfeE++ptzzzmbfeLox7'
    '6b3yXntvvHUt3vq99z54H71PXlbM7XJfvW/ed++H95/30/vl/fb+eP8Hs7kP6g=='
)
_hostmem_case_map_bytes = zlib.decompress(base64.b64decode(_HOSTMEM_CASE_MAP_B64))
if hashlib.sha256(_hostmem_case_map_bytes).hexdigest() != HOSTMEM_CASE_MAP_SHA256:
    raise ValueError("Embedded memory key map checksum mismatch")
_HOSTMEM_CASE_IDS = torch.tensor(struct.unpack("<32768H", _hostmem_case_map_bytes), dtype=torch.int32)
del _hostmem_case_map_bytes

HOSTMEM_ROWS = 67_108_864
HOSTMEM_PRIME = 67_108_859
# 64 values per row (smoke40 02: at 128 the owner update outlasted the step even with 3 threads); the K*d memory
# vector fills the first K*d value dims of layers 0-2 (zeros pad the rest).
HOSTMEM_DIM = 64
# Pipeline depth: the gather of batch t sees the tables after every update through step t-1-HOSTMEM_STALENESS.
# Update s aggregates as soon as its gradients arrive and applies its writes between the gathers of batches
# s+HOSTMEM_STALENESS and s+HOSTMEM_STALENESS+1 on every rank (about one step of wall time at 2).
HOSTMEM_STALENESS = 2
# Gradient/index exchange slots, cycled by step (one update in flight needs two; three leave margin).
HOSTMEM_SLOTS = 3
# Adam on the touched rows only, with the value-table group's hyperparameters (lr x lrm, no weight decay);
# fp32 master rows, moments stored in bf16 (round to nearest even), the update itself computed in fp32.
HOSTMEM_BETAS = (0.8, 0.995)
HOSTMEM_EPS = 1e-10
# Unique (head, row) keys per owner-update chunk: the chunk's rows, moments and gradients stay in L2.
HOSTMEM_CHUNK = 1024
# Gloo timeout of the update thread's barriers.
HOSTMEM_TIMEOUT_SECONDS = 1800
# Extra finalization reserve when host memory is on: drain the last update, copy and write 68.7 GB of bf16 tables
# (full-size CPU round trip: clone 2.4 s + save 43.6 s; the stop rule keeps the declared schedule horizon and ends
# training this much early, so the reserve must stay below 10% of the budget for the EMA tail to be sampled).
HOSTMEM_RESERVE_SECONDS = 75.0
# Set by main() before building the training model: the tables then live in HostMemory, not in the GPT.
HOSTMEM_EXTERNAL = False
# Intra-op CPU threads per rank for the host-memory gather and update. 3 threads x 64 ranks oversubscribed the
# 192 vCPUs and slowed the step (smoke40 02: 0.51 s vs 0.44 s at 1 thread), so torchrun's 1 thread stays.
HOSTMEM_CPU_THREADS = 1
# Device of the scoring tables at construction; load_for_eval builds them on "meta" and assigns the checkpoint's.
_HOSTMEM_BUILD_DEVICE = "cpu"
# FP8 (e4m3, double-row TensorE) MLP forward and dgrad in training; wgrad and scoring stay bf16.
MLP_FP8 = True
# FP8 QKV projection forward and dgrad in training; wgrad and scoring stay bf16.
QKV_FP8 = True
# Recompute the MLP hidden activation r = relu(x W1^T) in the backward (mlp8_hidden, bitwise equal to
# the forward's) instead of keeping it for every layer: 2.87 GB at device batch 16, width 1536.
MLP_RECOMPUTE_HIDDEN = True
# Fuse RoPE + QK RMSNorm into the FP8 QKV GEMM epilogue: q, k, v leave the GEMM head-major,
# the [N, 3C] qkv intermediate is never written, and the backward derives the norm gradient
# from the saved post-norm q, k.
QKV_ROPE_FUSED = True
# Partition-major layout for the training attention path's head tensors (requires QKV_ROPE_FUSED).
ATTN_PM = True
# Leaner RMSNorm backward kernels for the residual glue (mix_norm_bwd3 / add_norm_bwd3).
NORM_BWD_V3 = True
# Reduce-scatter the Muon groups' gradients straight into each rank's shard (packed .grad views).
GRAD_RS = True
# Owner-chunk communication: the 54 Muon matrices are packed into 30 equal 3M-element owner
# chunks and the three vocab tables into ZeRO-1 row shards. One reduce-scatter and one
# all-gather per family move COMM_DTYPE, replacing 64-slot fp32 groups that were 72% padding.
PACKED_COMM = True
# Owner chunks may hold up to this many of the largest Muon matrices when one per rank does not fit.
MUON_CHUNK_MAX_MULTIPLE = 4
# Batches prepared ahead by a background thread (0: synchronous, as in 17).
LOADER_PREFETCH = 4
# Embedding-table gradients over the batch's unique ids only: the loader thread maps tokens to
# a fixed compact vocabulary of EMB_COMPACT_VOCAB rows, the FP8 one-hot kernel runs at that
# size, and one row scatter restores the dense gradient. 0 disables (full-vocab kernel).
EMB_COMPACT_VOCAB = 8192
# Hashed n-gram table gradients on a per-batch compact vocabulary of B*T rows (every row of a batch's
# hashed ids fits): the full-row FP8 one-hot GEMM over 32,768 rows becomes one over 16,384 at device
# batch 16, then the rows scatter back. Same per-row sums in the same order as the full-row path.
NGRAM_COMPACT = True
# Head-merge + attention out-projection fused into one NKI kernel each way (non-XSA layers).
PROJ_FUSED = True
# Training head: fused NKI GEMM + softcapped log-sum-exp forward and a streaming CE
# backward (scoring stays eager).
HEAD_FUSED = True
COMM_DTYPE = torch.bfloat16
# Table gradients stay fp32: AdamW normalizes per element, so bf16 cancellation in the
# rank sum would flip the sign of near-zero means. Table weights still all-gather in COMM_DTYPE.
TABLE_GRAD_DTYPE = torch.float32
# Muon gradients also reduce-scatter in fp32: the Anvil maps orthogonalize near-low-rank early
# gradients and amplify bf16 rounding of the rank sum into full-rank noise; at 16 blocks one owner
# update diverged on device (26-depth16-fast probe-1800-01). Weights still all-gather in COMM_DTYPE.
MUON_GRAD_DTYPE = torch.float32
# Head merge (+XSA) fused into an FP8 out-projection that reads the PM attention output.
PROJ8_PM = False
# Embedding-table gradients (wte + value embeddings) on FP8 double-row one-hot GEMMs.
EMB_BWD_FP8 = True
# Attention backward keeps dK/dV accumulators in PSUM across query groups.
ATTN_BWD_PSUM = True
# Multi-use activation gradients (x0, U-skip sources) summed inside the mix-norm backward.
GRAD_ACC_FUSED = True
USE_SMEAR = True
USE_ORTHO_INIT = True

WARMUP_STEPS = 20
# LR cooldown over the final COOLDOWN_FRACTION of the charged budget, scheduled by
# wall clock rather than step index: the run stops on the deadline, so the final
# step count is not known when the decay has to begin.
# 0.50, re-derived twice. The original map (0.20 +0.0052, 0.35 baseline, 0.40 -0.00036,
# 0.50 +0.0029) was built under best-fit packing at 2.09 epochs with BigramHash present.
# Under the current recipe the optimum moved a long way: 0.45 beat 0.40 by -0.0006694,
# and 0.50 then beat 0.45 by -0.0002977, each across two seed-42 runs. 0.50 had been
# discarded once as "not separable" against a noise floor that later turned out to be
# 7.5x too large -- see numerical_noise_floor in FACTS.json.
COOLDOWN_FRACTION = 0.50
COOLDOWN_FLOOR = 0.02
# Every distinct learning-rate and momentum scalar is baked into a compiled optimizer
# kernel as a constant, so a value the run has never produced before costs a fresh
# compile. Snapping both schedules onto fixed grids that do not depend on run timing
# bounds the number of distinct values to COOLDOWN_LEVELS + MOMENTUM_LEVELS.
COOLDOWN_LEVELS = 32
MOMENTUM_LEVELS = 8

COMPUTE_DTYPE: torch.dtype = torch.bfloat16
# Frozen inference precision; training retains compute_dtype_for unchanged.
EVAL_COMPUTE_DTYPE = torch.float32


# -----------------------------------------------------------------------------
# Device / distributed setup

def neuron_available() -> bool:
    try:
        torch.device("neuron")
        return True
    except Exception:
        return False


def detect_device_type(requested: str = "") -> str:
    if requested:
        return requested
    return "neuron" if neuron_available() else "cpu"


def compute_dtype_for(device: torch.device) -> torch.dtype:
    return torch.bfloat16 if device.type == "neuron" else torch.float32


def init_runtime(device_type: str):
    assert device_type in {"cpu", "neuron"}
    torch.manual_seed(42)
    ddp, rank, local_rank, world_size = get_dist_info()
    if ddp and device_type == "neuron":
        dist.init_process_group("neuron")
        device = torch.device("neuron")
    elif ddp:
        dist.init_process_group("gloo")
        device = torch.device("cpu")
    else:
        device = torch.device(device_type)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return ddp, rank, local_rank, world_size, device


def cleanup_runtime() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def synchronize(device: torch.device) -> None:
    if device.type == "neuron" and hasattr(torch, "neuron"):
        torch.neuron.synchronize()


# -----------------------------------------------------------------------------
# Model

@dataclass
class GPTConfig:
    sequence_len: int
    vocab_size: int
    n_layer: int
    n_head: int
    n_embd: int
    use_bigram_hash: bool = USE_BIGRAM_HASH
    bigram_vocab_size: int = BIGRAM_VOCAB_SIZE
    bigram_dim: int = BIGRAM_DIM
    xsa_last_n: int = XSA_LAST_N
    use_smear: bool = USE_SMEAR
    # Kept so checkpoints produced by earlier candidates remain loadable.
    use_value_residual: bool = False
    use_ortho_init: bool = USE_ORTHO_INIT
    value_embeds: int = 0
    ngram_tables: int = 0
    hostmem_heads: int = 0
    hostmem_rows: int = 0
    hostmem_dim: int = 0
    hostmem_prime: int = 0
    hostmem_spec: tuple = ()
    hostmem_case_heads: tuple = ()


def norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))


class Linear(nn.Linear):
    """Linear without bias that casts weight to input dtype (bf16 input, f32 weight)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.to(dtype=x.dtype), None)


def _mix_v(v: torch.Tensor, ve: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    lam = lam.to(v.dtype)
    return lam[0] * v + lam[1] * ve


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Verified compact half-split RoPE from the control
    do not expand it.

    `cos=[c,c]`, `sin=[s,-s]`, so one swap plus one FMA implements
    [x1*c+x2*s, x2*c-x1*s].
    """
    d = x.shape[-1] // 2
    swapped = torch.cat((x[..., d:], x[..., :d]), dim=-1)
    return x * cos + swapped * sin


class SmearGate(nn.Module):
    """Per-channel causal blend of current and previous token embeddings."""

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate.to(dtype=x.dtype))[None, None, :]
        x_prev = torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), dim=1)
        return (1.0 - g) * x + g * x_prev


class BigramHashEmbedding(nn.Module):
    """Learned hashed (previous,current)-token feature from the record stack."""

    def __init__(self, bigram_vocab_size: int, bigram_dim: int, model_dim: int):
        super().__init__()
        if bigram_vocab_size < 2:
            raise ValueError("bigram_vocab_size must be >= 2")
        self.bigram_vocab_size = bigram_vocab_size
        self.embed = nn.Embedding(bigram_vocab_size, bigram_dim)
        self.proj = Linear(bigram_dim, model_dim, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))

    def bigram_hash(self, token_ids: torch.Tensor) -> torch.Tensor:
        # Keep the exact integer hash used in the Parameter Golf record scripts.
        t = token_ids.to(torch.int32)
        mod = self.bigram_vocab_size - 1
        first = torch.full_like(t[..., :1], mod)
        pair = torch.bitwise_xor(36313 * t[..., 1:], 27191 * t[..., :-1]) % mod
        return torch.cat((first, pair), dim=-1).long()

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # Match the control: parameters stay fp32, but transformer GEMMs execute in
        # COMPUTE_DTYPE (bf16 on Neuron).  Without this cast the new projection would
        # accidentally become an fp32 matmul.
        h = self.embed(self.bigram_hash(token_ids)).to(COMPUTE_DTYPE)
        h = self.proj(h)
        return h * self.scale.to(dtype=h.dtype)


def exclusive_self_attention(y: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Algebraic XSA: remove each head's component parallel to its own value.

    Both tensors are [B,H,T,D] in this Trainium implementation, so full MHA is
    simpler than the GQA-aware reshape used by the CUDA record.  No parameters.

    Written as ((y . v) / (v . v)) v rather than the equivalent y - (y . vn) vn with
    vn = normalize(v).  The two are algebraically identical, but the normalize form
    materialises a full [B,H,T,D] bf16 tensor for vn and reads it twice
    this op is
    memory-bandwidth bound, so that costs real time -- 10.37 ms against 5.666 ms
    forward+backward at the training shape, 1.83x.  Reducing onto [B,H,T,1] instead is
    also slightly MORE accurate against a float64 reference on the output and both
    gradients, because it avoids the rounding of forming and re-reading vn.  Compiling
    either form is slower and was rejected on measurement.  F.normalize clamps the norm
    at 1e-12, so the squared norm is clamped at 1e-24 to preserve the same guard.
    """
    yv = (y * v).sum(dim=-1, keepdim=True)
    vv = (v * v).sum(dim=-1, keepdim=True).clamp_min(1e-24)
    return y - (yv / vv) * v


class _Relu2(torch.autograd.Function):
    """relu(h)^2 that saves r = relu(h) and returns grad 2*r*g.

    Bit-identical forward and gradients to `F.relu(h).square()`, but inside the compiled
    MLP island it measured 10.65 vs 11.40 ms fwd+bwd per layer on device: autograd's
    version saves h and recomputes the relu mask in the backward.
    """

    @staticmethod
    def forward(ctx, h):
        r = F.relu(h)
        ctx.save_for_backward(r)
        return r * r

    @staticmethod
    def backward(ctx, grad):
        (r,) = ctx.saved_tensors
        return 2 * r * grad


class MLP(nn.Module):
    compiled_forward = None
    use_fp8 = False
    compiled_residual = None

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.c_proj = Linear(3 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.compiled_forward is not None:
            return self.compiled_forward(x)
        return self.eager_forward(x)

    def eager_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.relu(self.c_fc(x)).square())

    def train_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Training-island body
        the scored eager path above is untouched."""
        return self.c_proj(_Relu2.apply(self.c_fc(x)))

    def train_residual(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        """`residual + MLP(x)` in one island: 10.60 vs 11.46 ms fwd+bwd per layer with the
        add left eager. It compiles, unlike the attention-side residual that ICEs."""
        return residual + self.train_forward(x)


class CausalSelfAttention(nn.Module):
    """Fused-QKV causal attention with optional deep XSA."""

    compiled_preamble = None
    use_nki_merge = False
    compiled_qkv = None
    use_fp8_qkv = False
    rope_tables = None
    compiled_proj = None

    def __init__(self, config: GPTConfig, layer_idx: int):
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        assert self.head_dim * self.n_head == config.n_embd
        self.use_xsa = config.xsa_last_n > 0 and layer_idx >= config.n_layer - config.xsa_last_n
        self.c_qkv = Linear(config.n_embd, config.n_embd * 3, bias=False)
        self.c_proj = Linear(config.n_embd, config.n_embd, bias=False)
        n_ve, n_layer = config.value_embeds, config.n_layer
        self.ve_index = None
        if n_ve > 0 and 2 * n_ve <= n_layer:
            if layer_idx < n_ve:
                self.ve_index = layer_idx
            elif layer_idx >= n_layer - n_ve:
                self.ve_index = layer_idx - (n_layer - n_ve)
        self.ve_lambdas = nn.Parameter(torch.tensor([0.5, 0.5])) if self.ve_index is not None else None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None):
        return self.eager_forward(x, cos, sin, ve)

    def eager_preamble(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None):
        """Everything between the residual stream and sdpa: QKV GEMM, QK-norm, RoPE, layout.

        Split out so it can be compiled WITHOUT compiling sdpa. The whole-attention island
        is 9x slower than eager off its tuned 512/4-head shape and is disabled for that
        reason, but `F.sdpa` itself is good -- it already lowers to a flash kernel. This
        boundary keeps that kernel untouched while handing the backend the part that is
        pure dispatch and layout: a [B*T,1024]@[1024,3072] GEMM, a reshape, an RMSNorm over
        [B,T,2H,D], the RoPE swap-and-FMA, a transpose and a split. At ~95 us per device
        execution that is a lot of launches around one GEMM.
        """
        b, t, c = x.shape
        qkv = self.c_qkv(x)
        qk = qkv[..., : 2 * c].view(b, t, 2 * self.n_head, self.head_dim)
        qk = norm(apply_rotary_emb(qk, cos, sin)).transpose(1, 2)
        q, k = qk.split(self.n_head, dim=1)
        v = qkv[..., 2 * c :]
        if ve is not None:
            v = _mix_v(v, ve, self.ve_lambdas)
        v = v.reshape(b, t, self.n_head, self.head_dim).transpose(1, 2)
        return q, k, v

    def eager_forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None):
        # `b, t, c` are still needed by the out-projection reshape below.
        b, t, c = x.shape
        if (self.use_nki_merge and x.device.type == "neuron" and self.use_fp8_qkv and QKV_ROPE_FUSED
                and self.rope_tables is not None and self.rope_tables[0].shape[0] == t):
            cos2d, sin2d = self.rope_tables
            qkv_fn = _Fp8QkvRopePM if ATTN_PM else _Fp8QkvRope
            q, k, v = qkv_fn.apply(x.reshape(b * t, c), self.c_qkv.weight,
                                   None if ve is None else ve.reshape(b * t, c), self.ve_lambdas,
                                   cos2d, sin2d)
            attn_scale = QK_SOFTMAX_GAIN / math.sqrt(self.head_dim)
            if ATTN_PM:
                y = _FastAttentionPM.apply(q, k, v, attn_scale)
                if PROJ8_PM:
                    return _Proj8PM.apply(y, v if self.use_xsa else None, self.c_proj.weight)
                if PROJ_FUSED and not self.use_xsa:
                    return _ProjPM.apply(y, self.c_proj.weight).view(b, t, c)
                y = _XsaMergePM.apply(y, v) if self.use_xsa else _MergePM.apply(y)
                if self.compiled_proj is not None:
                    return self.compiled_proj(y, self.c_proj.weight)
                return self.c_proj(y)
        elif self.use_nki_merge and x.device.type == "neuron":
            if self.use_fp8_qkv and ve is not None:
                qkv = _Fp8QkvVe.apply(x.reshape(b * t, c), self.c_qkv.weight, ve.reshape(b * t, c), self.ve_lambdas)
            elif self.use_fp8_qkv:
                qkv = _Fp8Linear.apply(x.reshape(b * t, c), self.c_qkv.weight)
            else:
                qkv = self.compiled_qkv(x, self.c_qkv.weight).view(b * t, 3 * c)
            if ve is not None and not self.use_fp8_qkv:
                qkv = torch.cat((qkv[:, : 2 * c], _mix_v(qkv[:, 2 * c :], ve.reshape(b * t, c), self.ve_lambdas)), dim=1)
            if self.rope_tables is not None and self.rope_tables[0].shape[0] == t:
                cos2d, sin2d = self.rope_tables
            else:
                cos2d, sin2d = cos[0, :, 0, :].contiguous(), sin[0, :, 0, :].contiguous()
            q, k, v = _QkvRopeNorm.apply(qkv, cos2d, sin2d)
        else:
            preamble = self.compiled_preamble or self.eager_preamble
            q, k, v = preamble(x, cos, sin, ve)

        attn_scale = QK_SOFTMAX_GAIN / math.sqrt(self.head_dim)
        if self.use_nki_merge and x.device.type == "neuron":
            # Training path: custom NKI attention (scored eval keeps eager sdpa below).
            y = _FastAttention.apply(q, k, v, attn_scale)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=attn_scale)
        if self.use_nki_merge and y.device.type == "neuron":
            y = _XsaMerge.apply(y, v) if self.use_xsa else _Merge.apply(y)
            if self.compiled_proj is not None:
                # Same `_qkv_gemm` island as QKV: 2.27 vs 2.56 ms fwd+bwd per layer eager.
                return self.compiled_proj(y, self.c_proj.weight)
            return self.c_proj(y)
        if self.use_xsa:
            y = exclusive_self_attention(y, v)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.c_proj(y)


# -----------------------------------------------------------------------------
# NKI residual-glue kernels (training only)
#
# The eager residual glue -- `s0*x + s1*x0`, the two RMSNorms and the residual adds -- is
# memory-bound and torch.compile ICEs on any helper that returns the residual. These
# kernels fuse each norm with the add that feeds it, forward and backward, reading every
# input once. Launched as kernel[2] to use both physical cores of an LNC=2 rank.
# Inlined so train.py stays one self-contained file; unavailable off-device.
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    _NKI_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the Neuron toolchain
    _NKI_AVAILABLE = False

if _NKI_AVAILABLE:

    RMS_EPS = 1.1920928955078125e-07  # torch.finfo(torch.float32).eps, F.rms_norm default
    P_TILE = 128

    # Slots (rows per partition) per chunk. One chunk = one DMA per tensor of
    # [128, K*D]; K*D*2 bytes contiguous per partition. Sized to keep one
    # iteration's SBUF footprint <= ~56 KB/partition so the allocator can keep
    # 2-3 iterations in flight within the 192 KB/partition SBUF.
    # Footprints below are at width 1024; at 1536 they grow 1.5x, so 42 halves the K values that
    # would otherwise exceed ~56 KB/iteration (same per-row arithmetic, smaller DMA chunks).
    K_MIX_FWD = 2        # 48 KB/iter at K=4, width 1024
    K_MIX_FWD_SKIP = 2   # 36 KB/iter
    K_ADD_FWD = 4        # 32 KB/iter
    K_ADD_BWD = 2        # 64 KB/iter at K=4, width 1024
    K_MIX_BWD = 1        # 52 KB/iter at K=2, width 1024

    # dtype of the dh*r product feeding the row dot. bf16 would use the 2x VectorE mode, but
    # measured in sim it moves coef by up to ~5% on rows where sum(dh*r) nearly cancels, which
    # breaks the per-element 1-bf16-step contract on near-zero g. Keep fp32 (bit-faithful to v1).
    _PROD_DTYPE = nl.float32

    # DMA queues (hardware DGE). Loads alternate SP/ACT, stores go on SP.
    _LOAD_ENGINES = (nisa.engine.sync, nisa.engine.scalar)
    _STORE_ENGINE = nisa.engine.sync


    # ----------------------------------------------------------------------------
    # helpers (not jitted)
    # ----------------------------------------------------------------------------
    def kernel_assert(cond, msg):
        """Trace-time validation with a structured message."""
        # NKI rejects `raise` inside kernels; `assert` is the supported fatal check.
        assert cond, f"[NCC_INKI016] Kernel validation exception: {msg}"


    def div_ceil(n, d):
        return (n + d - 1) // d


    def _program_block():
        """Return (prog_id, num_progs) for the optional 1-D SPMD grid."""
        if nl.program_ndim() != 0:
            return nl.program_id(axis=0), nl.num_programs(axes=0)
        return 0, 1


    def _block_layout(N):
        """This program's rows: [base_row, base_row + 128*T), T slots per partition."""
        prog_id, num_progs = _program_block()
        num_tiles = N // P_TILE
        per_prog = div_ceil(num_tiles, num_progs)
        first_tile = prog_id * per_prog
        # Even split (the N=32768 case): T does not depend on prog_id, so all SBUF shapes are
        # program-invariant. Uneven split falls back to v1's min() (v1 used this on device).
        T = per_prog if num_tiles % num_progs == 0 else min(per_prog, num_tiles - first_tile)
        return first_tile * P_TILE, T, prog_id, num_progs


    def _chunks(T, K):
        """Static chunk plan: (n_full, K, tail) with tail = T % K (may be 0)."""
        Kc = min(K, T)
        return T // Kc, Kc, T % Kc


    def _rows(hbm, base_row, T, slot0, kk, D):
        """HBM view [128, kk*D]: partition p <- rows base_row + p*T + slot0 .. +kk (contiguous)."""
        return hbm.ap(pattern=[[T * D, P_TILE], [1, kk * D]], offset=(base_row + slot0) * D)


    def _col(hbm, base_row, T):
        """HBM [N, 1] view [128, T]: partition p <- rows base_row + p*T .. +T."""
        return hbm.ap(pattern=[[T, P_TILE], [1, T]], offset=base_row)


    def _load(dst, src, which):
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge,
                      engine=_LOAD_ENGINES[which % 2])


    def _store(dst, src):
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=_STORE_ENGINE)


    def _load_scalars(s_hbm):
        """Broadcast fp32 s[0:2] from HBM into a [128, 2] SBUF tile (partition stride 0)."""
        s_sb = nl.ndarray((P_TILE, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=s_sb, src=s_hbm.ap(pattern=[[0, P_TILE], [1, 2]], offset=0))
        return s_sb


    def _eps_tile():
        eps_sb = nl.ndarray((P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=RMS_EPS)
        return eps_sb


    def _check_2d(name, t, N, D):
        kernel_assert(len(t.shape) == 2 and t.shape[0] == N and t.shape[1] == D,
                      f"{name} must be [{N}, {D}], got {tuple(t.shape)}")


    def _norm_chunk(r_sb, h_sb, slot0, kk, D, sumsq_all, rstd_all, eps_sb):
        """Per chunk: sumsq per row (ScalarE), rstd (one [128,kk] rsqrt), h = bf16(r*rstd) (VectorE 4x)."""
        for s in range(kk):
            # ScalarE square + row sum; the squared values are junk written into h (overwritten below)
            nisa.activation_reduce(dst=h_sb[0:P_TILE, s * D:(s + 1) * D], op=nl.square,
                                   data=r_sb[0:P_TILE, s * D:(s + 1) * D],
                                   reduce_op=nl.add, reduce_res=sumsq_all[0:P_TILE, nl.ds(slot0 + s, 1)])
        nisa.activation(dst=rstd_all[0:P_TILE, nl.ds(slot0, kk)], op=nl.rsqrt,
                        data=sumsq_all[0:P_TILE, nl.ds(slot0, kk)], scale=1.0 / D, bias=eps_sb)
        for s in range(kk):
            nisa.tensor_scalar(dst=h_sb[0:P_TILE, s * D:(s + 1) * D],
                               data=r_sb[0:P_TILE, s * D:(s + 1) * D],
                               op0=nl.multiply, operand0=rstd_all[0:P_TILE, nl.ds(slot0 + s, 1)])


    def _norm_bwd_chunk(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all, g_dtype):
        """g = rstd*dh + (r*coef + dr_in), coef = (sum_d dh*r) * rstd^3 * (-1/D), for one chunk.

        Same fp32 operation order as v1 (tmp = r*coef + dr
        g = dh*rstd + tmp). The only
        numeric difference vs v1 is the engine doing the 1024-term row sum (ScalarE here,
        VectorE in v1), i.e. fp32 summation order.
        VectorE: 1 TT (prod) + 2 small [128,kk] ops (coef) + kk STT + 1 TT.  ScalarE: 2*kk activations.
        Returns (g, scratch): g has g_dtype (fp32 g is written in place over `a`)
        scratch is the
        dead fp32 [128, kk*D] prod/w buffer, reusable by the caller.
        """
        F = kk * D
        prod = nl.ndarray((P_TILE, F), dtype=_PROD_DTYPE, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=dh_sb, data2=r_sb, op=nl.multiply)
        for s in range(kk):
            cs = slice(s * D, (s + 1) * D)
            # ScalarE: dot_s = sum_d prod  (junk elementwise output written in place)
            nisa.activation_reduce(dst=prod[0:P_TILE, cs], op=nl.copy, data=prod[0:P_TILE, cs],
                                   reduce_op=nl.add, reduce_res=dot_all[0:P_TILE, nl.ds(slot0 + s, 1)])
        # VectorE [128, kk]: coef = (dot * rstd^3) * (-1/D)   (in place over dot)
        nisa.tensor_tensor(dst=dot_all[0:P_TILE, nl.ds(slot0, kk)], data1=dot_all[0:P_TILE, nl.ds(slot0, kk)],
                           data2=rstd3_all[0:P_TILE, nl.ds(slot0, kk)], op=nl.multiply)
        nisa.tensor_scalar(dst=dot_all[0:P_TILE, nl.ds(slot0, kk)], data=dot_all[0:P_TILE, nl.ds(slot0, kk)],
                           op0=nl.multiply, operand0=-1.0 / D)
        a = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        w = prod  # prod slot s is dead once its row sum is taken; reuse it for w
        for s in range(kk):
            cs = slice(s * D, (s + 1) * D)
            # ScalarE: a = dh*rstd (fp32)
            nisa.activation(dst=a[0:P_TILE, cs], op=nl.copy, data=dh_sb[0:P_TILE, cs],
                            scale=rstd_all[0:P_TILE, nl.ds(slot0 + s, 1)])
            # VectorE: w = r*coef + dr (fp32)
            nisa.scalar_tensor_tensor(dst=w[0:P_TILE, cs], data=r_sb[0:P_TILE, cs], op0=nl.multiply,
                                      operand0=dot_all[0:P_TILE, nl.ds(slot0 + s, 1)],
                                      op1=nl.add, operand1=dr_sb[0:P_TILE, cs])
        # VectorE: g = a + w (single rounding to g dtype)
        if g_dtype == nl.float32:
            g_sb = a
        else:
            g_sb = nl.ndarray((P_TILE, F), dtype=g_dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=g_sb, data1=a, data2=w, op=nl.add)
        return g_sb, w


    def _rstd_bwd_setup(rstd, base_row, T, D):
        """Load this program's rstd as [128, T] (one DMA) and precompute rstd^3 = (rstd*rstd)*rstd (v1 order)."""
        rstd_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        _load(rstd_all, _col(rstd, base_row, T), 0)
        rstd3_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=rstd3_all, data1=rstd_all, data2=rstd_all, op=nl.multiply)
        nisa.tensor_tensor(dst=rstd3_all, data1=rstd3_all, data2=rstd_all, op=nl.multiply)
        dot_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        return rstd_all, rstd3_all, dot_all


    # ----------------------------------------------------------------------------
    # 1. mix_norm_fwd
    # ----------------------------------------------------------------------------
    def _mix_fwd_chunk(x, x0, skip, has_skip, r_out, h_out, s_sb, eps_sb,
                       base_row, T, slot0, kk, D, sumsq_all, rstd_all):
        F = kk * D
        x_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        _load(x_sb, _rows(x, base_row, T, slot0, kk, D), 0)
        x0_sb = nl.ndarray((P_TILE, F), dtype=x0.dtype, buffer=nl.sbuf)
        _load(x0_sb, _rows(x0, base_row, T, slot0, kk, D), 1)
        if has_skip:
            skip_sb = nl.ndarray((P_TILE, F), dtype=skip.dtype, buffer=nl.sbuf)
            _load(skip_sb, _rows(skip, base_row, T, slot0, kk, D), 0)
            t_sb = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t_sb, data1=x_sb, data2=skip_sb, op=nl.add)
        else:
            t_sb = x_sb

        # ScalarE: x0s = s1 * x0 (fp32);  VectorE: r = bf16(t*s0 + x0s)   [identical to v1]
        x0s = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=x0s, op=nl.copy, data=x0_sb, scale=s_sb[0:P_TILE, 1:2])
        r_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=r_sb, data=t_sb, op0=nl.multiply, operand0=s_sb[0:P_TILE, 0:1],
                                  op1=nl.add, operand1=x0s)
        _store(_rows(r_out, base_row, T, slot0, kk, D), r_sb)

        h_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        _norm_chunk(r_sb, h_sb, slot0, kk, D, sumsq_all, rstd_all, eps_sb)
        _store(_rows(h_out, base_row, T, slot0, kk, D), h_sb)


    @nki.jit
    def mix_norm_fwd(x, x0, skip, s):
        """r = bf16(s0*(x [+ skip]) + s1*x0); h = bf16(r*rstd); rstd from rounded r.

        Args:
            x: bf16 [N, D]. x0: bf16 [N, D]. skip: bf16 [N, D] or None. s: fp32 [2] (s0, s1).

        Returns:
            r: bf16 [N, D]; h: bf16 [N, D]; rstd: fp32 [N, 1].
        """
        N, D = x.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        _check_2d("x0", x0, N, D)
        has_skip = skip != None  # noqa: E711  (NKI requires ==/!= for None checks)
        if has_skip:
            _check_2d("skip", skip, N, D)

        r_out = nl.ndarray((N, D), dtype=x.dtype, buffer=nl.shared_hbm)
        h_out = nl.ndarray((N, D), dtype=x.dtype, buffer=nl.shared_hbm)
        rstd_out = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        base_row, T, _, _ = _block_layout(N)
        kernel_assert(T > 0, "each SPMD program needs at least one 128-row tile")
        s_sb = _load_scalars(s)
        eps_sb = _eps_tile()
        sumsq_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        rstd_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)

        n_full, K, tail = _chunks(T, K_MIX_FWD_SKIP if has_skip else K_MIX_FWD)
        for chunk_idx in nl.affine_range(n_full):
            _mix_fwd_chunk(x, x0, skip, has_skip, r_out, h_out, s_sb, eps_sb,
                           base_row, T, chunk_idx * K, K, D, sumsq_all, rstd_all)
        if tail > 0:
            _mix_fwd_chunk(x, x0, skip, has_skip, r_out, h_out, s_sb, eps_sb,
                           base_row, T, n_full * K, tail, D, sumsq_all, rstd_all)

        _store(_col(rstd_out, base_row, T), rstd_all)
        return r_out, h_out, rstd_out


    # ----------------------------------------------------------------------------
    # 2. mix_norm_bwd
    # ----------------------------------------------------------------------------
    def _mix_bwd_chunk(dh, dr_in, r, t, x0, dt_out, dx0_out, s_sb, base_row, T, slot0, kk, D,
                       rstd_all, rstd3_all, dot_all, part_t, part_x0, part_col):
        F = kk * D
        dh_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        _load(dh_sb, _rows(dh, base_row, T, slot0, kk, D), 0)
        r_sb = nl.ndarray((P_TILE, F), dtype=r.dtype, buffer=nl.sbuf)
        _load(r_sb, _rows(r, base_row, T, slot0, kk, D), 1)
        dr_sb = nl.ndarray((P_TILE, F), dtype=dr_in.dtype, buffer=nl.sbuf)
        _load(dr_sb, _rows(dr_in, base_row, T, slot0, kk, D), 0)
        t_sb = nl.ndarray((P_TILE, F), dtype=t.dtype, buffer=nl.sbuf)
        _load(t_sb, _rows(t, base_row, T, slot0, kk, D), 1)
        x0_sb = nl.ndarray((P_TILE, F), dtype=x0.dtype, buffer=nl.sbuf)
        _load(x0_sb, _rows(x0, base_row, T, slot0, kk, D), 0)

        g_sb, scratch = _norm_bwd_chunk(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all,
                                        nl.float32)

        # ScalarE: dt = bf16(s0*g), dx0 = bf16(s1*g)   (chunk-wide, one instruction each)
        dt_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        nisa.activation(dst=dt_sb, op=nl.copy, data=g_sb, scale=s_sb[0:P_TILE, 0:1])
        _store(_rows(dt_out, base_row, T, slot0, kk, D), dt_sb)
        dx0_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        nisa.activation(dst=dx0_sb, op=nl.copy, data=g_sb, scale=s_sb[0:P_TILE, 1:2])
        _store(_rows(dx0_out, base_row, T, slot0, kk, D), dx0_sb)

        # ds partials: VectorE fp32 products, ScalarE per-partition sums over the whole chunk
        gt = scratch  # fp32 [128, F], dead after g
        nisa.tensor_tensor(dst=gt, data1=g_sb, data2=t_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gt, op=nl.copy, data=gt, reduce_op=nl.add,
                               reduce_res=part_t[0:P_TILE, nl.ds(part_col, 1)])
        gx0 = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gx0, data1=g_sb, data2=x0_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gx0, op=nl.copy, data=gx0, reduce_op=nl.add,
                               reduce_res=part_x0[0:P_TILE, nl.ds(part_col, 1)])


    @nki.jit
    def mix_norm_bwd(dh, dr_in, r, rstd, t, x0, s):
        """Backward of mix_norm_fwd.

        g = rstd*(dh - rhat*mean(dh*rhat)) + dr_in  (fp32, never rounded)
        dt = bf16(s0*g); dx0 = bf16(s1*g); ds = [sum(g*t), sum(g*x0)] over all N, D.

        Args:
            dh, dr_in, r, t, x0: bf16 [N, D]. t = x (+ skip) as used in forward.
            rstd: fp32 [N, 1] from forward. s: fp32 [2].

        Returns:
            dt: bf16 [N, D]; dx0: bf16 [N, D]; ds: fp32 [2] (full reduction; with
            kernel[2] the programs exchange partials via sendrecv and both write the total).
        """
        N, D = dh.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        _check_2d("dr_in", dr_in, N, D)
        _check_2d("r", r, N, D)
        _check_2d("t", t, N, D)
        _check_2d("x0", x0, N, D)
        kernel_assert(tuple(rstd.shape) == (N, 1), f"rstd must be [{N}, 1]")

        dt_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        dx0_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        ds_out = nl.ndarray((2,), dtype=nl.float32, buffer=nl.shared_hbm)

        base_row, T, prog_id, num_progs = _block_layout(N)
        kernel_assert(T > 0, "each SPMD program needs at least one 128-row tile")
        s_sb = _load_scalars(s)
        rstd_all, rstd3_all, dot_all = _rstd_bwd_setup(rstd, base_row, T, D)

        n_full, K, tail = _chunks(T, K_MIX_BWD)
        n_parts = n_full + (1 if tail > 0 else 0)
        part_t = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)
        part_x0 = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)

        for chunk_idx in nl.affine_range(n_full):
            _mix_bwd_chunk(dh, dr_in, r, t, x0, dt_out, dx0_out, s_sb, base_row, T, chunk_idx * K, K, D,
                           rstd_all, rstd3_all, dot_all, part_t, part_x0, chunk_idx)
        if tail > 0:
            _mix_bwd_chunk(dh, dr_in, r, t, x0, dt_out, dx0_out, s_sb, base_row, T, n_full * K, tail, D,
                           rstd_all, rstd3_all, dot_all, part_t, part_x0, n_full)

        # per-partition totals -> [128, 2] -> cross-partition [1, 2]
        acc = nl.ndarray((P_TILE, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 0:1], op=nl.add, data=part_t, axis=1, keepdims=True)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 1:2], op=nl.add, data=part_x0, axis=1, keepdims=True)
        total = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_partition_reduce(dst=total, op=nl.add, data=acc)
        if num_progs > 1:
            # LNC=2: exchange the per-core totals (same pattern as nkilib foreach_norm; device-verified in v1)
            remote = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.sendrecv(src=total, dst=remote, pipe_id=0,
                          send_to_rank=(1 - prog_id), recv_from_rank=(1 - prog_id))
            nisa.tensor_tensor(dst=total, data1=total, data2=remote, op=nl.add)
        nisa.dma_copy(dst=ds_out.ap(pattern=[[2, 1], [1, 2]], offset=0), src=total)

        return dt_out, dx0_out, ds_out


    # ----------------------------------------------------------------------------
    # 3. add_norm_fwd
    # ----------------------------------------------------------------------------
    def _add_fwd_chunk(r, a, r2_out, h2_out, eps_sb, base_row, T, slot0, kk, D, sumsq_all, rstd_all):
        F = kk * D
        r_sb = nl.ndarray((P_TILE, F), dtype=r.dtype, buffer=nl.sbuf)
        _load(r_sb, _rows(r, base_row, T, slot0, kk, D), 0)
        a_sb = nl.ndarray((P_TILE, F), dtype=a.dtype, buffer=nl.sbuf)
        _load(a_sb, _rows(a, base_row, T, slot0, kk, D), 1)
        # VectorE: r2 = bf16(r + a); all-bf16 tensor_tensor -> 2x perf mode, identical rounding to v1
        r2_sb = nl.ndarray((P_TILE, F), dtype=r.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=r2_sb, data1=r_sb, data2=a_sb, op=nl.add)
        _store(_rows(r2_out, base_row, T, slot0, kk, D), r2_sb)
        h2_sb = nl.ndarray((P_TILE, F), dtype=r.dtype, buffer=nl.sbuf)
        _norm_chunk(r2_sb, h2_sb, slot0, kk, D, sumsq_all, rstd_all, eps_sb)
        _store(_rows(h2_out, base_row, T, slot0, kk, D), h2_sb)


    @nki.jit
    def add_norm_fwd(r, a):
        """r2 = bf16(r + a); h2 = bf16(r2*rstd); rstd from rounded r2.

        Args:
            r, a: bf16 [N, D].

        Returns:
            r2: bf16 [N, D]; h2: bf16 [N, D]; rstd: fp32 [N, 1].
        """
        N, D = r.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        _check_2d("a", a, N, D)

        r2_out = nl.ndarray((N, D), dtype=r.dtype, buffer=nl.shared_hbm)
        h2_out = nl.ndarray((N, D), dtype=r.dtype, buffer=nl.shared_hbm)
        rstd_out = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        base_row, T, _, _ = _block_layout(N)
        kernel_assert(T > 0, "each SPMD program needs at least one 128-row tile")
        eps_sb = _eps_tile()
        sumsq_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        rstd_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)

        n_full, K, tail = _chunks(T, K_ADD_FWD)
        for chunk_idx in nl.affine_range(n_full):
            _add_fwd_chunk(r, a, r2_out, h2_out, eps_sb, base_row, T, chunk_idx * K, K, D,
                           sumsq_all, rstd_all)
        if tail > 0:
            _add_fwd_chunk(r, a, r2_out, h2_out, eps_sb, base_row, T, n_full * K, tail, D,
                           sumsq_all, rstd_all)

        _store(_col(rstd_out, base_row, T), rstd_all)
        return r2_out, h2_out, rstd_out


    # ----------------------------------------------------------------------------
    # 4. add_norm_bwd
    # ----------------------------------------------------------------------------
    def _add_bwd_chunk(dh2, dr2_in, r2, g_out, base_row, T, slot0, kk, D, rstd_all, rstd3_all, dot_all):
        F = kk * D
        dh_sb = nl.ndarray((P_TILE, F), dtype=dh2.dtype, buffer=nl.sbuf)
        _load(dh_sb, _rows(dh2, base_row, T, slot0, kk, D), 0)
        r_sb = nl.ndarray((P_TILE, F), dtype=r2.dtype, buffer=nl.sbuf)
        _load(r_sb, _rows(r2, base_row, T, slot0, kk, D), 1)
        dr_sb = nl.ndarray((P_TILE, F), dtype=dr2_in.dtype, buffer=nl.sbuf)
        _load(dr_sb, _rows(dr2_in, base_row, T, slot0, kk, D), 0)
        g_sb, _ = _norm_bwd_chunk(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all, dh2.dtype)
        _store(_rows(g_out, base_row, T, slot0, kk, D), g_sb)


    @nki.jit
    def add_norm_bwd(dh2, dr2_in, r2, rstd):
        """g = bf16(rstd*(dh2 - rhat*mean(dh2*rhat)) + dr2_in), rhat = r2*rstd.

        Args:
            dh2, dr2_in, r2: bf16 [N, D]
            rstd: fp32 [N, 1].

        Returns:
            g: bf16 [N, D] (gradient for both r and a).
        """
        N, D = dh2.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        _check_2d("dr2_in", dr2_in, N, D)
        _check_2d("r2", r2, N, D)
        kernel_assert(tuple(rstd.shape) == (N, 1), f"rstd must be [{N}, 1]")

        g_out = nl.ndarray((N, D), dtype=dh2.dtype, buffer=nl.shared_hbm)
        base_row, T, _, _ = _block_layout(N)
        kernel_assert(T > 0, "each SPMD program needs at least one 128-row tile")
        rstd_all, rstd3_all, dot_all = _rstd_bwd_setup(rstd, base_row, T, D)

        n_full, K, tail = _chunks(T, K_ADD_BWD)
        for chunk_idx in nl.affine_range(n_full):
            _add_bwd_chunk(dh2, dr2_in, r2, g_out, base_row, T, chunk_idx * K, K, D,
                           rstd_all, rstd3_all, dot_all)
        if tail > 0:
            _add_bwd_chunk(dh2, dr2_in, r2, g_out, base_row, T, n_full * K, tail, D,
                           rstd_all, rstd3_all, dot_all)
        return g_out


# RMSNorm backward v3 for the residual glue (training only). See NORM_BWD_V3.
if _NKI_AVAILABLE:

    def _norm_bwd_chunk3(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all, g_dtype):
        """g = dh*rstd + (r*coef + dr), coef = (sum_d dh*r) * rstd^3 * (-1/D): the v2 math, with the final
        scale-and-add as one VectorE scalar_tensor_tensor per slot (ScalarE does only the row sums)."""
        F = kk * D
        prod = nl.ndarray((P_TILE, F), dtype=_PROD_DTYPE, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=dh_sb, data2=r_sb, op=nl.multiply)
        for s in range(kk):
            cs = slice(s * D, (s + 1) * D)
            nisa.activation_reduce(dst=prod[0:P_TILE, cs], op=nl.copy, data=prod[0:P_TILE, cs],
                                   reduce_op=nl.add, reduce_res=dot_all[0:P_TILE, nl.ds(slot0 + s, 1)])
        nisa.tensor_tensor(dst=dot_all[0:P_TILE, nl.ds(slot0, kk)], data1=dot_all[0:P_TILE, nl.ds(slot0, kk)],
                           data2=rstd3_all[0:P_TILE, nl.ds(slot0, kk)], op=nl.multiply)
        nisa.tensor_scalar(dst=dot_all[0:P_TILE, nl.ds(slot0, kk)], data=dot_all[0:P_TILE, nl.ds(slot0, kk)],
                           op0=nl.multiply, operand0=-1.0 / D)
        w = prod
        g_sb = nl.ndarray((P_TILE, F), dtype=g_dtype, buffer=nl.sbuf)
        for s in range(kk):
            cs = slice(s * D, (s + 1) * D)
            nisa.scalar_tensor_tensor(dst=w[0:P_TILE, cs], data=r_sb[0:P_TILE, cs], op0=nl.multiply,
                                      operand0=dot_all[0:P_TILE, nl.ds(slot0 + s, 1)],
                                      op1=nl.add, operand1=dr_sb[0:P_TILE, cs])
            nisa.scalar_tensor_tensor(dst=g_sb[0:P_TILE, cs], data=dh_sb[0:P_TILE, cs], op0=nl.multiply,
                                      operand0=rstd_all[0:P_TILE, nl.ds(slot0 + s, 1)],
                                      op1=nl.add, operand1=w[0:P_TILE, cs])
        return g_sb, w


    def _mix_bwd_chunk3(dh, dr_in, r, x, skip, has_skip, x0, dt_out, dx0_out, s_sb, base_row, T, slot0, kk, D,
                        rstd_all, rstd3_all, dot_all, part_t, part_x0, part_col):
        F = kk * D
        dh_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        _load(dh_sb, _rows(dh, base_row, T, slot0, kk, D), 0)
        r_sb = nl.ndarray((P_TILE, F), dtype=r.dtype, buffer=nl.sbuf)
        _load(r_sb, _rows(r, base_row, T, slot0, kk, D), 1)
        dr_sb = nl.ndarray((P_TILE, F), dtype=dr_in.dtype, buffer=nl.sbuf)
        _load(dr_sb, _rows(dr_in, base_row, T, slot0, kk, D), 0)
        t_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        _load(t_sb, _rows(x, base_row, T, slot0, kk, D), 1)
        if has_skip:
            sk_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
            _load(sk_sb, _rows(skip, base_row, T, slot0, kk, D), 0)
            # t = bf16(x + skip): the eager backward's rounding, now on chip (GpSimd is otherwise idle)
            nisa.tensor_tensor(dst=t_sb, data1=t_sb, data2=sk_sb, op=nl.add)
        x0_sb = nl.ndarray((P_TILE, F), dtype=x0.dtype, buffer=nl.sbuf)
        _load(x0_sb, _rows(x0, base_row, T, slot0, kk, D), 1)

        g_sb, scratch = _norm_bwd_chunk3(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all, nl.float32)

        dt_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        nisa.activation(dst=dt_sb, op=nl.copy, data=g_sb, scale=s_sb[0:P_TILE, 0:1])
        _store(_rows(dt_out, base_row, T, slot0, kk, D), dt_sb)
        dx0_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        nisa.activation(dst=dx0_sb, op=nl.copy, data=g_sb, scale=s_sb[0:P_TILE, 1:2])
        _store(_rows(dx0_out, base_row, T, slot0, kk, D), dx0_sb)

        # ds partials in fp32 from the unrounded g, exactly as mix_norm_bwd (a bf16 shortcut here flips the
        # sign of cancelling block-scale gradients, which Adam then follows)
        gt = scratch
        nisa.tensor_tensor(dst=gt, data1=g_sb, data2=t_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gt, op=nl.copy, data=gt, reduce_op=nl.add,
                               reduce_res=part_t[0:P_TILE, nl.ds(part_col, 1)])
        gx0 = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gx0, data1=g_sb, data2=x0_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gx0, op=nl.copy, data=gx0, reduce_op=nl.add,
                               reduce_res=part_x0[0:P_TILE, nl.ds(part_col, 1)])


    @nki.jit
    def mix_norm_bwd3(dh, dr_in, r, rstd, x, skip, x0, s):
        """mix_norm_bwd with t = x (+ skip) formed on chip; ds partials from dt (then divided by s0)."""
        N, D = dh.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        has_skip = skip != None  # noqa: E711
        dt_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        dx0_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        ds_out = nl.ndarray((2,), dtype=nl.float32, buffer=nl.shared_hbm)
        base_row, T, prog_id, num_progs = _block_layout(N)
        s_sb = _load_scalars(s)
        rstd_all, rstd3_all, dot_all = _rstd_bwd_setup(rstd, base_row, T, D)
        n_full, K, tail = _chunks(T, K_MIX_BWD)
        n_parts = n_full + (1 if tail > 0 else 0)
        part_t = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)
        part_x0 = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)
        for chunk_idx in nl.affine_range(n_full):
            _mix_bwd_chunk3(dh, dr_in, r, x, skip, has_skip, x0, dt_out, dx0_out, s_sb, base_row, T, chunk_idx * K, K, D,
                            rstd_all, rstd3_all, dot_all, part_t, part_x0, chunk_idx)
        if tail > 0:
            _mix_bwd_chunk3(dh, dr_in, r, x, skip, has_skip, x0, dt_out, dx0_out, s_sb, base_row, T, n_full * K, tail, D,
                            rstd_all, rstd3_all, dot_all, part_t, part_x0, n_full)
        acc = nl.ndarray((P_TILE, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 0:1], op=nl.add, data=part_t, axis=1, keepdims=True)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 1:2], op=nl.add, data=part_x0, axis=1, keepdims=True)
        total = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_partition_reduce(dst=total, op=nl.add, data=acc)
        if num_progs > 1:
            remote = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.sendrecv(src=total, dst=remote, pipe_id=0,
                          send_to_rank=(1 - prog_id), recv_from_rank=(1 - prog_id))
            nisa.tensor_tensor(dst=total, data1=total, data2=remote, op=nl.add)
        nisa.dma_copy(dst=ds_out.ap(pattern=[[2, 1], [1, 2]], offset=0), src=total)
        return dt_out, dx0_out, ds_out


    def _mix_bwd_chunk4(dh, dr_in, r, x, skip, has_skip, x0, dt_out, dx0_out, s_sb, base_row, T, slot0, kk, D,
                        rstd_all, rstd3_all, dot_all, part_t, part_x0, part_col, acc_dt, acc_x0, combine, s01):
        F = kk * D
        dh_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        _load(dh_sb, _rows(dh, base_row, T, slot0, kk, D), 0)
        r_sb = nl.ndarray((P_TILE, F), dtype=r.dtype, buffer=nl.sbuf)
        _load(r_sb, _rows(r, base_row, T, slot0, kk, D), 1)
        dr_sb = nl.ndarray((P_TILE, F), dtype=dr_in.dtype, buffer=nl.sbuf)
        _load(dr_sb, _rows(dr_in, base_row, T, slot0, kk, D), 0)
        t_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        _load(t_sb, _rows(x, base_row, T, slot0, kk, D), 1)
        if has_skip:
            sk_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
            _load(sk_sb, _rows(skip, base_row, T, slot0, kk, D), 0)
            # t = bf16(x + skip): the eager backward's rounding, now on chip (GpSimd is otherwise idle)
            nisa.tensor_tensor(dst=t_sb, data1=t_sb, data2=sk_sb, op=nl.add)
        x0_sb = nl.ndarray((P_TILE, F), dtype=x0.dtype, buffer=nl.sbuf)
        _load(x0_sb, _rows(x0, base_row, T, slot0, kk, D), 1)

        g_sb, scratch = _norm_bwd_chunk3(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all, nl.float32)

        # #8: pending gradients of the same tensors from later layers are added here in fp32,
        # before the single bf16 rounding, instead of by separate autograd adds.
        if not combine:
            dt_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
            if acc_dt is not None:
                adt = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
                _load(adt, _rows(acc_dt, base_row, T, slot0, kk, D), 0)
                nisa.scalar_tensor_tensor(dst=dt_sb, data=g_sb, op0=nl.multiply, operand0=s_sb[0:P_TILE, 0:1],
                                          op1=nl.add, operand1=adt)
            else:
                nisa.activation(dst=dt_sb, op=nl.copy, data=g_sb, scale=s_sb[0:P_TILE, 0:1])
            _store(_rows(dt_out, base_row, T, slot0, kk, D), dt_sb)
        # combine (x is x0, the first block): d(x0) = (s0 + s1) g + pending
        sc_x0 = s01[0:P_TILE, 0:1] if combine else s_sb[0:P_TILE, 1:2]
        dx0_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        if acc_x0 is not None:
            ax0 = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
            _load(ax0, _rows(acc_x0, base_row, T, slot0, kk, D), 1)
            nisa.scalar_tensor_tensor(dst=dx0_sb, data=g_sb, op0=nl.multiply, operand0=sc_x0,
                                      op1=nl.add, operand1=ax0)
        else:
            nisa.activation(dst=dx0_sb, op=nl.copy, data=g_sb, scale=sc_x0)
        _store(_rows(dx0_out, base_row, T, slot0, kk, D), dx0_sb)

        # ds partials in fp32 from the unrounded g, exactly as mix_norm_bwd (a bf16 shortcut here flips the
        # sign of cancelling block-scale gradients, which Adam then follows)
        gt = scratch
        nisa.tensor_tensor(dst=gt, data1=g_sb, data2=t_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gt, op=nl.copy, data=gt, reduce_op=nl.add,
                               reduce_res=part_t[0:P_TILE, nl.ds(part_col, 1)])
        gx0 = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gx0, data1=g_sb, data2=x0_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gx0, op=nl.copy, data=gx0, reduce_op=nl.add,
                               reduce_res=part_x0[0:P_TILE, nl.ds(part_col, 1)])



    @nki.jit
    @nki.jit
    def mix_norm_bwd4(dh, dr_in, r, rstd, x, skip, x0, s, acc_dt, acc_x0, combine=False):
        """mix_norm_bwd3 plus pending-gradient accumulators (#8); `combine` for the block whose x is x0."""
        N, D = dh.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        has_skip = skip != None  # noqa: E711
        dt_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        dx0_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        ds_out = nl.ndarray((2,), dtype=nl.float32, buffer=nl.shared_hbm)
        base_row, T, prog_id, num_progs = _block_layout(N)
        s_sb = _load_scalars(s)
        s01 = nl.ndarray((P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=s01, data1=s_sb[0:P_TILE, 0:1], data2=s_sb[0:P_TILE, 1:2], op=nl.add)
        rstd_all, rstd3_all, dot_all = _rstd_bwd_setup(rstd, base_row, T, D)
        n_full, K, tail = _chunks(T, K_MIX_BWD)
        n_parts = n_full + (1 if tail > 0 else 0)
        part_t = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)
        part_x0 = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)
        for chunk_idx in nl.affine_range(n_full):
            _mix_bwd_chunk4(dh, dr_in, r, x, skip, has_skip, x0, dt_out, dx0_out, s_sb, base_row, T, chunk_idx * K, K, D,
                            rstd_all, rstd3_all, dot_all, part_t, part_x0, chunk_idx, acc_dt, acc_x0, combine, s01)
        if tail > 0:
            _mix_bwd_chunk4(dh, dr_in, r, x, skip, has_skip, x0, dt_out, dx0_out, s_sb, base_row, T, n_full * K, tail, D,
                            rstd_all, rstd3_all, dot_all, part_t, part_x0, n_full, acc_dt, acc_x0, combine, s01)
        acc = nl.ndarray((P_TILE, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 0:1], op=nl.add, data=part_t, axis=1, keepdims=True)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 1:2], op=nl.add, data=part_x0, axis=1, keepdims=True)
        total = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_partition_reduce(dst=total, op=nl.add, data=acc)
        if num_progs > 1:
            remote = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.sendrecv(src=total, dst=remote, pipe_id=0,
                          send_to_rank=(1 - prog_id), recv_from_rank=(1 - prog_id))
            nisa.tensor_tensor(dst=total, data1=total, data2=remote, op=nl.add)
        nisa.dma_copy(dst=ds_out.ap(pattern=[[2, 1], [1, 2]], offset=0), src=total)
        return dt_out, dx0_out, ds_out


    def _add_bwd_chunk3(dh2, dr2_in, r2, g_out, base_row, T, slot0, kk, D, rstd_all, rstd3_all, dot_all):
        F = kk * D
        dh_sb = nl.ndarray((P_TILE, F), dtype=dh2.dtype, buffer=nl.sbuf)
        _load(dh_sb, _rows(dh2, base_row, T, slot0, kk, D), 0)
        r_sb = nl.ndarray((P_TILE, F), dtype=r2.dtype, buffer=nl.sbuf)
        _load(r_sb, _rows(r2, base_row, T, slot0, kk, D), 1)
        dr_sb = nl.ndarray((P_TILE, F), dtype=dr2_in.dtype, buffer=nl.sbuf)
        _load(dr_sb, _rows(dr2_in, base_row, T, slot0, kk, D), 0)
        g_sb, _ = _norm_bwd_chunk3(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all, dh2.dtype)
        _store(_rows(g_out, base_row, T, slot0, kk, D), g_sb)


    @nki.jit
    def add_norm_bwd3(dh2, dr2_in, r2, rstd):
        N, D = dh2.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        g_out = nl.ndarray((N, D), dtype=dh2.dtype, buffer=nl.shared_hbm)
        base_row, T, _, _ = _block_layout(N)
        rstd_all, rstd3_all, dot_all = _rstd_bwd_setup(rstd, base_row, T, D)
        n_full, K, tail = _chunks(T, K_ADD_BWD)
        for chunk_idx in nl.affine_range(n_full):
            _add_bwd_chunk3(dh2, dr2_in, r2, g_out, base_row, T, chunk_idx * K, K, D, rstd_all, rstd3_all, dot_all)
        if tail > 0:
            _add_bwd_chunk3(dh2, dr2_in, r2, g_out, base_row, T, n_full * K, tail, D, rstd_all, rstd3_all, dot_all)
        return g_out


_GRAD_PENDING: dict = {}


class _MixNorm(torch.autograd.Function):
    """r = s0*(x + skip) + s1*x0 and h = rms_norm(r), as one fused NKI kernel pair."""

    @staticmethod
    def forward(ctx, x, x0, skip, s):
        s = s.contiguous()
        r, h, rstd = mix_norm_fwd[2](x, x0, skip, s)
        ctx.has_skip = skip is not None
        ctx.keys = (x.data_ptr(), x0.data_ptr(), None if skip is None else skip.data_ptr())
        ctx.save_for_backward(x, x0, skip if skip is not None else x, s, r, rstd)
        return r, h

    @staticmethod
    def backward(ctx, dr, dh):
        x, x0, skip, s, r, rstd = ctx.saved_tensors
        if GRAD_ACC_FUSED:
            # #8: x0 feeds every block and each U-skip source also feeds the next block, so
            # autograd would sum their bf16 gradients with separate adds. Pending sums travel
            # through _GRAD_PENDING (keyed by storage) and are folded into this kernel's fp32
            # output; the backward runs block by block in reverse, so each sum is complete
            # before the block that owns the tensor consumes it.
            kx, kx0, ksk = ctx.keys
            acc_x0 = _GRAD_PENDING.pop(("x0", kx0), None)
            acc_dt = _GRAD_PENDING.pop(("x", kx), None)
            combine = kx == kx0
            dt, dx0, ds = mix_norm_bwd4[2](dh.contiguous(), dr.contiguous(), r, rstd, x,
                                           skip if ctx.has_skip else None, x0, s, acc_dt, acc_x0, combine)
            if combine:
                return None, dx0, None, ds
            _GRAD_PENDING[("x0", kx0)] = dx0
            if ctx.has_skip:
                _GRAD_PENDING[("x", ksk)] = dt
            return dt, None, None, ds
        if NORM_BWD_V3:
            dt, dx0, ds = mix_norm_bwd3[2](dh.contiguous(), dr.contiguous(), r, rstd, x,
                                           skip if ctx.has_skip else None, x0, s)
            return dt, dx0, (dt if ctx.has_skip else None), ds
        t = x + skip if ctx.has_skip else x
        dt, dx0, ds = mix_norm_bwd[2](dh.contiguous(), dr.contiguous(), r, rstd, t, x0, s)
        return dt, dx0, (dt if ctx.has_skip else None), ds


class _AddNorm(torch.autograd.Function):
    """r2 = r + a and h2 = rms_norm(r2), as one fused NKI kernel pair."""

    @staticmethod
    def forward(ctx, r, a):
        r2, h2, rstd = add_norm_fwd[2](r, a)
        ctx.save_for_backward(r2, rstd)
        return r2, h2

    @staticmethod
    def backward(ctx, dr2, dh2):
        r2, rstd = ctx.saved_tensors
        g = (add_norm_bwd3 if NORM_BWD_V3 else add_norm_bwd)[2](dh2.contiguous(), dr2.contiguous(), r2, rstd)
        return g, g


# NKI XSA + head-merge kernels (training only): exclusive self-attention and the
# [B,H,T,D] -> [B,T,C] merge before c_proj, fused into one pass forward and backward.
if _NKI_AVAILABLE:
    VV_EPS = 1e-24


    # ----------------------------------------------------------------------------
    # helpers (not jitted)
    # ----------------------------------------------------------------------------



    def _xsa_program_shard(num_items):
        """Return (first_item, item_count) for this SPMD program."""
        if nl.program_ndim() != 0:
            num_progs = nl.num_programs(axes=0)
            prog_id = nl.program_id(axis=0)
        else:
            num_progs = 1
            prog_id = 0
        per_prog = div_ceil(num_items, num_progs)
        first_item = prog_id * per_prog
        item_count = min(per_prog, num_items - first_item)
        return first_item, item_count


    def _check_bhtd(name, t, shape):
        kernel_assert(tuple(t.shape) == tuple(shape),
                      f"{name} must be {tuple(shape)}, got {tuple(t.shape)}")


    def _heads_view(x_bhtd, b, t0):
        """[B,H,T,D] HBM -> access pattern [128 (t), H, D] for batch b, rows t0:t0+128."""
        _, H, T, D = x_bhtd.shape
        return x_bhtd.ap(pattern=[[D, P_TILE], [T * D, H], [1, D]],
                         offset=b * H * T * D + t0 * D)


    def _merged_view(x_btc, b, t0, H, D):
        """[B,T,C] HBM -> access pattern [128 (t), H, D] for batch b, rows t0:t0+128."""
        _, T, C = x_btc.shape
        return x_btc.ap(pattern=[[C, P_TILE], [D, H], [1, D]],
                        offset=b * T * C + t0 * C)


    def _load_heads(x_bhtd, b, t0):
        _, H, _, D = x_bhtd.shape
        x_sb = nl.ndarray((P_TILE, H, D), dtype=x_bhtd.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb, src=_heads_view(x_bhtd, b, t0))
        return x_sb


    def _sq_norms(v_sb, H, D, eps_clamp):
        """vv[:, h] = max(sum_d v^2, 1e-24) on ScalarE (square + free-axis reduce), fp32 [128, H]."""
        vv = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
        junk = nl.ndarray((P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        for h in range(H):
            nisa.activation_reduce(dst=junk, op=nl.square, data=v_sb[0:P_TILE, h, 0:D],
                                   reduce_op=nl.add, reduce_res=vv[0:P_TILE, h:h + 1])
        if eps_clamp:
            nisa.tensor_scalar(dst=vv, data=vv, op0=nl.maximum, operand0=VV_EPS)
        rvv = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rvv, data=vv)
        return rvv


    # ----------------------------------------------------------------------------
    # 1. xsa_merge_fwd
    # ----------------------------------------------------------------------------
    @nki.jit
    def xsa_merge_fwd(y, v):
        """out[b, t, h*D:(h+1)*D] = bf16(y - (y.v / max(v.v, 1e-24)) v).

        Args:
            y: bf16 [B, H, T, D] attention output.
            v: bf16 [B, H, T, D] values.

        Returns:
            out: bf16 [B, T, H*D].
        """
        B, H, T, D = y.shape
        kernel_assert(T % P_TILE == 0, f"T={T} must be a multiple of {P_TILE}")
        _check_bhtd("v", v, (B, H, T, D))
        C = H * D
        n_tb = T // P_TILE

        out = nl.ndarray((B, T, C), dtype=y.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)

        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            for tb in nl.affine_range(n_tb):
                t0 = tb * P_TILE
                y_sb = _load_heads(y, b, t0)
                v_sb = _load_heads(v, b, t0)

                # VectorE: -(y.v) per head -> [128, H]
                prod = nl.ndarray((P_TILE, H, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod, data1=y_sb, data2=v_sb, op=nl.multiply)
                neg_yv = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=neg_yv, op=nl.add, data=prod, axis=2, negate=True)
                # ScalarE: 1 / max(v.v, eps)
                rvv = _sq_norms(v_sb, H, D, True)
                neg_a = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=neg_a, data1=neg_yv, data2=rvv, op=nl.multiply)

                # o = v * (-a) + y, rounded to bf16 on write
                o_sb = nl.ndarray((P_TILE, H, D), dtype=y.dtype, buffer=nl.sbuf)
                for h in range(H):
                    nisa.scalar_tensor_tensor(dst=o_sb[0:P_TILE, h, 0:D],
                                              data=v_sb[0:P_TILE, h, 0:D],
                                              op0=nl.multiply, operand0=neg_a[0:P_TILE, h:h + 1],
                                              op1=nl.add, operand1=y_sb[0:P_TILE, h, 0:D])

                nisa.dma_copy(dst=_merged_view(out, b, t0, H, D), src=o_sb)

        return out


    # ----------------------------------------------------------------------------
    # 2. xsa_merge_bwd
    # ----------------------------------------------------------------------------
    @nki.jit
    def xsa_merge_bwd(dout, y, v):
        """Backward of xsa_merge_fwd.

        Args:
            dout: bf16 [B, T, H*D] upstream gradient in merged layout.
            y: bf16 [B, H, T, D] forward input.
            v: bf16 [B, H, T, D] forward input.

        Returns:
            dy: bf16 [B, H, T, D] = do - bb v
            dv: bf16 [B, H, T, D] = -a do - bb y + 2 a bb v
            with a = y.v / vv, bb = do.v / vv, vv = max(v.v, 1e-24), fp32 math.
        """
        B, H, T, D = y.shape
        kernel_assert(T % P_TILE == 0, f"T={T} must be a multiple of {P_TILE}")
        _check_bhtd("v", v, (B, H, T, D))
        _check_bhtd("dout", dout, (B, T, H * D))
        n_tb = T // P_TILE

        dy_out = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        dv_out = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)

        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            for tb in nl.affine_range(n_tb):
                t0 = tb * P_TILE
                do_sb = nl.ndarray((P_TILE, H, D), dtype=dout.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=do_sb, src=_merged_view(dout, b, t0, H, D))
                y_sb = _load_heads(y, b, t0)
                v_sb = _load_heads(v, b, t0)

                # VectorE products; y.v reduced on VectorE, do.v reduced on ScalarE
                prod_yv = nl.ndarray((P_TILE, H, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod_yv, data1=y_sb, data2=v_sb, op=nl.multiply)
                yv = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=yv, op=nl.add, data=prod_yv, axis=2)

                prod_dv = nl.ndarray((P_TILE, H, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod_dv, data1=do_sb, data2=v_sb, op=nl.multiply)
                dov = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                junk = nl.ndarray((P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
                for h in range(H):
                    nisa.activation_reduce(dst=junk, op=nl.copy, data=prod_dv[0:P_TILE, h, 0:D],
                                           reduce_op=nl.add, reduce_res=dov[0:P_TILE, h:h + 1])

                rvv = _sq_norms(v_sb, H, D, True)

                # per-row coefficients, fp32 [128, H]
                a = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=a, data1=yv, data2=rvv, op=nl.multiply)
                neg_a = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=neg_a, data=a, op0=nl.multiply, operand0=-1.0)
                bb = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=bb, data1=dov, data2=rvv, op=nl.multiply)
                neg_b = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=neg_b, data=bb, op0=nl.multiply, operand0=-1.0)
                ab2 = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=ab2, data=a, op0=nl.multiply, operand0=2.0,
                                          op1=nl.multiply, operand1=bb)

                dy_sb = nl.ndarray((P_TILE, H, D), dtype=y.dtype, buffer=nl.sbuf)
                dv_sb = nl.ndarray((P_TILE, H, D), dtype=y.dtype, buffer=nl.sbuf)
                t1 = nl.ndarray((P_TILE, H, D), dtype=nl.float32, buffer=nl.sbuf)
                t2 = nl.ndarray((P_TILE, H, D), dtype=nl.float32, buffer=nl.sbuf)
                for h in range(H):
                    do_h = do_sb[0:P_TILE, h, 0:D]
                    y_h = y_sb[0:P_TILE, h, 0:D]
                    v_h = v_sb[0:P_TILE, h, 0:D]
                    # dy = v * (-bb) + do
                    nisa.scalar_tensor_tensor(dst=dy_sb[0:P_TILE, h, 0:D], data=v_h,
                                              op0=nl.multiply, operand0=neg_b[0:P_TILE, h:h + 1],
                                              op1=nl.add, operand1=do_h)
                    # ScalarE: t1 = -a * do
                    nisa.activation(dst=t1[0:P_TILE, h, 0:D], op=nl.copy, data=do_h,
                                    scale=neg_a[0:P_TILE, h:h + 1])
                    # t2 = y * (-bb) + t1
                    nisa.scalar_tensor_tensor(dst=t2[0:P_TILE, h, 0:D], data=y_h,
                                              op0=nl.multiply, operand0=neg_b[0:P_TILE, h:h + 1],
                                              op1=nl.add, operand1=t1[0:P_TILE, h, 0:D])
                    # dv = v * (2 a bb) + t2
                    nisa.scalar_tensor_tensor(dst=dv_sb[0:P_TILE, h, 0:D], data=v_h,
                                              op0=nl.multiply, operand0=ab2[0:P_TILE, h:h + 1],
                                              op1=nl.add, operand1=t2[0:P_TILE, h, 0:D])

                nisa.dma_copy(dst=_heads_view(dy_out, b, t0), src=dy_sb)
                nisa.dma_copy(dst=_heads_view(dv_out, b, t0), src=dv_sb)

        return dy_out, dv_out


    # ----------------------------------------------------------------------------
    # 3. merge_fwd / 4. merge_bwd  (pure layout moves)
    # ----------------------------------------------------------------------------
    @nki.jit
    def merge_fwd(y, direct=False):
        """out[b, t, h*D:(h+1)*D] = y[b, h, t, :]  (== y.transpose(1, 2).reshape(B, T, C)).

        Args:
            y: bf16 [B, H, T, D].
            direct: if True, one HBM->HBM DMA per work item
            otherwise stage the
                [128, H, D] block through SBUF (256 B runs on the read side,
                contiguous 2 KB rows on the write side).

        Returns:
            out: bf16 [B, T, H*D].
        """
        B, H, T, D = y.shape
        kernel_assert(T % P_TILE == 0, f"T={T} must be a multiple of {P_TILE}")
        n_tb = T // P_TILE
        out = nl.ndarray((B, T, H * D), dtype=y.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)

        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            for tb in nl.affine_range(n_tb):
                t0 = tb * P_TILE
                if direct:
                    nisa.dma_copy(dst=_merged_view(out, b, t0, H, D), src=_heads_view(y, b, t0))
                else:
                    y_sb = _load_heads(y, b, t0)
                    nisa.dma_copy(dst=_merged_view(out, b, t0, H, D), src=y_sb)
        return out


    @nki.jit
    def merge_bwd(dout, H=8, direct=False):
        """dy[b, h, t, :] = dout[b, t, h*D:(h+1)*D]  (inverse of merge_fwd).

        Args:
            dout: bf16 [B, T, C].
            H: number of heads (C % H == 0), trace-time int
            default 8.
            direct: see merge_fwd.

        Returns:
            dy: bf16 [B, H, T, C // H].
        """
        B, T, C = dout.shape
        kernel_assert(T % P_TILE == 0, f"T={T} must be a multiple of {P_TILE}")
        kernel_assert(C % H == 0, f"C={C} not divisible by H={H}")
        D = C // H
        n_tb = T // P_TILE
        dy = nl.ndarray((B, H, T, D), dtype=dout.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)

        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            for tb in nl.affine_range(n_tb):
                t0 = tb * P_TILE
                if direct:
                    nisa.dma_copy(dst=_heads_view(dy, b, t0), src=_merged_view(dout, b, t0, H, D))
                else:
                    d_sb = nl.ndarray((P_TILE, H, D), dtype=dout.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=d_sb, src=_merged_view(dout, b, t0, H, D))
                    nisa.dma_copy(dst=_heads_view(dy, b, t0), src=d_sb)
        return dy


class _XsaMerge(torch.autograd.Function):
    """merge(y - (y.v / v.v) v) as one NKI kernel pair
    output is [B, T, C]."""

    @staticmethod
    def forward(ctx, y, v):
        y, v = y.contiguous(), v.contiguous()
        ctx.save_for_backward(y, v)
        return xsa_merge_fwd[2](y, v)

    @staticmethod
    def backward(ctx, dout):
        y, v = ctx.saved_tensors
        dy, dv = xsa_merge_bwd[2](dout.contiguous(), y, v)
        return dy, dv


class _Merge(torch.autograd.Function):
    """y.transpose(1, 2).contiguous() as an NKI layout kernel pair
    output is [B, T, C]."""

    @staticmethod
    def forward(ctx, y):
        return merge_fwd[2](y.contiguous())

    @staticmethod
    def backward(ctx, dout):
        return merge_bwd[2](dout.contiguous())


# NKI QKV post-GEMM kernel v4 (training only): RoPE (bf16, the eager model's rounding) +
# QK RMSNorm (fp32) on the q/k columns of the QKV GEMM output, writing q, k, v head-major
# for sdpa; the backward writes dqkv token-major in one pass for the GEMM backward.
if _NKI_AVAILABLE:

    _qkv4_RMS_EPS = 1.1920928955078125e-07  # torch.finfo(torch.float32).eps, F.rms_norm default
    _qkv4_P_TILE = 128
    _qkv4_HEAD_DIM = 128
    _qkv4_HALF = _qkv4_HEAD_DIM // 2

    # ---- trace-time knobs (set before the first call) ----
    _qkv4_SLOT_FUSE = False            # True: 4D views, one instruction group per tile
    _qkv4_FWD_SCALARE_OUT_HEADS = 8    # last n q|k heads: forward rstd-scale on ScalarE (per slot/head)
    _qkv4_BWD_SCALARE_DX_HEADS = 16    # last n q|k heads: backward final rstd-scale on ScalarE (ScalarE has headroom in bwd)
    _qkv4_BWD_U_FP32 = False           # True: keep u = R^T dout in fp32 (2.6e-3 vs 3.3e-3 rel err, ~+2K VectorE cyc/slot)
    _qkv4_LAYOUT_COPY_ENGINE = nisa.gpsimd_engine  # v/dv layout copies (bit-exact)


    # ----------------------------------------------------------------------------
    # helpers (not jitted)
    # ----------------------------------------------------------------------------
    def _qkv4_kernel_assert(cond, msg):
        """Trace-time validation with a structured message."""
        # NKI rejects `raise` inside kernels; `assert` is the supported fatal check.
        assert cond, f"[NCC_INKI016] Kernel validation exception: {msg}"


    def _qkv4_div_ceil(n, d):
        return (n + d - 1) // d


    def _qkv4__program_shard(num_units):
        """Return (first_unit, unit_count, prog_id, num_progs) for this SPMD program."""
        if nl.program_ndim() != 0:
            num_progs = nl.num_programs(axes=0)
            prog_id = nl.program_id(axis=0)
        else:
            num_progs = 1
            prog_id = 0
        per_prog = _qkv4_div_ceil(num_units, num_progs)
        first_unit = prog_id * per_prog
        unit_count = min(per_prog, num_units - first_unit)
        return first_unit, unit_count, prog_id, num_progs


    def _qkv4__v(t, ps, s_st, S, h_st, nh, off, e):
        """[128, (S,) nh, e] view: element (p, s, h, i) at p*ps + s*s_st + h*h_st + off + i.

        With S == 1 the slot axis is dropped (3D pattern, device-verified form)."""
        if S > 1:
            return t.ap(pattern=[[ps, _qkv4_P_TILE], [s_st, S], [h_st, nh], [1, e]], offset=off)
        return t.ap(pattern=[[ps, _qkv4_P_TILE], [h_st, nh], [1, e]], offset=off)


    def _qkv4__col_bcast(col, cps, s_st, S, nh, off):
        """[128, (S,) nh, D] view of a per-(slot, head) column tile, element (s, h) at off + s*s_st + h,
        repeated along D (stride 0)."""
        if S > 1:
            return col.ap(pattern=[[cps, _qkv4_P_TILE], [s_st, S], [1, nh], [0, _qkv4_HEAD_DIM]], offset=off)
        return col.ap(pattern=[[cps, _qkv4_P_TILE], [1, nh], [0, _qkv4_HEAD_DIM]], offset=off)


    def _qkv4__check_inputs(qkv, cos, sin, G):
        _qkv4_kernel_assert(len(qkv.shape) == 2, f"qkv must be 2D [N, 3C], got {tuple(qkv.shape)}")
        N, C3 = qkv.shape
        _qkv4_kernel_assert(C3 % (3 * _qkv4_HEAD_DIM) == 0, f"qkv width {C3} must be 3*H*{_qkv4_HEAD_DIM}")
        C = C3 // 3
        _qkv4_kernel_assert(tuple(cos.shape) == tuple(sin.shape), "cos and sin shapes differ")
        _qkv4_kernel_assert(len(cos.shape) == 2 and cos.shape[1] == _qkv4_HEAD_DIM,
                      f"cos must be [T, {_qkv4_HEAD_DIM}], got {tuple(cos.shape)}")
        T = cos.shape[0]
        _qkv4_kernel_assert(T % (_qkv4_P_TILE * G) == 0, f"T={T} must be a multiple of 128*G={_qkv4_P_TILE * G}")
        _qkv4_kernel_assert(N % T == 0, f"N={N} must be a multiple of T={T}")
        H = C // _qkv4_HEAD_DIM
        _qkv4_kernel_assert(0 <= _qkv4_FWD_SCALARE_OUT_HEADS <= 2 * H, "_qkv4_FWD_SCALARE_OUT_HEADS out of range")
        _qkv4_kernel_assert(0 <= _qkv4_BWD_SCALARE_DX_HEADS <= 2 * H, "_qkv4_BWD_SCALARE_DX_HEADS out of range")
        return N, C, H, T


    def _qkv4__load_table(tab, T, G):
        """[128, n_blk*G*D] bf16 table tile: row p, block blk, slot j holds position blk*128G + pG + j."""
        GD = G * _qkv4_HEAD_DIM
        n_blk = T // (_qkv4_P_TILE * G)
        table_free = n_blk * GD
        t_sb = nl.ndarray((_qkv4_P_TILE, table_free), dtype=tab.dtype, buffer=nl.sbuf)
        for blk in range(n_blk):
            nisa.dma_copy(dst=t_sb[0:_qkv4_P_TILE, blk * GD:(blk + 1) * GD],
                          src=tab.ap(pattern=[[GD, _qkv4_P_TILE], [1, GD]], offset=blk * _qkv4_P_TILE * GD))
        return t_sb, table_free


    def _qkv4__rope_bf16(src, src_ps, src_ss, src_hs, src_off, dst, S, NH,
                   cos_sb, sin_sb, tf, tab_off, inverse, sum_dtype):
        """dst[(s, h, d) contiguous, S*NH*D] = RoPE (or R^T) of src, all heads/slots, bf16 ops.

        forward:  dst[:64] = x[:64]*cos[:64] + x[64:]*sin[:64]
        dst[64:] = x[64:]*cos[64:] + x[:64]*sin[64:]
        inverse:  sin halves swapped. Products are bf16 (2x mode)
        the sum is written as sum_dtype.
        """
        D = _qkv4_HEAD_DIM
        F = NH * D
        SF = S * F
        prod = nl.ndarray((_qkv4_P_TILE, SF), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=_qkv4__v(prod, SF, F, S, D, NH, 0, D),
                           data1=_qkv4__v(src, src_ps, src_ss, S, src_hs, NH, src_off, D),
                           data2=_qkv4__v(cos_sb, tf, D, S, 0, NH, tab_off, D),
                           op=nl.multiply)
        if inverse:
            sin_lo = tab_off + _qkv4_HALF
            sin_hi = tab_off
        else:
            sin_lo = tab_off
            sin_hi = tab_off + _qkv4_HALF
        tmp = nl.ndarray((_qkv4_P_TILE, SF), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=_qkv4__v(tmp, SF, F, S, D, NH, 0, _qkv4_HALF),
                           data1=_qkv4__v(src, src_ps, src_ss, S, src_hs, NH, src_off + _qkv4_HALF, _qkv4_HALF),
                           data2=_qkv4__v(sin_sb, tf, D, S, 0, NH, sin_lo, _qkv4_HALF),
                           op=nl.multiply)
        nisa.tensor_tensor(dst=_qkv4__v(tmp, SF, F, S, D, NH, _qkv4_HALF, _qkv4_HALF),
                           data1=_qkv4__v(src, src_ps, src_ss, S, src_hs, NH, src_off, _qkv4_HALF),
                           data2=_qkv4__v(sin_sb, tf, D, S, 0, NH, sin_hi, _qkv4_HALF),
                           op=nl.multiply)
        nisa.tensor_tensor(dst=dst, data1=prod, data2=tmp, op=nl.add)


    # ----------------------------------------------------------------------------
    # forward
    # ----------------------------------------------------------------------------
    @nki.jit
    def qkv_rope_norm_fwd(qkv, cos, sin, tokens_per_partition=4):
        """Split qkv into head-major q, k, v
        bf16 RoPE + fp32-statistics RMSNorm on q and k.

        Args:
            qkv: bf16 [N, 3C] row-major.
            cos, sin: bf16 [T, 128].
            tokens_per_partition: G, consecutive tokens per partition per tile (128*G | T).

        Returns:
            q, k, v: bf16 [B, H, T, 128] contiguous
            rstd: fp32 [N, 2H].
        """
        G = tokens_per_partition
        N, C, H, T = _qkv4__check_inputs(qkv, cos, sin, G)
        B = N // T
        D = _qkv4_HEAD_DIM
        NH = 2 * H
        F = 2 * C
        GD = G * D
        n_blk = T // (_qkv4_P_TILE * G)
        S = G if _qkv4_SLOT_FUSE else 1
        n_grp = G // S
        SF = S * F
        HVo = NH - _qkv4_FWD_SCALARE_OUT_HEADS   # heads [0, HVo) scaled on VectorE, rest on ScalarE

        q_hbm = nl.ndarray((B, H, T, D), dtype=qkv.dtype, buffer=nl.shared_hbm)
        k_hbm = nl.ndarray((B, H, T, D), dtype=qkv.dtype, buffer=nl.shared_hbm)
        v_hbm = nl.ndarray((B, H, T, D), dtype=qkv.dtype, buffer=nl.shared_hbm)
        rstd_hbm = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)

        eps_sb = nl.ndarray((_qkv4_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=_qkv4_RMS_EPS)
        cos_sb, tf = _qkv4__load_table(cos, T, G)
        sin_sb, _ = _qkv4__load_table(sin, T, G)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)

        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _qkv4_P_TILE * G
                head_off = b * H * T * D + blk * _qkv4_P_TILE * GD

                x_sb = nl.ndarray((_qkv4_P_TILE, G * F), dtype=qkv.dtype, buffer=nl.sbuf)       # (j, h, d)
                nisa.dma_copy(dst=x_sb, src=qkv.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [3 * C, G], [1, F]],
                                                   offset=row0 * 3 * C))
                v_in = nl.ndarray((_qkv4_P_TILE, G * C), dtype=qkv.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=v_in, src=qkv.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [3 * C, G], [1, C]],
                                                   offset=row0 * 3 * C + F))

                # v: store (j, h, d) straight into head-major HBM with a 4-D DMA pattern. Doing the
                # reorder in the DMA frees GpSimd from G layout copies: 2.10 -> 1.49 ms forward, bit-exact.
                nisa.dma_copy(dst=v_hbm.ap(pattern=[[GD, _qkv4_P_TILE], [D, G], [T * D, H], [1, D]], offset=head_off),
                              src=v_in)

                out_sb = nl.ndarray((_qkv4_P_TILE, NH * GD), dtype=qkv.dtype, buffer=nl.sbuf)   # (h, j, d)
                rstd_sb = nl.ndarray((_qkv4_P_TILE, G * NH), dtype=nl.float32, buffer=nl.sbuf)  # (j, h)
                for grp in range(n_grp):
                    j0 = grp * S
                    tab_off = blk * GD + j0 * D
                    # VectorE x4: bf16 RoPE of all heads of the group -> y (s, h, d)
                    y = nl.ndarray((_qkv4_P_TILE, SF), dtype=qkv.dtype, buffer=nl.sbuf)
                    _qkv4__rope_bf16(x_sb, G * F, F, D, j0 * F, y, S, NH, cos_sb, sin_sb, tf, tab_off,
                               inverse=False, sum_dtype=qkv.dtype)
                    # ScalarE: y^2 in fp32 (exact), one instruction
                    sq = nl.ndarray((_qkv4_P_TILE, SF), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=sq, op=nl.square, data=y)
                    # VectorE: per-(slot, head) fp32 sums
                    sumsq = nl.ndarray((_qkv4_P_TILE, S * NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=sumsq, op=nl.add,
                                       data=sq.ap(pattern=[[SF, _qkv4_P_TILE], [D, S * NH], [1, D]], offset=0),
                                       axis=2)
                    # ScalarE: rstd = rsqrt(sumsq/D + eps)
                    nisa.activation(dst=rstd_sb[0:_qkv4_P_TILE, j0 * NH:(j0 + S) * NH], op=nl.rsqrt,
                                    data=sumsq, scale=1.0 / D, bias=eps_sb)
                    # out = y * rstd into head-major (h, j, d)
                    if HVo > 0:
                        nisa.tensor_tensor(dst=_qkv4__v(out_sb, NH * GD, D, S, GD, HVo, j0 * D, D),
                                           data1=_qkv4__v(y, SF, F, S, D, HVo, 0, D),
                                           data2=_qkv4__col_bcast(rstd_sb, G * NH, NH, S, HVo, j0 * NH),
                                           op=nl.multiply)
                    for s in range(S):
                        for h in range(HVo, NH):
                            o0 = h * GD + (j0 + s) * D
                            c0 = s * F + h * D
                            cidx = (j0 + s) * NH + h
                            nisa.activation(dst=out_sb[0:_qkv4_P_TILE, o0:o0 + D], op=nl.copy,
                                            data=y[0:_qkv4_P_TILE, c0:c0 + D],
                                            scale=rstd_sb[0:_qkv4_P_TILE, cidx:cidx + 1])

                nisa.dma_copy(dst=q_hbm.ap(pattern=[[GD, _qkv4_P_TILE], [T * D, H], [1, GD]], offset=head_off),
                              src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, 0, GD))
                nisa.dma_copy(dst=k_hbm.ap(pattern=[[GD, _qkv4_P_TILE], [T * D, H], [1, GD]], offset=head_off),
                              src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, H * GD, GD))
                nisa.dma_copy(dst=rstd_hbm.ap(pattern=[[G * NH, _qkv4_P_TILE], [1, G * NH]], offset=row0 * NH),
                              src=rstd_sb)

        return q_hbm, k_hbm, v_hbm, rstd_hbm


    # ----------------------------------------------------------------------------
    # backward
    # ----------------------------------------------------------------------------
    @nki.jit
    def qkv_rope_norm_bwd(dq, dk, dv, qkv, cos, sin, rstd, tokens_per_partition=4):
        """Gradient of qkv_rope_norm_fwd w.r.t. qkv, written token-major in one pass.

        Args:
            dq, dk, dv: bf16 [B, H, T, 128] contiguous.
            qkv: bf16 [N, 3C] forward input.
            cos, sin: bf16 [T, 128].
            rstd: fp32 [N, 2H] from THIS version's forward.
            tokens_per_partition: G, must satisfy 128*G | T (need not match the forward).

        Returns:
            dqkv: bf16 [N, 3C] row-major.
        """
        G = tokens_per_partition
        N, C, H, T = _qkv4__check_inputs(qkv, cos, sin, G)
        B = N // T
        D = _qkv4_HEAD_DIM
        NH = 2 * H
        F = 2 * C
        GD = G * D
        n_blk = T // (_qkv4_P_TILE * G)
        S = G if _qkv4_SLOT_FUSE else 1
        n_grp = G // S
        SF = S * F
        HVd = NH - _qkv4_BWD_SCALARE_DX_HEADS     # heads [0, HVd) final scale on VectorE, rest on ScalarE
        u_dtype = nl.float32 if _qkv4_BWD_U_FP32 else qkv.dtype
        _qkv4_kernel_assert(tuple(dq.shape) == (B, H, T, D), f"dq must be [{B}, {H}, {T}, {D}]")
        _qkv4_kernel_assert(tuple(dk.shape) == (B, H, T, D), f"dk must be [{B}, {H}, {T}, {D}]")
        _qkv4_kernel_assert(tuple(dv.shape) == (B, H, T, D), f"dv must be [{B}, {H}, {T}, {D}]")
        _qkv4_kernel_assert(tuple(rstd.shape) == (N, NH), f"rstd must be [{N}, {NH}]")

        dqkv_hbm = nl.ndarray((N, 3 * C), dtype=qkv.dtype, buffer=nl.shared_hbm)

        cos_sb, tf = _qkv4__load_table(cos, T, G)
        sin_sb, _ = _qkv4__load_table(sin, T, G)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)

        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _qkv4_P_TILE * G
                head_off = b * H * T * D + blk * _qkv4_P_TILE * GD

                # ---- loads ----
                x_sb = nl.ndarray((_qkv4_P_TILE, G * F), dtype=qkv.dtype, buffer=nl.sbuf)       # (j, h, d)
                nisa.dma_copy(dst=x_sb, src=qkv.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [3 * C, G], [1, F]],
                                                   offset=row0 * 3 * C))
                do_sb = nl.ndarray((_qkv4_P_TILE, NH * GD), dtype=dq.dtype, buffer=nl.sbuf)     # (h, j, d)
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, 0, GD),
                              src=dq.ap(pattern=[[GD, _qkv4_P_TILE], [T * D, H], [1, GD]], offset=head_off))
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, H * GD, GD),
                              src=dk.ap(pattern=[[GD, _qkv4_P_TILE], [T * D, H], [1, GD]], offset=head_off))
                rstd_sb = nl.ndarray((_qkv4_P_TILE, G * NH), dtype=nl.float32, buffer=nl.sbuf)  # (j, h)
                nisa.dma_copy(dst=rstd_sb, src=rstd.ap(pattern=[[G * NH, _qkv4_P_TILE], [1, G * NH]],
                                                       offset=row0 * NH))
                # r2m = -rstd^2 / D (tiny)
                r2m = nl.ndarray((_qkv4_P_TILE, G * NH), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=r2m, data=rstd_sb, op0=nl.multiply, operand0=-1.0 / D,
                                          op1=nl.multiply, operand1=rstd_sb)

                out_sb = nl.ndarray((_qkv4_P_TILE, G * 3 * C), dtype=qkv.dtype, buffer=nl.sbuf)  # token rows
                # dv: load head-major HBM straight into the token-major v columns (no GpSimd copies).
                nisa.dma_copy(dst=out_sb.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [3 * C, G], [D, H], [1, D]], offset=F),
                              src=dv.ap(pattern=[[GD, _qkv4_P_TILE], [D, G], [T * D, H], [1, D]], offset=head_off))

                for grp in range(n_grp):
                    j0 = grp * S
                    tab_off = blk * GD + j0 * D
                    xg = x_sb[0:_qkv4_P_TILE, j0 * F:(j0 + S) * F]
                    # u = R^T dout, (s, h, d)
                    u = nl.ndarray((_qkv4_P_TILE, SF), dtype=u_dtype, buffer=nl.sbuf)
                    _qkv4__rope_bf16(do_sb, NH * GD, D, GD, j0 * D, u, S, NH, cos_sb, sin_sb, tf, tab_off,
                               inverse=True, sum_dtype=u_dtype)
                    # dot = sum_d bf16(u*x)  (fp32 sums)
                    ux = nl.ndarray((_qkv4_P_TILE, SF), dtype=qkv.dtype, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=ux, data1=u, data2=xg, op=nl.multiply)
                    dot = nl.ndarray((_qkv4_P_TILE, S * NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=dot, op=nl.add,
                                       data=ux.ap(pattern=[[SF, _qkv4_P_TILE], [D, S * NH], [1, D]], offset=0),
                                       axis=2)
                    # k = bf16(dot * -rstd^2/D)
                    kf = nl.ndarray((_qkv4_P_TILE, S * NH), dtype=qkv.dtype, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=kf, data1=dot, data2=r2m[0:_qkv4_P_TILE, j0 * NH:(j0 + S) * NH],
                                       op=nl.multiply)
                    # kx = bf16(x * k)   (all bf16)
                    kx = nl.ndarray((_qkv4_P_TILE, SF), dtype=qkv.dtype, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=_qkv4__v(kx, SF, F, S, D, NH, 0, D),
                                       data1=_qkv4__v(x_sb, G * F, F, S, D, NH, j0 * F, D),
                                       data2=_qkv4__col_bcast(kf, S * NH, NH, S, NH, 0),
                                       op=nl.multiply)
                    # a = u + kx (fp32)
                    a = nl.ndarray((_qkv4_P_TILE, SF), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=a, data1=u, data2=kx, op=nl.add)
                    # dx = bf16(a * rstd) -> token-major q|k columns
                    if HVd > 0:
                        nisa.tensor_tensor(dst=_qkv4__v(out_sb, G * 3 * C, 3 * C, S, D, HVd, j0 * 3 * C, D),
                                           data1=_qkv4__v(a, SF, F, S, D, HVd, 0, D),
                                           data2=_qkv4__col_bcast(rstd_sb, G * NH, NH, S, HVd, j0 * NH),
                                           op=nl.multiply)
                    for s in range(S):
                        for h in range(HVd, NH):
                            o0 = (j0 + s) * 3 * C + h * D
                            c0 = s * F + h * D
                            cidx = (j0 + s) * NH + h
                            nisa.activation(dst=out_sb[0:_qkv4_P_TILE, o0:o0 + D], op=nl.copy,
                                            data=a[0:_qkv4_P_TILE, c0:c0 + D],
                                            scale=rstd_sb[0:_qkv4_P_TILE, cidx:cidx + 1])

                nisa.dma_copy(dst=dqkv_hbm.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [1, G * 3 * C]],
                                              offset=row0 * 3 * C),
                              src=out_sb)

        return dqkv_hbm

# NKI softcap cross-entropy (training only): softcap + log-softmax + NLL on bf16 logits,
# forward and backward in one streaming pass each.
if _NKI_AVAILABLE:

    _ce2_P_TILE = 128
    _ce2_DEFAULT_CAP = 10.0
    _ce2_DEFAULT_CHUNK = 4096


    # ----------------------------------------------------------------------------
    # helpers (not jitted)
    # ----------------------------------------------------------------------------
    def _ce2_kernel_assert(cond, msg):
        """Trace-time validation with a structured message."""
        # NKI rejects `raise` inside kernels; `assert` is the supported fatal check.
        assert cond, f"[NCC_INKI016] Kernel validation exception: {msg}"


    def _ce2_div_ceil(n, d):
        return (n + d - 1) // d


    def _ce2__program_shard(num_items):
        """Return (first_item, item_count) for this SPMD program."""
        if nl.program_ndim() != 0:
            num_progs = nl.num_programs(axes=0)
            prog_id = nl.program_id(axis=0)
        else:
            num_progs = 1
            prog_id = 0
        per_prog = _ce2_div_ceil(num_items, num_progs)
        first_item = prog_id * per_prog
        item_count = max(0, min(per_prog, num_items - first_item))
        return first_item, item_count


    def _ce2__check_inputs(logits, targets, chunk):
        _ce2_kernel_assert(len(logits.shape) == 2, f"logits must be 2D [N, V], got {tuple(logits.shape)}")
        N, V = logits.shape
        _ce2_kernel_assert(N % _ce2_P_TILE == 0, f"N={N} must be a multiple of {_ce2_P_TILE}")
        _ce2_kernel_assert(V % chunk == 0, f"V={V} must be a multiple of chunk={chunk}")
        _ce2_kernel_assert(N * V < (1 << 31), f"N*V={N * V} overflows the int32 flat offset")
        _ce2_kernel_assert(tuple(targets.shape) == (N,), f"targets must be [{N}], got {tuple(targets.shape)}")
        return N, V


    def _ce2__col_view(t2d, n_cols, col):
        """[128, 1] view of column `col` of a contiguous [128, n_cols] SBUF tile."""
        return t2d.ap(pattern=[[n_cols, _ce2_P_TILE], [1, 1]], offset=col)


    def _ce2__load_tile_major(src_n1, row_base, n_loc, dtype):
        """dst[p, i] = src[row_base + i*128 + p] for a [N] or [N, 1] HBM tensor."""
        dst = nl.ndarray((_ce2_P_TILE, n_loc), dtype=dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=dst, src=src_n1.ap(pattern=[[1, _ce2_P_TILE], [_ce2_P_TILE, n_loc]], offset=row_base))
        return dst


    def _ce2__target_offsets(targets, row_base, n_loc, V):
        """(tgt int32 [128, n_loc], flat int32 [128, n_loc]) with flat = p*V + tgt.

        The flat element offset of logits[row_base + i*128 + p, tgt] is
        (row_base + i*128)*V + flat[p, i].
        """
        tgt = _ce2__load_tile_major(targets, row_base, n_loc, nl.int32)
        base = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(dst=base, pattern=[[0, n_loc]], offset=0, channel_multiplier=V)
        flat = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=flat, data1=tgt, data2=base, op=nl.add)
        return tgt, flat


    def _ce2__flat_target_view(hbm_nv, flat, row_base, n_loc, tile_idx, V):
        """[128, 1] indirect HBM view of x[row_base + tile_idx*128 + p, tgt[p]]."""
        N = hbm_nv.shape[0]
        return hbm_nv.reshape((N * V, 1)).ap(
            pattern=[[1, _ce2_P_TILE], [1, 1]],
            offset=(row_base + tile_idx * _ce2_P_TILE) * V,
            vector_offset=_ce2__col_view(flat, n_loc, tile_idx),
            indirect_dim=0,
        )


    def _ce2__gather_targets(logits, flat, row_base, n_loc, V):
        """z_tgt[p, i] = logits[row_base + i*128 + p, target] (bf16 [128, n_loc])."""
        z_tgt = nl.ndarray((_ce2_P_TILE, n_loc), dtype=logits.dtype, buffer=nl.sbuf)
        for i in range(n_loc):
            nisa.dma_copy(dst=z_tgt[0:_ce2_P_TILE, i:i + 1],
                          src=_ce2__flat_target_view(logits, flat, row_base, n_loc, i, V))
        return z_tgt


    def _ce2__exp_mode_d(dst, src, cap):
        """d = cap*tanh(z/cap) - cap = -2cap / (1 + exp(2z/cap))
        ScalarE exp + one VectorE op."""
        nisa.activation(dst=dst, op=nl.exp, data=src, scale=2.0 / cap)
        nisa.tensor_scalar(dst=dst, data=dst, op0=nl.add, operand0=1.0,
                           op1=nl.divide, operand1=-2.0 * cap, reverse1=True)


    # ----------------------------------------------------------------------------
    # 1. softcap_ce_fwd
    # ----------------------------------------------------------------------------
    @nki.jit
    def softcap_ce_fwd(logits, targets, cap=_ce2_DEFAULT_CAP, chunk=_ce2_DEFAULT_CHUNK, mode="exp"):
        """Per-row softcapped cross-entropy and log-sum-exp.

        Args:
            logits: bf16 [N, V] row-major contiguous.
            targets: int32 [N], values in [0, V).
            cap: softcap constant (trace-time float).
            chunk: V columns per instruction (trace-time int, divides V).
            mode: "exp" (no tanh, no ACT table switches, +1 VectorE pass) or
                "tanh" (v1 numerics, VectorE-free, 2 table switches per tile).

        Returns:
            loss_rows: fp32 [N, 1], lse - c[target].
            lse: fp32 [N, 1], log(sum(exp(c))) with c = cap * tanh(z / cap).
        """
        N, V = _ce2__check_inputs(logits, targets, chunk)
        _ce2_kernel_assert(mode == "exp" or mode == "tanh", f"mode must be 'exp' or 'tanh', got {mode}")
        n_chunks = V // chunk
        cap = float(cap)

        loss_out = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        lse_out = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        first_tile, n_loc = _ce2__program_shard(N // _ce2_P_TILE)
        if n_loc > 0:
            row_base = first_tile * _ce2_P_TILE
            _, flat = _ce2__target_offsets(targets, row_base, n_loc, V)
            z_tgt = _ce2__gather_targets(logits, flat, row_base, n_loc, V)

            neg_cap = nl.ndarray((_ce2_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=neg_cap, value=-cap)
            sums = nl.ndarray((_ce2_P_TILE, n_loc * n_chunks), dtype=nl.float32, buffer=nl.sbuf)

            for tile_idx in range(n_loc):
                row0 = row_base + tile_idx * _ce2_P_TILE
                if mode == "exp":
                    for k in range(n_chunks):
                        col0 = k * chunk
                        z_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                        nisa.dma_copy(dst=z_sb, src=logits[row0:row0 + _ce2_P_TILE, col0:col0 + chunk])
                        d_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                        _ce2__exp_mode_d(d_sb, z_sb, cap)
                        e_junk = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.bfloat16, buffer=nl.sbuf)
                        j = tile_idx * n_chunks + k
                        nisa.activation_reduce(dst=e_junk, op=nl.exp, data=d_sb, reduce_op=nl.add,
                                               reduce_res=sums[0:_ce2_P_TILE, j:j + 1])
                else:
                    # all tanh of this tile first, then all exp: 2 ACT table switches per tile
                    t_tiles = []
                    for k in range(n_chunks):
                        col0 = k * chunk
                        z_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                        nisa.dma_copy(dst=z_sb, src=logits[row0:row0 + _ce2_P_TILE, col0:col0 + chunk])
                        t_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=t_sb, op=nl.tanh, data=z_sb, scale=1.0 / cap)
                        t_tiles.append(t_sb)
                    for k in range(n_chunks):
                        e_junk = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.bfloat16, buffer=nl.sbuf)
                        j = tile_idx * n_chunks + k
                        nisa.activation_reduce(dst=e_junk, op=nl.exp, data=t_tiles[k], reduce_op=nl.add,
                                               reduce_res=sums[0:_ce2_P_TILE, j:j + 1],
                                               bias=neg_cap, scale=cap)

            # ---- batched per-row epilogue over all n_loc tiles ----
            if n_chunks > 1:
                s_tot = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=s_tot, op=nl.add, data=sums.reshape((_ce2_P_TILE, n_loc, n_chunks)),
                                   axis=2, keepdims=False)
            else:
                s_tot = sums

            d_tgt = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            if mode == "exp":
                _ce2__exp_mode_d(d_tgt, z_tgt, cap)
            else:
                nisa.activation(dst=d_tgt, op=nl.tanh, data=z_tgt, scale=1.0 / cap)
                nisa.tensor_scalar(dst=d_tgt, data=d_tgt, op0=nl.multiply, operand0=cap,
                                   op1=nl.subtract, operand1=cap)

            ln_s = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=ln_s, op=nl.log, data=s_tot)
            lse_sb = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=lse_sb, data=ln_s, op0=nl.add, operand0=cap)
            loss_sb = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=loss_sb, data1=ln_s, data2=d_tgt, op=nl.subtract)

            nisa.dma_copy(dst=loss_out.ap(pattern=[[1, _ce2_P_TILE], [_ce2_P_TILE, n_loc]], offset=row_base), src=loss_sb)
            nisa.dma_copy(dst=lse_out.ap(pattern=[[1, _ce2_P_TILE], [_ce2_P_TILE, n_loc]], offset=row_base), src=lse_sb)

        return loss_out, lse_out


    # ----------------------------------------------------------------------------
    # 2. softcap_ce_bwd
    # ----------------------------------------------------------------------------
    @nki.jit
    def softcap_ce_bwd(logits, targets, lse, gscale, cap=_ce2_DEFAULT_CAP, chunk=_ce2_DEFAULT_CHUNK,
                       fixup="scatter"):
        """dlogits = bf16((softmax(c) - onehot(target)) * (1 - t^2) * gscale).

        Args:
            logits: bf16 [N, V] row-major contiguous.
            targets: int32 [N], values in [0, V).
            lse: fp32 [N, 1] from softcap_ce_fwd.
            gscale: fp32 [1], upstream gradient of the mean loss divided by N.
            cap: softcap constant (trace-time float), must match the forward.
            chunk: V columns per instruction (trace-time int, divides V).
            fixup: "scatter" (dense g*p*(1-t^2) + per-tile indirect HBM overwrite of
                the target entry) or "dense" (v1 full-width one-hot compare).

        Returns:
            dlogits: bf16 [N, V] (dtype of logits).
        """
        N, V = _ce2__check_inputs(logits, targets, chunk)
        _ce2_kernel_assert(tuple(lse.shape) == (N, 1), f"lse must be [{N}, 1], got {tuple(lse.shape)}")
        _ce2_kernel_assert(tuple(gscale.shape) == (1,), f"gscale must be [1], got {tuple(gscale.shape)}")
        _ce2_kernel_assert(fixup == "scatter" or fixup == "dense", f"fixup must be 'scatter' or 'dense', got {fixup}")
        n_chunks = V // chunk
        cap = float(cap)

        dz_out = nl.ndarray((N, V), dtype=logits.dtype, buffer=nl.shared_hbm)

        first_tile, n_loc = _ce2__program_shard(N // _ce2_P_TILE)
        if n_loc > 0:
            row_base = first_tile * _ce2_P_TILE
            g_col = nl.ndarray((_ce2_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=g_col, src=gscale.ap(pattern=[[0, _ce2_P_TILE], [1, 1]], offset=0))

            tgt, flat = _ce2__target_offsets(targets, row_base, n_loc, V)
            lse_all = _ce2__load_tile_major(lse, row_base, n_loc, nl.float32)
            neg_lse = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=neg_lse, data=lse_all, op0=nl.multiply, operand0=-1.0)

            if fixup == "scatter":
                # target entries, all tiles at once: fix = bf16((g - g t^2) * (p - 1))
                z_tgt = _ce2__gather_targets(logits, flat, row_base, n_loc, V)
                t_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=t_t, op=nl.tanh, data=z_tgt, scale=1.0 / cap)
                x_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=x_t, data=t_t, op0=nl.multiply, operand0=cap,
                                          op1=nl.add, operand1=neg_lse)
                pm1 = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=pm1, op=nl.exp, data=x_t)
                nisa.tensor_scalar(dst=pm1, data=pm1, op0=nl.subtract, operand0=1.0)
                w_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=w_t, data=t_t, op0=nl.multiply, operand0=g_col,
                                          op1=nl.multiply, operand1=t_t)
                fix = nl.ndarray((_ce2_P_TILE, n_loc), dtype=logits.dtype, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=fix, data=w_t, op0=nl.subtract, operand0=g_col,
                                          reverse0=True, op1=nl.multiply, operand1=pm1)
            else:
                iota_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                nisa.iota(dst=iota_sb, pattern=[[1, chunk]], offset=0, channel_multiplier=0)
                tgt_f = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=tgt_f, src=tgt)
                tgt_sh = []
                for k in range(n_chunks):
                    sh = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=sh, data=tgt_f, op0=nl.subtract, operand0=float(k * chunk))
                    tgt_sh.append(sh)

            for tile_idx in range(n_loc):
                row0 = row_base + tile_idx * _ce2_P_TILE
                bias = _ce2__col_view(neg_lse, n_loc, tile_idx)

                # ScalarE: all tanh of this tile, then all exp (2 table switches per tile)
                t_tiles = []
                for k in range(n_chunks):
                    col0 = k * chunk
                    z_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=z_sb, src=logits[row0:row0 + _ce2_P_TILE, col0:col0 + chunk])
                    t_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=t_sb, op=nl.tanh, data=z_sb, scale=1.0 / cap)
                    t_tiles.append(t_sb)
                p_tiles = []
                for k in range(n_chunks):
                    p_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=p_sb, op=nl.exp, data=t_tiles[k], bias=bias, scale=cap)
                    p_tiles.append(p_sb)

                for k in range(n_chunks):
                    col0 = k * chunk
                    t_sb = t_tiles[k]
                    p_sb = p_tiles[k]
                    # VectorE: w = (t * g) * t (in place; tensor_scalar square is gen4-only)
                    nisa.scalar_tensor_tensor(dst=t_sb, data=t_sb, op0=nl.multiply, operand0=g_col,
                                              op1=nl.multiply, operand1=t_sb)
                    dz_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                    if fixup == "scatter":
                        # dz = (g - g t^2) * p
                        nisa.scalar_tensor_tensor(dst=dz_sb, data=t_sb, op0=nl.subtract, operand0=g_col,
                                                  reverse0=True, op1=nl.multiply, operand1=p_sb)
                    else:
                        # q = onehot - p (in place), dz = (g t^2 - g) * q
                        nisa.scalar_tensor_tensor(dst=p_sb, data=iota_sb, op0=nl.equal,
                                                  operand0=_ce2__col_view(tgt_sh[k], n_loc, tile_idx),
                                                  op1=nl.subtract, operand1=p_sb)
                        nisa.scalar_tensor_tensor(dst=dz_sb, data=t_sb, op0=nl.subtract, operand0=g_col,
                                                  op1=nl.multiply, operand1=p_sb)
                    nisa.dma_copy(dst=dz_out[row0:row0 + _ce2_P_TILE, col0:col0 + chunk], src=dz_sb)

                if fixup == "scatter":
                    # overwrite dz[row, target] (must follow this tile's dense store: HBM WAW)
                    nisa.dma_copy(dst=_ce2__flat_target_view(dz_out, flat, row_base, n_loc, tile_idx, V),
                                  src=fix[0:_ce2_P_TILE, tile_idx:tile_idx + 1])

        return dz_out

# softcap_ce_bwd with hardware-DGE bulk transfers (bitwise-identical output), run at 2048-column chunks.
if _NKI_AVAILABLE:

    @nki.jit
    def softcap_ce_bwd3(logits, targets, lse, gscale, cap=_ce2_DEFAULT_CAP, chunk=_ce2_DEFAULT_CHUNK,
                       fixup="scatter"):
        """dlogits = bf16((softmax(c) - onehot(target)) * (1 - t^2) * gscale).

        Args:
            logits: bf16 [N, V] row-major contiguous.
            targets: int32 [N], values in [0, V).
            lse: fp32 [N, 1] from softcap_ce_fwd.
            gscale: fp32 [1], upstream gradient of the mean loss divided by N.
            cap: softcap constant (trace-time float), must match the forward.
            chunk: V columns per instruction (trace-time int, divides V).
            fixup: "scatter" (dense g*p*(1-t^2) + per-tile indirect HBM overwrite of
                the target entry) or "dense" (v1 full-width one-hot compare).

        Returns:
            dlogits: bf16 [N, V] (dtype of logits).
        """
        N, V = _ce2__check_inputs(logits, targets, chunk)
        _ce2_kernel_assert(tuple(lse.shape) == (N, 1), f"lse must be [{N}, 1], got {tuple(lse.shape)}")
        _ce2_kernel_assert(tuple(gscale.shape) == (1,), f"gscale must be [1], got {tuple(gscale.shape)}")
        _ce2_kernel_assert(fixup == "scatter" or fixup == "dense", f"fixup must be 'scatter' or 'dense', got {fixup}")
        n_chunks = V // chunk
        cap = float(cap)

        dz_out = nl.ndarray((N, V), dtype=logits.dtype, buffer=nl.shared_hbm)

        first_tile, n_loc = _ce2__program_shard(N // _ce2_P_TILE)
        if n_loc > 0:
            row_base = first_tile * _ce2_P_TILE
            g_col = nl.ndarray((_ce2_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=g_col, src=gscale.ap(pattern=[[0, _ce2_P_TILE], [1, 1]], offset=0))

            tgt, flat = _ce2__target_offsets(targets, row_base, n_loc, V)
            lse_all = _ce2__load_tile_major(lse, row_base, n_loc, nl.float32)
            neg_lse = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=neg_lse, data=lse_all, op0=nl.multiply, operand0=-1.0)

            if fixup == "scatter":
                # target entries, all tiles at once: fix = bf16((g - g t^2) * (p - 1))
                z_tgt = _ce2__gather_targets(logits, flat, row_base, n_loc, V)
                t_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=t_t, op=nl.tanh, data=z_tgt, scale=1.0 / cap)
                x_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=x_t, data=t_t, op0=nl.multiply, operand0=cap,
                                          op1=nl.add, operand1=neg_lse)
                pm1 = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=pm1, op=nl.exp, data=x_t)
                nisa.tensor_scalar(dst=pm1, data=pm1, op0=nl.subtract, operand0=1.0)
                w_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=w_t, data=t_t, op0=nl.multiply, operand0=g_col,
                                          op1=nl.multiply, operand1=t_t)
                fix = nl.ndarray((_ce2_P_TILE, n_loc), dtype=logits.dtype, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=fix, data=w_t, op0=nl.subtract, operand0=g_col,
                                          reverse0=True, op1=nl.multiply, operand1=pm1)
            else:
                iota_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                nisa.iota(dst=iota_sb, pattern=[[1, chunk]], offset=0, channel_multiplier=0)
                tgt_f = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=tgt_f, src=tgt)
                tgt_sh = []
                for k in range(n_chunks):
                    sh = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=sh, data=tgt_f, op0=nl.subtract, operand0=float(k * chunk))
                    tgt_sh.append(sh)

            for tile_idx in range(n_loc):
                row0 = row_base + tile_idx * _ce2_P_TILE
                bias = _ce2__col_view(neg_lse, n_loc, tile_idx)

                # ScalarE: all tanh of this tile, then all exp (2 table switches per tile)
                t_tiles = []
                for k in range(n_chunks):
                    col0 = k * chunk
                    z_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=z_sb, src=logits[row0:row0 + _ce2_P_TILE, col0:col0 + chunk])
                    t_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=t_sb, op=nl.tanh, data=z_sb, scale=1.0 / cap)
                    t_tiles.append(t_sb)
                p_tiles = []
                for k in range(n_chunks):
                    p_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=p_sb, op=nl.exp, data=t_tiles[k], bias=bias, scale=cap)
                    p_tiles.append(p_sb)

                for k in range(n_chunks):
                    col0 = k * chunk
                    t_sb = t_tiles[k]
                    p_sb = p_tiles[k]
                    # VectorE: w = (t * g) * t (in place; tensor_scalar square is gen4-only)
                    nisa.scalar_tensor_tensor(dst=t_sb, data=t_sb, op0=nl.multiply, operand0=g_col,
                                              op1=nl.multiply, operand1=t_sb)
                    dz_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                    if fixup == "scatter":
                        # dz = (g - g t^2) * p
                        nisa.scalar_tensor_tensor(dst=dz_sb, data=t_sb, op0=nl.subtract, operand0=g_col,
                                                  reverse0=True, op1=nl.multiply, operand1=p_sb)
                    else:
                        # q = onehot - p (in place), dz = (g t^2 - g) * q
                        nisa.scalar_tensor_tensor(dst=p_sb, data=iota_sb, op0=nl.equal,
                                                  operand0=_ce2__col_view(tgt_sh[k], n_loc, tile_idx),
                                                  op1=nl.subtract, operand1=p_sb)
                        nisa.scalar_tensor_tensor(dst=dz_sb, data=t_sb, op0=nl.subtract, operand0=g_col,
                                                  op1=nl.multiply, operand1=p_sb)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dz_out[row0:row0 + _ce2_P_TILE, col0:col0 + chunk], src=dz_sb)

                if fixup == "scatter":
                    # overwrite dz[row, target] (must follow this tile's dense store: HBM WAW)
                    nisa.dma_copy(dst=_ce2__flat_target_view(dz_out, flat, row_base, n_loc, tile_idx, V),
                                  src=fix[0:_ce2_P_TILE, tile_idx:tile_idx + 1])

        return dz_out

class _QkvRopeNorm(torch.autograd.Function):
    """[N, 3C] QKV GEMM output -> RoPE'd, QK-normed q, k and v, each [B, H, T, D]."""

    @staticmethod
    def forward(ctx, qkv, cos2d, sin2d):
        q, k, v, rstd = qkv_rope_norm_fwd[2](qkv, cos2d, sin2d)
        ctx.save_for_backward(qkv, cos2d, sin2d, rstd)
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        qkv, cos2d, sin2d, rstd = ctx.saved_tensors
        dqkv = qkv_rope_norm_bwd[2](dq.contiguous(), dk.contiguous(), dv.contiguous(),
                                    qkv, cos2d, sin2d, rstd)
        return dqkv, None, None


if _NKI_AVAILABLE:

    # Fused LM head forward: logits = xn @ W^T (bf16 out) and the softcapped log-sum-exp,
    # with the ScalarE/VectorE epilogue overlapping the TensorE GEMM instead of re-reading
    # 1 GiB of logits in a separate cross-entropy pass.
    _HD_P = 128
    _HD_NC = 512          # vocab columns per PSUM tile (one fp32 bank)
    _HD_VB = 2048         # vocab columns per resident W^T block
    _HD_TB = 16           # token tiles per resident x^T block

    @nki.jit
    def head_ce_fwd(xn, wT, cap=10.0):
        """Raw bf16 logits and lse of cap*tanh(logits/cap) for RMS-normed tokens.

        Args:
            xn: bf16 [N, C] normed hidden states, N a multiple of 128 * TB * programs.
            wT: bf16 [C, V] transposed head weight, C a multiple of 128, V of VB.
            cap: softcap constant.

        Returns:
            logits: bf16 [N, V] raw GEMM output (consumed by softcap_ce_bwd).
            lse: fp32 [N, 1] log(sum(exp(cap * tanh(logits / cap)))).
        """
        N, C = xn.shape
        V = wT.shape[1]
        KB = C // _HD_P
        cap = float(cap)
        logits = nl.ndarray((N, V), dtype=xn.dtype, buffer=nl.shared_hbm)
        lse = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = N // npr
        n_sb = per // (_HD_P * _HD_TB)
        n_vb = V // _HD_VB
        n_nc = _HD_VB // _HD_NC
        n_cols = n_vb * n_nc
        bias_d = nl.ndarray((_HD_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=bias_d, value=-cap)
        for sb in range(n_sb):
            t0 = pid * per + sb * _HD_TB * _HD_P
            xT = nl.ndarray((_HD_P, KB, _HD_TB * _HD_P), dtype=xn.dtype, buffer=nl.sbuf)
            for ti in range(_HD_TB):
                xs = nl.ndarray((_HD_P, C), dtype=xn.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs,
                              src=xn[t0 + ti * _HD_P:t0 + (ti + 1) * _HD_P, 0:C])
                for g0 in range(0, KB, 8):
                    m = min(8, KB - g0)
                    tp = nl.ndarray((_HD_P, 8, _HD_P), dtype=xn.dtype, buffer=nl.psum)
                    for i in range(m):
                        nisa.nc_transpose(dst=tp[0:_HD_P, i, 0:_HD_P],
                                          data=xs[0:_HD_P, (g0 + i) * _HD_P:(g0 + i + 1) * _HD_P],
                                          engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=xT[0:_HD_P, g0:g0 + m, ti * _HD_P:(ti + 1) * _HD_P],
                                     src=tp[0:_HD_P, 0:m, 0:_HD_P], engine=nisa.vector_engine)
            sums = nl.ndarray((_HD_P, _HD_TB * n_cols), dtype=nl.float32, buffer=nl.sbuf)
            for vb in range(n_vb):
                wblk = nl.ndarray((_HD_P, KB, _HD_VB), dtype=wT.dtype, buffer=nl.sbuf)
                for kb in range(KB):
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wblk[0:_HD_P, kb, 0:_HD_VB],
                                  src=wT[kb * _HD_P:(kb + 1) * _HD_P, vb * _HD_VB:(vb + 1) * _HD_VB])
                for ti in range(_HD_TB):
                    row0 = t0 + ti * _HD_P
                    zb = nl.ndarray((_HD_P, _HD_VB), dtype=xn.dtype, buffer=nl.sbuf)
                    tt = nl.ndarray((_HD_P, _HD_VB), dtype=nl.float32, buffer=nl.sbuf)
                    for nc in range(n_nc):
                        ps = nl.ndarray((_HD_P, _HD_NC), dtype=nl.float32, buffer=nl.psum)
                        for kb in range(KB):
                            nisa.nc_matmul(dst=ps, stationary=xT[0:_HD_P, kb, ti * _HD_P:(ti + 1) * _HD_P],
                                           moving=wblk[0:_HD_P, kb, nc * _HD_NC:(nc + 1) * _HD_NC],
                                           accumulate=kb > 0)
                        c0 = nc * _HD_NC
                        nisa.tensor_copy(dst=zb[0:_HD_P, c0:c0 + _HD_NC], src=ps, engine=nisa.vector_engine)
                        nisa.activation(dst=tt[0:_HD_P, c0:c0 + _HD_NC], op=nl.tanh, data=ps, scale=1.0 / cap)
                    # all tanh of this block first, then all exp: two ScalarE table switches per block
                    for nc in range(n_nc):
                        c0 = nc * _HD_NC
                        junk = nl.ndarray((_HD_P, _HD_NC), dtype=nl.bfloat16, buffer=nl.sbuf)
                        col = ti * n_cols + vb * n_nc + nc
                        nisa.activation_reduce(dst=junk, op=nl.exp, data=tt[0:_HD_P, c0:c0 + _HD_NC],
                                               reduce_op=nl.add, reduce_res=sums[0:_HD_P, col:col + 1],
                                               bias=bias_d, scale=cap)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge,
                                  dst=logits[row0:row0 + _HD_P, vb * _HD_VB:(vb + 1) * _HD_VB], src=zb)
            s_tot = nl.ndarray((_HD_P, _HD_TB), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=s_tot, op=nl.add, data=sums.reshape((_HD_P, _HD_TB, n_cols)),
                               axis=2, keepdims=False)
            ln_s = nl.ndarray((_HD_P, _HD_TB), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=ln_s, op=nl.log, data=s_tot)
            nisa.tensor_scalar(dst=ln_s, data=ln_s, op0=nl.add, operand0=cap)
            nisa.dma_copy(dst=lse.ap(pattern=[[1, _HD_P], [_HD_P, _HD_TB]], offset=t0), src=ln_s)
        return logits, lse

def _head_prep(x: torch.Tensor, weight: torch.Tensor):
    """Normed bf16 tokens [N, C] and the transposed bf16 head weight [C, V]."""
    xn = norm(x).reshape(-1, x.size(-1))
    return xn, weight.to(x.dtype).t().contiguous()


def _head_loss(logits: torch.Tensor, lse: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """mean(lse - cap*tanh(z_target/cap)) from the fused forward's outputs."""
    z = logits.gather(1, targets.reshape(-1, 1).long()).float()
    return (lse - LOGIT_SOFTCAP * torch.tanh(z / LOGIT_SOFTCAP)).mean()


HEAD_BWD_ROW_BLOCK = 0   # >0: contract the head GEMMs in row blocks of this size (fp32 partial sums)


def _head_bwd(dz: torch.Tensor, x: torch.Tensor, weight: torch.Tensor):
    """Head dgrad/wgrad and the weight-free RMSNorm backward, as one compiled graph."""
    c = x.size(-1)
    xf = x.reshape(-1, c)
    xn = norm(xf)
    rows, blk = dz.shape[0], HEAD_BWD_ROW_BLOCK
    if blk and rows > blk and rows % blk == 0:
        w = weight.to(dz.dtype)
        dxn = torch.cat([(dz[i:i + blk] @ w).float() for i in range(0, rows, blk)])
        dw = None
        for i in range(0, rows, blk):
            part = (dz[i:i + blk].t() @ xn[i:i + blk]).float()
            dw = part if dw is None else dw + part
    else:
        dxn = (dz @ weight.to(dz.dtype)).float()
        dw = (dz.t() @ xn).float()
    x32 = xf.float()
    eps = torch.finfo(x.dtype).eps          # F.rms_norm's default for this input dtype
    r = torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps)
    y = x32 * r
    dx = r * (dxn - y * (dxn * y).mean(-1, keepdim=True))
    return dx.to(x.dtype).view_as(x), dw


class _HeadCE(torch.autograd.Function):
    """mean softcapped CE of lm_head(norm(x)): fused NKI GEMM + log-sum-exp forward."""

    @staticmethod
    def forward(ctx, x, weight, targets):
        xn, wT = _compiled("head_prep", _head_prep)(x, weight)
        logits, lse = head_ce_fwd[2](xn, wT, LOGIT_SOFTCAP)
        t32 = targets.reshape(-1).to(torch.int32)
        ctx.save_for_backward(logits, t32, lse, x, weight)
        return _compiled("head_loss", _head_loss)(logits, lse, t32)

    @staticmethod
    def backward(ctx, gout):
        logits, t32, lse, x, weight = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        dz = softcap_ce_bwd3[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)
        dx, dw = _compiled("head_bwd", _head_bwd)(dz, x, weight)
        return dx, dw, None


class _SoftcapCE(torch.autograd.Function):
    """mean(cross_entropy(LOGIT_SOFTCAP * tanh(logits / LOGIT_SOFTCAP), targets))."""

    @staticmethod
    def forward(ctx, logits, targets):
        loss_rows, lse = softcap_ce_fwd[2](logits, targets, LOGIT_SOFTCAP, mode="tanh")
        ctx.save_for_backward(logits, targets, lse)
        return loss_rows.mean()

    @staticmethod
    def backward(ctx, gout):
        logits, targets, lse = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        return softcap_ce_bwd[2](logits, targets, lse, gscale, LOGIT_SOFTCAP), None



# NKI causal attention forward + backward (training only), specialised for this model.
# Forward: QK-norm bounds |scale * q.k| <= QK_SOFTMAX_GAIN * sqrt(head_dim) (~17), so exp() needs
# no running max. Scores are built transposed (keys on partitions) so P^T feeds the PV matmul
# directly, and a ones column appended to V returns the softmax row sums from the same matmul.
# Backward: nkilib attention_bwd's math re-laid-out for the natural [B,H,S,D] layout -- every
# layout conversion happens inside the kernel (DMA-transposed loads, one transpose per output
# tile), none as HBM copies. Measured per layer at B32/H8/S1024/D128: ~7.6 vs 10.95 ms sdpa
# (forward packs 3 accumulators per PSUM bank; backward accumulates dQ per group in PSUM).
if _NKI_AVAILABLE:

    _FA_P = 128


    def _fa_store_T(dst_hbm, acc, offset, n_tiles, D, mult, dtype):
        """Write acc^T (acc is fp32 [D, n_tiles*_FA_P]) scaled by mult into natural rows of dst_hbm."""
        acc_bf = nl.ndarray((D, n_tiles * _FA_P), dtype=dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=acc_bf, data=acc, op0=nl.multiply, operand0=mult)
        out = nl.ndarray((_FA_P, n_tiles * D), dtype=dtype, buffer=nl.sbuf)
        for g4 in range((n_tiles + 3) // 4):
            m = min(4, n_tiles - g4 * 4)
            tp = nl.ndarray((_FA_P, 4 * D), dtype=dtype, buffer=nl.psum)
            for j in range(m):
                t = g4 * 4 + j
                nisa.nc_transpose(dst=tp[0:_FA_P, j * D:(j + 1) * D], data=acc_bf[0:D, t * _FA_P:(t + 1) * _FA_P])
            nisa.tensor_copy(dst=out[0:_FA_P, g4 * 4 * D:(g4 * 4 + m) * D], src=tp[0:_FA_P, 0:m * D])
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dst_hbm.ap(pattern=[[D, _FA_P], [_FA_P * D, n_tiles], [1, D]], offset=offset), src=out)


    @nki.jit
    def fa_attn_fwd(q, k, v, scale):
        BH, S, D = q.shape
        NT = S // _FA_P
        o_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        lse_hbm = nl.ndarray((BH, S), dtype=nl.float32, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid = nl.program_id(axis=0)
            npr = nl.num_programs(axes=0)
        else:
            pid = 0
            npr = 1
        per = BH // npr
        for hi in nl.affine_range(per):
            h = pid * per + hi
            base = h * S * D
            # Q^T / K^T [D, S] straight from HBM via DMA transpose (no TensorE transposes).
            qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_transpose(dst=qT[0:D, 0:S], src=q[h, 0:S, 0:D])
            nisa.dma_transpose(dst=kT[0:D, 0:S], src=k[h, 0:S, 0:D])
            v_aug = nl.ndarray((_FA_P, NT, D + 1), dtype=q.dtype, buffer=nl.sbuf)
            nisa.memset(dst=v_aug[0:_FA_P, 0:NT, D:D + 1], value=1.0)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=v_aug[0:_FA_P, 0:NT, 0:D], src=v.ap(pattern=[[D, _FA_P], [_FA_P * D, NT], [1, D]], offset=base))
            # Output accumulators packed 3 query tiles per PSUM bank: [_FA_P, 3*(D+1)] fp32 <= 2 KB.
            SLOT = D + 1
            n_banks = (NT + 2) // 3
            acc = []
            for bk in range(n_banks):
                a_t = nl.ndarray((_FA_P, 3 * SLOT), dtype=nl.float32, buffer=nl.psum)
                nisa.memset(dst=a_t, value=0.0)
                acc.append(a_t)
            for kt in range(NT):
                q0 = kt * _FA_P
                width = S - q0
                pT = nl.ndarray((_FA_P, width), dtype=q.dtype, buffer=nl.sbuf)
                n_chunks = (width + 511) // 512
                for ci in range(n_chunks):
                    c0 = ci * 512
                    w = min(512, width - c0)
                    st = nl.ndarray((_FA_P, w), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=st, stationary=kT[0:D, q0:q0 + _FA_P], moving=qT[0:D, q0 + c0:q0 + c0 + w])
                    nisa.activation(dst=pT[0:_FA_P, c0:c0 + w], op=nl.exp, data=st, scale=scale)
                nisa.affine_select(dst=pT[0:_FA_P, 0:_FA_P], pattern=[[1, _FA_P]], channel_multiplier=-1,
                                   on_true_tile=pT[0:_FA_P, 0:_FA_P], on_false_value=0.0,
                                   cmp_op=nl.greater_equal, offset=0)
                for qt in range(kt, NT):
                    f0 = (qt - kt) * _FA_P
                    bk = qt // 3
                    j = qt % 3
                    nisa.nc_matmul(dst=acc[bk][0:_FA_P, j * SLOT:(j + 1) * SLOT], stationary=pT[0:_FA_P, f0:f0 + _FA_P],
                                   moving=v_aug[0:_FA_P, kt, 0:D + 1])
            o_bf = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
            lse_sb = nl.ndarray((_FA_P, NT), dtype=nl.float32, buffer=nl.sbuf)
            for bk in range(n_banks):
                n = min(3, NT - bk * 3)
                acc_sb = nl.ndarray((_FA_P, 3 * SLOT), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=acc_sb[0:_FA_P, 0:n * SLOT], src=acc[bk][0:_FA_P, 0:n * SLOT])
                sums = acc_sb.ap(pattern=[[3 * SLOT, _FA_P], [SLOT, n]], offset=D)
                rs = nl.ndarray((_FA_P, n), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=rs, data=sums)
                nisa.activation(dst=lse_sb[0:_FA_P, bk * 3:bk * 3 + n], op=nl.log, data=sums)
                nisa.tensor_tensor(dst=o_bf.ap(pattern=[[NT * D, _FA_P], [D, n], [1, D]], offset=bk * 3 * D),
                                   data1=acc_sb.ap(pattern=[[3 * SLOT, _FA_P], [SLOT, n], [1, D]], offset=0),
                                   data2=rs.ap(pattern=[[n, _FA_P], [1, n], [0, D]], offset=0),
                                   op=nl.multiply)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_hbm.ap(pattern=[[D, _FA_P], [_FA_P * D, NT], [1, D]], offset=base), src=o_bf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=lse_hbm.ap(pattern=[[1, _FA_P], [_FA_P, NT]], offset=h * S), src=lse_sb)
        return o_hbm, lse_hbm


    @nki.jit
    def fa_attn_bwd(q, k, v, o, dy, lse, scale):
        """dq, dk, dv [BH,S,D] for causal attention, all tensors in the natural [BH,S,D] layout.

        nkilib attention_bwd's math and orientation, with every layout conversion moved into the
        kernel: transposed operands are DMA-transposed on load, natural operands load directly, the
        dO.O row sum needs no transpose, and each output tile is transposed once before its store.
        """
        BH, S, D = q.shape
        NQ = S // _FA_P
        KT = 512
        NK = S // KT
        QG = 4
        NB = KT // _FA_P
        dq_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dk_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dv_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid = nl.program_id(axis=0)
            npr = nl.num_programs(axes=0)
        else:
            pid = 0
            npr = 1
        per = BH // npr
        nat = [[D, _FA_P], [_FA_P * D, NQ], [1, D]]
        for hi in nl.affine_range(per):
            h = pid * per + hi
            base = h * S * D
            qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            vT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            dyT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_transpose(dst=qT[0:D, 0:S], src=q[h, 0:S, 0:D])
            nisa.dma_transpose(dst=kT[0:D, 0:S], src=k[h, 0:S, 0:D])
            nisa.dma_transpose(dst=vT[0:D, 0:S], src=v[h, 0:S, 0:D])
            nisa.dma_transpose(dst=dyT[0:D, 0:S], src=dy[h, 0:S, 0:D])
            k_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            q_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            dy_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            o_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=k_nat, src=k.ap(pattern=nat, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=q_nat, src=q.ap(pattern=nat, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dy_nat, src=dy.ap(pattern=nat, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_nat, src=o.ap(pattern=nat, offset=base))
            neg_lse = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=neg_lse, src=lse.ap(pattern=[[1, _FA_P], [_FA_P, NQ]], offset=h * S))
            nisa.tensor_scalar(dst=neg_lse, data=neg_lse, op0=nl.multiply, operand0=-1.0)
            prod = nl.ndarray((_FA_P, NQ * D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=dy_nat, data2=o_nat, op=nl.multiply)
            delta = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=delta, op=nl.add, data=prod.ap(pattern=[[NQ * D, _FA_P], [D, NQ], [1, D]], offset=0), axis=2)
            dk_acc = nl.ndarray((D, S), dtype=nl.float32, buffer=nl.sbuf)
            dv_acc = nl.ndarray((D, S), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=dk_acc, value=0.0)
            nisa.memset(dst=dv_acc, value=0.0)
            for g in range(NQ // QG):
                # dQ^T for the whole query group accumulates in one PSUM bank across all key tiles.
                dq_ps = nl.ndarray((D, QG * _FA_P), dtype=nl.float32, buffer=nl.psum)
                nisa.memset(dst=dq_ps, value=0.0)
                for kt in range(NK):
                    req = []
                    for i in range(QG):
                        req.append((g * QG + i + 1) * _FA_P - 1 >= kt * KT)
                    n_req = 0
                    for i in range(QG):
                        if req[i]:
                            n_req += 1
                    if n_req == 0:
                        continue
                    Ps = []
                    dSs = []
                    for i in range(QG):
                        if not req[i]:
                            Ps.append(None)
                            dSs.append(None)
                            continue
                        qt = g * QG + i
                        s_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=s_ps, stationary=qT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=kT[0:D, kt * KT:(kt + 1) * KT])
                        p_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.activation(dst=p_sb, op=nl.exp, data=s_ps, bias=neg_lse[0:_FA_P, qt:qt + 1], scale=scale)
                        if qt * _FA_P < kt * KT + KT - 1:
                            nisa.affine_select(dst=p_sb, pattern=[[-1, KT]], channel_multiplier=1,
                                               on_true_tile=p_sb, on_false_value=0.0,
                                               cmp_op=nl.greater_equal, offset=qt * _FA_P - kt * KT)
                        dp_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dp_ps, stationary=dyT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=vT[0:D, kt * KT:(kt + 1) * KT])
                        ds_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=ds_sb, data=dp_ps, op0=nl.subtract, operand0=delta[0:_FA_P, qt:qt + 1],
                                                  op1=nl.multiply, operand1=p_sb)
                        Ps.append(p_sb)
                        dSs.append(ds_sb)
                    # dV^T, dK^T [D, KT] += dO_q^T P_q, Q_q^T dS_q  (stationary natural [q, D], moving [q, KT])
                    dv_ps = nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum)
                    dk_ps = nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum)
                    first = True
                    for i in range(QG):
                        if not req[i]:
                            continue
                        qt = g * QG + i
                        nisa.nc_matmul(dst=dv_ps, stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=Ps[i], accumulate=not first)
                        nisa.nc_matmul(dst=dk_ps, stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=dSs[i], accumulate=not first)
                        first = False
                    nisa.tensor_tensor(dst=dv_acc[0:D, kt * KT:(kt + 1) * KT], data1=dv_acc[0:D, kt * KT:(kt + 1) * KT], data2=dv_ps, op=nl.add)
                    nisa.tensor_tensor(dst=dk_acc[0:D, kt * KT:(kt + 1) * KT], data1=dk_acc[0:D, kt * KT:(kt + 1) * KT], data2=dk_ps, op=nl.add)
                    # dQ^T [D, QG*_FA_P] += K_kb^T dS^T: one wide matmul per 128-key subtile over all
                    # QG query tiles; causally skipped tiles get zeroed dS^T columns so it stays exact.
                    for kb in range(NB):
                        kg = kt * NB + kb
                        dsT_ps = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.psum)
                        for i in range(QG):
                            if req[i]:
                                nisa.nc_transpose(dst=dsT_ps[0:_FA_P, i * _FA_P:(i + 1) * _FA_P], data=dSs[i][0:_FA_P, kb * _FA_P:(kb + 1) * _FA_P])
                        dsT = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.sbuf)
                        if n_req < QG:
                            n_lead = QG - n_req
                            nisa.memset(dst=dsT[0:_FA_P, 0:n_lead * _FA_P], value=0.0)
                            nisa.tensor_copy(dst=dsT[0:_FA_P, n_lead * _FA_P:QG * _FA_P], src=dsT_ps[0:_FA_P, n_lead * _FA_P:QG * _FA_P])
                        else:
                            nisa.tensor_copy(dst=dsT, src=dsT_ps)
                        nisa.nc_matmul(dst=dq_ps, stationary=k_nat[0:_FA_P, kg * D:(kg + 1) * D], moving=dsT)
                _fa_store_T(dq_hbm, dq_ps, base + g * QG * _FA_P * D, QG, D, scale, q.dtype)
            _fa_store_T(dk_hbm, dk_acc, base, NQ, D, scale, q.dtype)
            _fa_store_T(dv_hbm, dv_acc, base, NQ, D, 1.0, q.dtype)
        return dq_hbm, dk_hbm, dv_hbm


class _FastAttention(torch.autograd.Function):
    """Causal attention on [B, H, S, D] via the NKI kernels above
    returns o [B, H, S, D]."""

    @staticmethod
    def forward(ctx, q, k, v, scale):
        b, h, s, d = q.shape
        # exp() without a running max is safe only for bounded logits (fp32 exp overflows at ~88).
        assert scale * d <= 60.0, f"logit bound {scale * d} too large for max-free softmax"
        q3, k3, v3 = (t.contiguous().view(b * h, s, d) for t in (q, k, v))
        o, lse = fa_attn_fwd[2](q3, k3, v3, scale)
        ctx.scale = scale
        ctx.save_for_backward(q3, k3, v3, o, lse)
        return o.view(b, h, s, d)

    @staticmethod
    def backward(ctx, dout):
        q3, k3, v3, o, lse = ctx.saved_tensors
        b, h, s, d = dout.shape
        dq, dk, dv = fa_attn_bwd[2](q3, k3, v3, o, dout.contiguous().view(b * h, s, d), lse, ctx.scale)
        return dq.view(b, h, s, d), dk.view(b, h, s, d), dv.view(b, h, s, d), None


# FP8 MLP forward (training only). Trainium2 TensorE runs FP8 matmuls in double-row mode at
# 2x the bf16 rate; a standalone GEMM on the MLP shape measured 188.7 vs 91.5 TF/s compiled.
# Scaling: the MLP input is RMS-normed, so |x| <= sqrt(C) and a static x6 scale bounds it by
# 6 * sqrt(1536) = 235 < 240 (e4m3 max; x7 sufficed at width 1024, 224); W1/W2 use per-tensor
# scales; a = relu(h)^2 uses an exact per-token scale (row max), which factors out of the second
# GEMM's contraction. The backward stays bf16.
if _NKI_AVAILABLE:

    _M8_P = 128
    _M8_X_SCALE = 6.0
    _M8_F8 = nl.float8_e4m3

    @nki.jit
    def mlp8_fwd(x, resid, w1, w2, scales):
        M, C = x.shape  # C = 1024
        H = w1.shape[0]  # 3072
        KB = C // _M8_P  # 8 contraction blocks for GEMM1
        HB = H // _M8_P  # 24 contraction blocks for GEMM2
        y = nl.ndarray((M, C), dtype=x.dtype, buffer=nl.shared_hbm)
        r_out = nl.ndarray((M, H), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr

        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))

        # Weights -> transposed fp8 in SBUF via TensorE transposes (bf16-exact), scaled on eviction.
        w1t = nl.ndarray(
            (_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf
        )  # [k, kb, n] = W1[n, kb*128+k]
        for nt in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nt * _M8_P : (nt + 1) * _M8_P, 0:C]
            )
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w1.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w1t[0:_M8_P, g0 : g0 + m, nt * _M8_P : (nt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 0:1],
                )
        w2t = nl.ndarray(
            (_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf
        )  # [n, nb, j] = W2[j, nb*128+n]
        for jt in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jt * _M8_P : (jt + 1) * _M8_P, 0:H]
            )
            # Groups of at most 8 blocks; the tail group covers HB % 8 (36 = 4 x 8 + 4 at width 1536).
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w2.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w2t[0:_M8_P, g0 : g0 + m, jt * _M8_P : (jt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 2:3],
                )

        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            xs = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0 : m0 + _M8_P, 0:C])
            rs_in = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=rs_in, src=resid[m0 : m0 + _M8_P, 0:C]
            )
            # x^T in fp8
            xt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpx[0:_M8_P, i, 0:_M8_P],
                        data=xs[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(dst=xt[0:_M8_P, g0 : g0 + m, 0:_M8_P], op=nl.copy,
                                data=tpx[0:_M8_P, 0:m, 0:_M8_P], scale=_M8_X_SCALE)
            # GEMM1 + relu epilogue: r [m, n]
            r = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            for nb in range(H // 512):
                ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=xt[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w1t[0:_M8_P, 2 * s : 2 * s + 2, nb * 512 : (nb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=r[0:_M8_P, nb * 512 : (nb + 1) * 512],
                    op=nl.relu,
                    data=ps,
                    scale=sc[0:_M8_P, 1:2],
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=r_out[m0 : m0 + _M8_P, 0:H], src=r)
            # per-token scale: a_s = (r * sqrt(240)/rmax)^2 <= 240
            rmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=rmax, op=nl.maximum, data=r, axis=1)
            nisa.tensor_scalar(dst=rmax, data=rmax, op0=nl.maximum, operand0=1e-12)
            rinv = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rinv, data=rmax)
            sq = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=sq, data=rinv, op0=nl.multiply, operand0=15.491933384829668
            )
            dq2 = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(
                dst=dq2,
                data=rmax,
                op0=nl.multiply,
                operand0=sc[0:_M8_P, 3:4],
                op1=nl.multiply,
                operand1=rmax,
            )
            a = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            nisa.activation(dst=a, op=nl.square, data=r, scale=sq)
            at = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)  # [n, nb, m]
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tpa = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tpa[0:_M8_P, i, 0:_M8_P],
                        data=a[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=at[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tpa[0:_M8_P, 0:m, 0:_M8_P])
            # GEMM2 + dequant + residual
            ys = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            for jb in range(C // 512):
                ps2 = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(HB // 2):
                    nisa.nc_matmul(
                        dst=ps2,
                        stationary=at[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w2t[0:_M8_P, 2 * s : 2 * s + 2, jb * 512 : (jb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.scalar_tensor_tensor(
                    dst=ys[0:_M8_P, jb * 512 : (jb + 1) * 512],
                    data=ps2,
                    op0=nl.multiply,
                    operand0=dq2,
                    op1=nl.add,
                    operand1=rs_in[0:_M8_P, jb * 512 : (jb + 1) * 512],
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=y[m0 : m0 + _M8_P, 0:C], src=ys)
        return y, r_out


    @nki.jit
    def mlp8_fwd_y(x, resid, w1, w2, scales):
        """mlp8_fwd without the r store (same instructions otherwise, same y): with
        MLP_RECOMPUTE_HIDDEN the backward rebuilds r with mlp8_hidden, so r never leaves SBUF."""
        M, C = x.shape  # C = 1024
        H = w1.shape[0]  # 3072
        KB = C // _M8_P  # 8 contraction blocks for GEMM1
        HB = H // _M8_P  # 24 contraction blocks for GEMM2
        y = nl.ndarray((M, C), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr

        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))

        # Weights -> transposed fp8 in SBUF via TensorE transposes (bf16-exact), scaled on eviction.
        w1t = nl.ndarray(
            (_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf
        )  # [k, kb, n] = W1[n, kb*128+k]
        for nt in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nt * _M8_P : (nt + 1) * _M8_P, 0:C]
            )
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w1.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w1t[0:_M8_P, g0 : g0 + m, nt * _M8_P : (nt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 0:1],
                )
        w2t = nl.ndarray(
            (_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf
        )  # [n, nb, j] = W2[j, nb*128+n]
        for jt in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jt * _M8_P : (jt + 1) * _M8_P, 0:H]
            )
            # Groups of at most 8 blocks; the tail group covers HB % 8 (36 = 4 x 8 + 4 at width 1536).
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w2.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w2t[0:_M8_P, g0 : g0 + m, jt * _M8_P : (jt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 2:3],
                )

        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            xs = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0 : m0 + _M8_P, 0:C])
            rs_in = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=rs_in, src=resid[m0 : m0 + _M8_P, 0:C]
            )
            # x^T in fp8
            xt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpx[0:_M8_P, i, 0:_M8_P],
                        data=xs[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(dst=xt[0:_M8_P, g0 : g0 + m, 0:_M8_P], op=nl.copy,
                                data=tpx[0:_M8_P, 0:m, 0:_M8_P], scale=_M8_X_SCALE)
            # GEMM1 + relu epilogue: r [m, n]
            r = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            for nb in range(H // 512):
                ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=xt[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w1t[0:_M8_P, 2 * s : 2 * s + 2, nb * 512 : (nb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=r[0:_M8_P, nb * 512 : (nb + 1) * 512],
                    op=nl.relu,
                    data=ps,
                    scale=sc[0:_M8_P, 1:2],
                )
            # per-token scale: a_s = (r * sqrt(240)/rmax)^2 <= 240
            rmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=rmax, op=nl.maximum, data=r, axis=1)
            nisa.tensor_scalar(dst=rmax, data=rmax, op0=nl.maximum, operand0=1e-12)
            rinv = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rinv, data=rmax)
            sq = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=sq, data=rinv, op0=nl.multiply, operand0=15.491933384829668
            )
            dq2 = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(
                dst=dq2,
                data=rmax,
                op0=nl.multiply,
                operand0=sc[0:_M8_P, 3:4],
                op1=nl.multiply,
                operand1=rmax,
            )
            a = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            nisa.activation(dst=a, op=nl.square, data=r, scale=sq)
            at = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)  # [n, nb, m]
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tpa = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tpa[0:_M8_P, i, 0:_M8_P],
                        data=a[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=at[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tpa[0:_M8_P, 0:m, 0:_M8_P])
            # GEMM2 + dequant + residual
            ys = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            for jb in range(C // 512):
                ps2 = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(HB // 2):
                    nisa.nc_matmul(
                        dst=ps2,
                        stationary=at[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w2t[0:_M8_P, 2 * s : 2 * s + 2, jb * 512 : (jb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.scalar_tensor_tensor(
                    dst=ys[0:_M8_P, jb * 512 : (jb + 1) * 512],
                    data=ps2,
                    op0=nl.multiply,
                    operand0=dq2,
                    op1=nl.add,
                    operand1=rs_in[0:_M8_P, jb * 512 : (jb + 1) * 512],
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=y[m0 : m0 + _M8_P, 0:C], src=ys)
        return y


    @nki.jit
    def mlp8_hidden(x, w1, scales):
        """r = relu(x W1^T) [M, H] bf16 exactly as mlp8_fwd computes and stores it (same W1 prep, x^T,
        GEMM1 and relu epilogue): recomputes the MLP hidden activation in the backward instead of
        keeping it for every layer (2.87 GB at device batch 16, width 1536, 19 blocks)."""
        M, C = x.shape  # C = 1024
        H = w1.shape[0]  # 3072
        KB = C // _M8_P  # 8 contraction blocks for GEMM1
        HB = H // _M8_P  # 24 contraction blocks for GEMM2
        r_out = nl.ndarray((M, H), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr

        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))

        # Weights -> transposed fp8 in SBUF via TensorE transposes (bf16-exact), scaled on eviction.
        w1t = nl.ndarray(
            (_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf
        )  # [k, kb, n] = W1[n, kb*128+k]
        for nt in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nt * _M8_P : (nt + 1) * _M8_P, 0:C]
            )
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w1.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w1t[0:_M8_P, g0 : g0 + m, nt * _M8_P : (nt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 0:1],
                )
        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            xs = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0 : m0 + _M8_P, 0:C])
            # x^T in fp8
            xt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpx[0:_M8_P, i, 0:_M8_P],
                        data=xs[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(dst=xt[0:_M8_P, g0 : g0 + m, 0:_M8_P], op=nl.copy,
                                data=tpx[0:_M8_P, 0:m, 0:_M8_P], scale=_M8_X_SCALE)
            # GEMM1 + relu epilogue: r [m, n]
            r = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            for nb in range(H // 512):
                ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=xt[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w1t[0:_M8_P, 2 * s : 2 * s + 2, nb * 512 : (nb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=r[0:_M8_P, nb * 512 : (nb + 1) * 512],
                    op=nl.relu,
                    data=ps,
                    scale=sc[0:_M8_P, 1:2],
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=r_out[m0 : m0 + _M8_P, 0:H], src=r)
        return r_out


    @nki.jit
    def mlp8_fwd_lean(x, resid, w1, w2, scales):
        # mlp8_fwd with fewer live SBUF tiles per row block (same instructions, same results): a =
        # relu(h)^2 overwrites r after r's store, and the output reuses the x tile (dead after x^T).
        M, C = x.shape  # C = 1024
        H = w1.shape[0]  # 3072
        KB = C // _M8_P  # 8 contraction blocks for GEMM1
        HB = H // _M8_P  # 24 contraction blocks for GEMM2
        y = nl.ndarray((M, C), dtype=x.dtype, buffer=nl.shared_hbm)
        r_out = nl.ndarray((M, H), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr

        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))

        # Weights -> transposed fp8 in SBUF via TensorE transposes (bf16-exact), scaled on eviction.
        w1t = nl.ndarray(
            (_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf
        )  # [k, kb, n] = W1[n, kb*128+k]
        for nt in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nt * _M8_P : (nt + 1) * _M8_P, 0:C]
            )
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w1.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w1t[0:_M8_P, g0 : g0 + m, nt * _M8_P : (nt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 0:1],
                )
        w2t = nl.ndarray(
            (_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf
        )  # [n, nb, j] = W2[j, nb*128+n]
        for jt in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jt * _M8_P : (jt + 1) * _M8_P, 0:H]
            )
            # Groups of at most 8 blocks; the tail group covers HB % 8 (36 = 4 x 8 + 4 at width 1536).
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w2.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w2t[0:_M8_P, g0 : g0 + m, jt * _M8_P : (jt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 2:3],
                )

        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            xs = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0 : m0 + _M8_P, 0:C])
            rs_in = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=rs_in, src=resid[m0 : m0 + _M8_P, 0:C]
            )
            # x^T in fp8
            xt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpx[0:_M8_P, i, 0:_M8_P],
                        data=xs[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(dst=xt[0:_M8_P, g0 : g0 + m, 0:_M8_P], op=nl.copy,
                                data=tpx[0:_M8_P, 0:m, 0:_M8_P], scale=_M8_X_SCALE)
            # GEMM1 + relu epilogue: r [m, n]
            r = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            for nb in range(H // 512):
                ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=xt[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w1t[0:_M8_P, 2 * s : 2 * s + 2, nb * 512 : (nb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=r[0:_M8_P, nb * 512 : (nb + 1) * 512],
                    op=nl.relu,
                    data=ps,
                    scale=sc[0:_M8_P, 1:2],
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=r_out[m0 : m0 + _M8_P, 0:H], src=r)
            # per-token scale: a_s = (r * sqrt(240)/rmax)^2 <= 240
            rmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=rmax, op=nl.maximum, data=r, axis=1)
            nisa.tensor_scalar(dst=rmax, data=rmax, op0=nl.maximum, operand0=1e-12)
            rinv = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rinv, data=rmax)
            sq = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=sq, data=rinv, op0=nl.multiply, operand0=15.491933384829668
            )
            dq2 = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(
                dst=dq2,
                data=rmax,
                op0=nl.multiply,
                operand0=sc[0:_M8_P, 3:4],
                op1=nl.multiply,
                operand1=rmax,
            )
            a = r
            nisa.activation(dst=a, op=nl.square, data=r, scale=sq)
            at = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)  # [n, nb, m]
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tpa = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tpa[0:_M8_P, i, 0:_M8_P],
                        data=a[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=at[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tpa[0:_M8_P, 0:m, 0:_M8_P])
            # GEMM2 + dequant + residual
            ys = xs
            for jb in range(C // 512):
                ps2 = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(HB // 2):
                    nisa.nc_matmul(
                        dst=ps2,
                        stationary=at[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w2t[0:_M8_P, 2 * s : 2 * s + 2, jb * 512 : (jb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.scalar_tensor_tensor(
                    dst=ys[0:_M8_P, jb * 512 : (jb + 1) * 512],
                    data=ps2,
                    op0=nl.multiply,
                    operand0=dq2,
                    op1=nl.add,
                    operand1=rs_in[0:_M8_P, jb * 512 : (jb + 1) * 512],
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=y[m0 : m0 + _M8_P, 0:C], src=ys)
        return y, r_out


    @nki.jit
    def mlp8_bwd(dy, r, w1, w2, scales):
        """FP8 dgrad of y = resid + relu(x W1^T)^2 W2^T: returns dx [M,C] and dh [M,H] (bf16).

        da = dy W2 and dx = dh W1 use W1/W2 in natural layout (no weight transposes); dy and
        dh = 2 r da get exact per-token scales before their TensorE transposes. Weight
        gradients are left to the caller (they contract over tokens).
        """
        M, C = dy.shape
        H = w1.shape[0]
        KB = C // _M8_P
        HB = H // _M8_P
        dx = nl.ndarray((M, C), dtype=dy.dtype, buffer=nl.shared_hbm)
        dh_out = nl.ndarray((M, H), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr

        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))
        # W2 [C, H] rows are the da contraction: [j, jb, n] = W2[jb*128+j, n]
        w2n = nl.ndarray((_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf)
        for jb in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jb * _M8_P : (jb + 1) * _M8_P, 0:H]
            )
            nisa.activation(dst=w2n[0:_M8_P, jb, 0:H], op=nl.copy, data=wn, scale=sc[0:_M8_P, 2:3])
        # W1 [H, C] rows are the dx contraction: [n, nb, k] = W1[nb*128+n, k]
        w1n = nl.ndarray((_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf)
        for nb in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nb * _M8_P : (nb + 1) * _M8_P, 0:C]
            )
            nisa.activation(dst=w1n[0:_M8_P, nb, 0:C], op=nl.copy, data=wn, scale=sc[0:_M8_P, 0:1])

        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            g = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0 : m0 + _M8_P, 0:C])
            rt = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=rt, src=r[m0 : m0 + _M8_P, 0:H])
            # per-token scale of dy
            ga = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=ga, op=nl.abs, data=g)
            gmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=ga, axis=1)
            nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)
            gs = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=gs, data=gmax)
            nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)
            # dh = 2 r * ps * gmax/240 / sw2 = ps * (2 * gmax * sc[3]) * r
            ca = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=ca,
                data=gmax,
                op0=nl.multiply,
                operand0=sc[0:_M8_P, 3:4],
                op1=nl.multiply,
                operand1=2.0,
            )
            gsc = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
            gt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpg = nl.ndarray((_M8_P, 8, _M8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpg[0:_M8_P, i, 0:_M8_P],
                        data=gsc[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=gt[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tpg[0:_M8_P, 0:m, 0:_M8_P])
            dh = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            for nb in range(H // 512):
                ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=gt[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w2n[0:_M8_P, 2 * s : 2 * s + 2, nb * 512 : (nb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.scalar_tensor_tensor(
                    dst=dh[0:_M8_P, nb * 512 : (nb + 1) * 512],
                    data=ps,
                    op0=nl.multiply,
                    operand0=ca,
                    op1=nl.multiply,
                    operand1=rt[0:_M8_P, nb * 512 : (nb + 1) * 512],
                )
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=dh_out[m0 : m0 + _M8_P, 0:H], src=dh
            )
            # per-token scale of dh
            ha = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=ha, op=nl.abs, data=dh)
            hmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=hmax, op=nl.maximum, data=ha, axis=1)
            nisa.tensor_scalar(dst=hmax, data=hmax, op0=nl.maximum, operand0=1e-30)
            hs = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=hs, data=hmax)
            nisa.tensor_scalar(dst=hs, data=hs, op0=nl.multiply, operand0=240.0)
            # dx = ps2 * hmax/240 / sw1 = ps2 * (hmax * 6 * sc[1] / 240)
            cx = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=cx,
                data=hmax,
                op0=nl.multiply,
                operand0=sc[0:_M8_P, 1:2],
                op1=nl.multiply,
                operand1=6.0 / 240.0,
            )
            hsc = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=hsc, op=nl.copy, data=dh, scale=hs)
            ht = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tph = nl.ndarray((_M8_P, 8, _M8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tph[0:_M8_P, i, 0:_M8_P],
                        data=hsc[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=ht[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tph[0:_M8_P, 0:m, 0:_M8_P])
            xs = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
            for kb in range(C // 512):
                ps2 = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(HB // 2):
                    nisa.nc_matmul(
                        dst=ps2,
                        stationary=ht[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w1n[0:_M8_P, 2 * s : 2 * s + 2, kb * 512 : (kb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=xs[0:_M8_P, kb * 512 : (kb + 1) * 512], op=nl.copy, data=ps2, scale=cx
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0 : m0 + _M8_P, 0:C], src=xs)
        return dx, dh_out


    @nki.jit
    def mlp8_bwd_lean(dy, r, w1, w2, scales):
        """mlp8_bwd with fewer live SBUF tiles per row block (same instructions, same results).

        |dy| is staged in the dx output tile, dy is scaled in place, and |dh| is staged in the
        scaled-dh tile, removing three [128, C|H] tiles (15 KB per partition at width 1536) so two
        row blocks can be resident next to the ~110 KB of FP8 weights.
        FP8 dgrad of y = resid + relu(x W1^T)^2 W2^T: returns dx [M,C] and dh [M,H] (bf16).

        da = dy W2 and dx = dh W1 use W1/W2 in natural layout (no weight transposes); dy and
        dh = 2 r da get exact per-token scales before their TensorE transposes. Weight
        gradients are left to the caller (they contract over tokens).
        """
        M, C = dy.shape
        H = w1.shape[0]
        KB = C // _M8_P
        HB = H // _M8_P
        dx = nl.ndarray((M, C), dtype=dy.dtype, buffer=nl.shared_hbm)
        dh_out = nl.ndarray((M, H), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr

        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))
        # W2 [C, H] rows are the da contraction: [j, jb, n] = W2[jb*128+j, n]
        w2n = nl.ndarray((_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf)
        for jb in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jb * _M8_P : (jb + 1) * _M8_P, 0:H]
            )
            nisa.activation(dst=w2n[0:_M8_P, jb, 0:H], op=nl.copy, data=wn, scale=sc[0:_M8_P, 2:3])
        # W1 [H, C] rows are the dx contraction: [n, nb, k] = W1[nb*128+n, k]
        w1n = nl.ndarray((_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf)
        for nb in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nb * _M8_P : (nb + 1) * _M8_P, 0:C]
            )
            nisa.activation(dst=w1n[0:_M8_P, nb, 0:C], op=nl.copy, data=wn, scale=sc[0:_M8_P, 0:1])

        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            g = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0 : m0 + _M8_P, 0:C])
            rt = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=rt, src=r[m0 : m0 + _M8_P, 0:H])
            # per-token scale of dy (|dy| staged in the dx output tile, which is written last)
            xs = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=xs, op=nl.abs, data=g)
            gmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=xs, axis=1)
            nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)
            gs = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=gs, data=gmax)
            nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)
            # dh = 2 r * ps * gmax/240 / sw2 = ps * (2 * gmax * sc[3]) * r
            ca = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=ca,
                data=gmax,
                op0=nl.multiply,
                operand0=sc[0:_M8_P, 3:4],
                op1=nl.multiply,
                operand1=2.0,
            )
            gsc = g
            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
            gt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpg = nl.ndarray((_M8_P, 8, _M8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpg[0:_M8_P, i, 0:_M8_P],
                        data=gsc[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=gt[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tpg[0:_M8_P, 0:m, 0:_M8_P])
            dh = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            for nb in range(H // 512):
                ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=gt[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w2n[0:_M8_P, 2 * s : 2 * s + 2, nb * 512 : (nb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.scalar_tensor_tensor(
                    dst=dh[0:_M8_P, nb * 512 : (nb + 1) * 512],
                    data=ps,
                    op0=nl.multiply,
                    operand0=ca,
                    op1=nl.multiply,
                    operand1=rt[0:_M8_P, nb * 512 : (nb + 1) * 512],
                )
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=dh_out[m0 : m0 + _M8_P, 0:H], src=dh
            )
            # per-token scale of dh (|dh| staged in the scaled-dh tile, overwritten below)
            hsc = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=hsc, op=nl.abs, data=dh)
            hmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=hmax, op=nl.maximum, data=hsc, axis=1)
            nisa.tensor_scalar(dst=hmax, data=hmax, op0=nl.maximum, operand0=1e-30)
            hs = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=hs, data=hmax)
            nisa.tensor_scalar(dst=hs, data=hs, op0=nl.multiply, operand0=240.0)
            # dx = ps2 * hmax/240 / sw1 = ps2 * (hmax * 6 * sc[1] / 240)
            cx = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=cx,
                data=hmax,
                op0=nl.multiply,
                operand0=sc[0:_M8_P, 1:2],
                op1=nl.multiply,
                operand1=6.0 / 240.0,
            )
            nisa.activation(dst=hsc, op=nl.copy, data=dh, scale=hs)
            ht = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tph = nl.ndarray((_M8_P, 8, _M8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tph[0:_M8_P, i, 0:_M8_P],
                        data=hsc[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=ht[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tph[0:_M8_P, 0:m, 0:_M8_P])
            for kb in range(C // 512):
                ps2 = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(HB // 2):
                    nisa.nc_matmul(
                        dst=ps2,
                        stationary=ht[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w1n[0:_M8_P, 2 * s : 2 * s + 2, kb * 512 : (kb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=xs[0:_M8_P, kb * 512 : (kb + 1) * 512], op=nl.copy, data=ps2, scale=cx
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0 : m0 + _M8_P, 0:C], src=xs)
        return dx, dh_out


def _fp8_mlp_prep(w1: torch.Tensor, w2: torch.Tensor):
    a, b = w1.to(torch.bfloat16), w2.to(torch.bfloat16)
    s1 = 240.0 / a.float().abs().amax().clamp_min(1e-30)
    s2 = 240.0 / b.float().abs().amax().clamp_min(1e-30)
    return a, b, torch.stack([s1, 1.0 / (6.0 * s1), s2, 1.0 / (240.0 * s2)]).float()


# Rows per weight-gradient GEMM: at 16,384 rows (device batch 16) the single compiled GEMM pair ran at
# 4.74 ms per call against 2 x 1.84 ms for two 8,192-row calls (42 capture-07), so the rows are
# contracted in 8,192-row blocks whose fp32 partial products are summed.
WGRAD_ROW_BLOCK = 8192


def _fp8_mlp_bwd(dy, x, r, dh):
    """bf16 weight gradients of the MLP given dh = 2 r (dy W2) from the FP8 dgrad kernel."""
    rows = dy.shape[0]
    if rows <= WGRAD_ROW_BLOCK or rows % WGRAD_ROW_BLOCK:
        return (dh.t() @ x).float(), (dy.t() @ (r * r)).float()
    dw1 = dw2 = None
    for i in range(0, rows, WGRAD_ROW_BLOCK):
        j = i + WGRAD_ROW_BLOCK
        p1 = (dh[i:j].t() @ x[i:j]).float()
        p2 = (dy[i:j].t() @ (r[i:j] * r[i:j])).float()
        dw1 = p1 if dw1 is None else dw1 + p1
        dw2 = p2 if dw2 is None else dw2 + p2
    return dw1, dw2


_COMPILED_FP8_PREP = None
_COMPILED_FP8_BWD = None
# FP8 weight preps for every layer, refreshed once per training forward (weights only change
# at the optimizer step): one compiled launch instead of two per layer. Keyed by parameter id.
_FP8_PREP_CACHE: dict = {}
_COMPILED_FP8_PREP_ALL = None


def _fp8_prep_all(qkv_ws, fc_ws, proj_ws, attn_proj_ws):
    """Same arithmetic as `_fp8_lin_prep` / `_fp8_mlp_prep`, for all layers in one graph, plus the bf16
    attention out-projection weights read by the fused projection kernels."""
    return ([_fp8_lin_prep(w) for w in qkv_ws], [_fp8_mlp_prep(a, b) for a, b in zip(fc_ws, proj_ws)],
            [w.to(torch.bfloat16) for w in attn_proj_ws])


@torch.no_grad()
def refresh_fp8_preps(blocks) -> None:
    """Recompute the cached FP8 weight copies/scales for the current weights."""
    if _COMPILED_FP8_PREP_ALL is None:
        return
    qkv = [b.attn.c_qkv.weight for b in blocks]
    fc = [b.mlp.c_fc.weight for b in blocks]
    proj = [b.mlp.c_proj.weight for b in blocks]
    attn_proj = [b.attn.c_proj.weight for b in blocks]
    lin, mlp, attn_bf16 = _COMPILED_FP8_PREP_ALL(qkv, fc, proj, attn_proj)
    _FP8_PREP_CACHE.clear()
    for w, out in zip(attn_proj, attn_bf16):
        _FP8_PREP_CACHE[id(w)] = out
    for w, out in zip(qkv, lin):
        _FP8_PREP_CACHE[id(w)] = out
    for w, out in zip(fc, mlp):
        _FP8_PREP_CACHE[id(w)] = out


class _Fp8Mlp(torch.autograd.Function):
    """resid + MLP(x) with the NKI FP8 forward; x, resid [N, C] bf16, weights fp32 masters."""

    @staticmethod
    def forward(ctx, x, resid, w1, w2):
        cached = _FP8_PREP_CACHE.get(id(w1))
        w1b, w2b, sc = cached if cached is not None else _COMPILED_FP8_PREP(w1, w2)
        if MLP_RECOMPUTE_HIDDEN:
            y = mlp8_fwd_y[2](x, resid, w1b, w2b, sc)
            ctx.save_for_backward(x, w1b, w2b, sc)
        else:
            y, r = mlp8_fwd[2](x, resid, w1b, w2b, sc)
            ctx.save_for_backward(x, r, w1b, w2b, sc)
        return y

    @staticmethod
    def backward(ctx, dy):
        if MLP_RECOMPUTE_HIDDEN:
            x, w1b, w2b, sc = ctx.saved_tensors
            r = mlp8_hidden[2](x, w1b, sc)
        else:
            x, r, w1b, w2b, sc = ctx.saved_tensors
        g = dy.contiguous()
        dx, dh = mlp8_bwd_lean[2](g, r, w1b, w2b, sc)
        dw1, dw2 = _COMPILED_FP8_BWD(g, x, r, dh)
        return dx, dy, dw1, dw2


# FP8 QKV projection forward (training only): its input is the RMS-normed residual, so the
# same static x6 scale applies; output stays in natural layout for the QKV-RoPE-norm kernel,
# so only the cheap x transposes are needed. Backward stays bf16.
if _NKI_AVAILABLE:

    _L8_P = 128
    _L8_X_SCALE = 6.0
    _L8_F8 = nl.float8_e4m3

    @nki.jit
    def lin8_fwd(x, w, scales):
        M, K = x.shape
        N = w.shape[0]
        KB = K // _L8_P
        NT = N // _L8_P
        y = nl.ndarray((M, N), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr
        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        wt = nl.ndarray((_L8_P, KB, N), dtype=_L8_F8, buffer=nl.sbuf)  # [k, kb, n] = W[n, kb*128+k]
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P : (nt + 1) * _L8_P, 0:K]
            )
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_L8_P, 8, _L8_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tp[0:_L8_P, i, 0:_L8_P],
                        data=wn[0:_L8_P, (g0 + i) * _L8_P : (g0 + i + 1) * _L8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=wt[0:_L8_P, g0 : g0 + m, nt * _L8_P : (nt + 1) * _L8_P],
                    op=nl.copy,
                    data=tp[0:_L8_P, 0:m, 0:_L8_P],
                    scale=sc[0:_L8_P, 0:1],
                )
        for mt in nl.affine_range(per // _L8_P):
            m0 = pid * per + mt * _L8_P
            xs = nl.ndarray((_L8_P, K), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0 : m0 + _L8_P, 0:K])
            xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpx[0:_L8_P, i, 0:_L8_P],
                        data=xs[0:_L8_P, (g0 + i) * _L8_P : (g0 + i + 1) * _L8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(dst=xt[0:_L8_P, g0 : g0 + m, 0:_L8_P], op=nl.copy,
                                data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)
            ys = nl.ndarray((_L8_P, N), dtype=x.dtype, buffer=nl.sbuf)
            for nb in range(N // 512):
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=xt[0:_L8_P, 2 * s : 2 * s + 2, 0:_L8_P],
                        moving=wt[0:_L8_P, 2 * s : 2 * s + 2, nb * 512 : (nb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                if nb % 2 == 0:
                    nisa.activation(
                        dst=ys[0:_L8_P, nb * 512 : (nb + 1) * 512],
                        op=nl.copy,
                        data=ps,
                        scale=sc[0:_L8_P, 1:2],
                    )
                else:
                    nisa.tensor_scalar(
                        dst=ys[0:_L8_P, nb * 512 : (nb + 1) * 512],
                        data=ps,
                        op0=nl.multiply,
                        operand0=sc[0:_L8_P, 1:2],
                    )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=y[m0 : m0 + _L8_P, 0:N], src=ys)
        return y


    @nki.jit
    def lin8_bwd(dy, w, scales):
        """FP8 dgrad dx = dy W for dy [M,N] bf16, W [N,K]: per-token dy scale, W in natural layout."""
        M, N = dy.shape
        K = w.shape[1]
        NT = N // _L8_P
        dx = nl.ndarray((M, K), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr
        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        wn8 = nl.ndarray(
            (_L8_P, NT, K), dtype=_L8_F8, buffer=nl.sbuf
        )  # [n, nt, k] = W[nt*128+n, k]
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P : (nt + 1) * _L8_P, 0:K]
            )
            nisa.activation(dst=wn8[0:_L8_P, nt, 0:K], op=nl.copy, data=wn, scale=sc[0:_L8_P, 0:1])
        for mt in nl.affine_range(per // _L8_P):
            m0 = pid * per + mt * _L8_P
            g = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0 : m0 + _L8_P, 0:N])
            ga = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=ga, op=nl.abs, data=g)
            gmax = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=ga, axis=1)
            nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)
            gs = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=gs, data=gmax)
            nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)
            cx = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=cx,
                data=gmax,
                op0=nl.multiply,
                operand0=sc[0:_L8_P, 1:2],
                op1=nl.multiply,
                operand1=6.0 / 240.0,
            )
            gsc = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
            gt = nl.ndarray((_L8_P, NT, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
            # Groups of at most 8 blocks; the tail group covers NT % 8 (36 = 4 x 8 + 4 at width 1536).
            for g0 in range(0, NT, 8):
                m = min(8, NT - g0)
                tpg = nl.ndarray((_L8_P, 8, _L8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nt = g0 + i
                    nisa.nc_transpose(
                        dst=tpg[0:_L8_P, i, 0:_L8_P],
                        data=gsc[0:_L8_P, nt * _L8_P : (nt + 1) * _L8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=gt[0:_L8_P, g0 : g0 + m, 0:_L8_P], src=tpg[0:_L8_P, 0:m, 0:_L8_P])
            xs = nl.ndarray((_L8_P, K), dtype=dy.dtype, buffer=nl.sbuf)
            for kb in range(K // 512):
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(NT // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=gt[0:_L8_P, 2 * s : 2 * s + 2, 0:_L8_P],
                        moving=wn8[0:_L8_P, 2 * s : 2 * s + 2, kb * 512 : (kb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=xs[0:_L8_P, kb * 512 : (kb + 1) * 512], op=nl.copy, data=ps, scale=cx
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0 : m0 + _L8_P, 0:K], src=xs)
        return dx


def _fp8_lin_prep(w: torch.Tensor):
    wb = w.to(torch.bfloat16)
    s = 240.0 / wb.float().abs().amax().clamp_min(1e-30)
    return wb, torch.stack([s, 1.0 / (6.0 * s)]).float()


def _fp8_lin_bwd(dy, x):
    return (dy.t() @ x).float()


_COMPILED_LIN8_PREP = None
_COMPILED_LIN8_BWD = None


class _Fp8Linear(torch.autograd.Function):
    """x W^T for RMS-normed x [N, K] bf16 with the NKI FP8 forward; W is the fp32 master."""

    @staticmethod
    def forward(ctx, x, w):
        wb, sc = _COMPILED_LIN8_PREP(w)
        ctx.save_for_backward(x, wb, sc)
        return lin8_fwd[2](x, wb, sc)

    @staticmethod
    def backward(ctx, dy):
        x, wb, sc = ctx.saved_tensors
        g = dy.contiguous()
        return lin8_bwd_v[2](g, wb, sc), _COMPILED_LIN8_BWD(g, x)


# Value-embedding mix fused into the FP8 QKV kernels (training only; scoring uses _mix_v).
if _NKI_AVAILABLE:

    @nki.jit
    def lin8_bwd_v(dy, w, scales):
        """[max|x| as max(rowmax(x), -rowmin(x)) on VectorE instead of a ScalarE abs pass: same value, bitwise.] FP8 dgrad dx = dy W for dy [M,N] bf16, W [N,K]: per-token dy scale, W in natural layout."""
        M, N = dy.shape
        K = w.shape[1]
        NT = N // _L8_P
        dx = nl.ndarray((M, K), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr
        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        wn8 = nl.ndarray(
            (_L8_P, NT, K), dtype=_L8_F8, buffer=nl.sbuf
        )  # [n, nt, k] = W[nt*128+n, k]
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P : (nt + 1) * _L8_P, 0:K]
            )
            nisa.activation(dst=wn8[0:_L8_P, nt, 0:K], op=nl.copy, data=wn, scale=sc[0:_L8_P, 0:1])
        for mt in nl.affine_range(per // _L8_P):
            m0 = pid * per + mt * _L8_P
            g = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0 : m0 + _L8_P, 0:N])
            gmax = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=g, axis=1)
            gmax_neg = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax_neg, op=nl.minimum, data=g, axis=1, negate=True)
            nisa.tensor_tensor(dst=gmax, data1=gmax, data2=gmax_neg, op=nl.maximum)
            nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)
            gs = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=gs, data=gmax)
            nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)
            cx = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=cx,
                data=gmax,
                op0=nl.multiply,
                operand0=sc[0:_L8_P, 1:2],
                op1=nl.multiply,
                operand1=6.0 / 240.0,
            )
            gsc = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
            gt = nl.ndarray((_L8_P, NT, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
            # Groups of at most 8 blocks; the tail group covers NT % 8 (36 = 4 x 8 + 4 at width 1536).
            for g0 in range(0, NT, 8):
                m = min(8, NT - g0)
                tpg = nl.ndarray((_L8_P, 8, _L8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nt = g0 + i
                    nisa.nc_transpose(
                        dst=tpg[0:_L8_P, i, 0:_L8_P],
                        data=gsc[0:_L8_P, nt * _L8_P : (nt + 1) * _L8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=gt[0:_L8_P, g0 : g0 + m, 0:_L8_P], src=tpg[0:_L8_P, 0:m, 0:_L8_P])
            xs = nl.ndarray((_L8_P, K), dtype=dy.dtype, buffer=nl.sbuf)
            for kb in range(K // 512):
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(NT // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=gt[0:_L8_P, 2 * s : 2 * s + 2, 0:_L8_P],
                        moving=wn8[0:_L8_P, 2 * s : 2 * s + 2, kb * 512 : (kb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=xs[0:_L8_P, kb * 512 : (kb + 1) * 512], op=nl.copy, data=ps, scale=cx
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0 : m0 + _L8_P, 0:K], src=xs)
        return dx


def _fp8_lin_prep(w: torch.Tensor):
    wb = w.to(torch.bfloat16)
    s = 240.0 / wb.float().abs().amax().clamp_min(1e-30)
    return wb, torch.stack([s, 1.0 / (6.0 * s)]).float()


def _fp8_lin_bwd(dy, x):
    return (dy.t() @ x).float()


_COMPILED_LIN8_PREP = None
_COMPILED_LIN8_BWD = None


class _Fp8Linear(torch.autograd.Function):
    """x W^T for RMS-normed x [N, K] bf16 with the NKI FP8 forward; W is the fp32 master."""

    @staticmethod
    def forward(ctx, x, w):
        wb, sc = _COMPILED_LIN8_PREP(w)
        ctx.save_for_backward(x, wb, sc)
        return lin8_fwd[2](x, wb, sc)

    @staticmethod
    def backward(ctx, dy):
        x, wb, sc = ctx.saved_tensors
        g = dy.contiguous()
        return lin8_bwd_v[2](g, wb, sc), _COMPILED_LIN8_BWD(g, x)


# Value-embedding mix fused into the FP8 QKV kernels (training only; scoring uses _mix_v).
if _NKI_AVAILABLE:

    @nki.jit
    def lin8ve_fwd(x, w, scales, ve, lam):
        """lin8_fwd with the value-embedding mix fused: columns [2N/3, N) become lam0 * v + lam1 * ve."""
        M, K = x.shape
        N = w.shape[0]
        KB = K // _L8_P
        NT = N // _L8_P
        y = nl.ndarray((M, N), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr
        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        lm = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lm, src=lam.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        cv = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=cv, data=sc[0:_L8_P, 1:2], op0=nl.multiply, operand0=lm[0:_L8_P, 0:1]
        )
        V0 = 2 * (N // 3)
        wt = nl.ndarray((_L8_P, KB, N), dtype=_L8_F8, buffer=nl.sbuf)  # [k, kb, n] = W[n, kb*128+k]
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P : (nt + 1) * _L8_P, 0:K]
            )
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_L8_P, 8, _L8_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tp[0:_L8_P, i, 0:_L8_P],
                        data=wn[0:_L8_P, (g0 + i) * _L8_P : (g0 + i + 1) * _L8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=wt[0:_L8_P, g0 : g0 + m, nt * _L8_P : (nt + 1) * _L8_P],
                    op=nl.copy,
                    data=tp[0:_L8_P, 0:m, 0:_L8_P],
                    scale=sc[0:_L8_P, 0:1],
                )
        for mt in nl.affine_range(per // _L8_P):
            m0 = pid * per + mt * _L8_P
            xs = nl.ndarray((_L8_P, K), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0 : m0 + _L8_P, 0:K])
            xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpx[0:_L8_P, i, 0:_L8_P],
                        data=xs[0:_L8_P, (g0 + i) * _L8_P : (g0 + i + 1) * _L8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(dst=xt[0:_L8_P, g0 : g0 + m, 0:_L8_P], op=nl.copy,
                                data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)
            vs = nl.ndarray((_L8_P, N - V0), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=vs, src=ve[m0 : m0 + _L8_P, 0 : N - V0]
            )
            ys = nl.ndarray((_L8_P, N), dtype=x.dtype, buffer=nl.sbuf)
            for nb in range(N // 512):
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=xt[0:_L8_P, 2 * s : 2 * s + 2, 0:_L8_P],
                        moving=wt[0:_L8_P, 2 * s : 2 * s + 2, nb * 512 : (nb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                if nb * 512 >= V0:
                    j0 = nb * 512 - V0
                    nisa.activation(
                        dst=ys[0:_L8_P, nb * 512 : (nb + 1) * 512],
                        op=nl.copy,
                        data=ps,
                        scale=cv,
                    )
                    nisa.scalar_tensor_tensor(
                        dst=ys[0:_L8_P, nb * 512 : (nb + 1) * 512],
                        data=vs[0:_L8_P, j0 : j0 + 512],
                        op0=nl.multiply,
                        operand0=lm[0:_L8_P, 1:2],
                        op1=nl.add,
                        operand1=ys[0:_L8_P, nb * 512 : (nb + 1) * 512],
                    )
                elif nb % 2 == 0:
                    nisa.activation(
                        dst=ys[0:_L8_P, nb * 512 : (nb + 1) * 512],
                        op=nl.copy,
                        data=ps,
                        scale=sc[0:_L8_P, 1:2],
                    )
                else:
                    nisa.tensor_scalar(
                        dst=ys[0:_L8_P, nb * 512 : (nb + 1) * 512],
                        data=ps,
                        op0=nl.multiply,
                        operand0=sc[0:_L8_P, 1:2],
                    )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=y[m0 : m0 + _L8_P, 0:N], src=ys)
        return y


    @nki.jit
    def lin8ve_bwd(dy, w, scales, lam):
        """lin8_bwd for the fused value-embedding QKV: the v columns of dy are scaled by lam0 first."""
        M, N = dy.shape
        K = w.shape[1]
        NT = N // _L8_P
        dx = nl.ndarray((M, K), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr
        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        lm = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lm, src=lam.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        V0 = 2 * (N // 3)
        wn8 = nl.ndarray(
            (_L8_P, NT, K), dtype=_L8_F8, buffer=nl.sbuf
        )  # [n, nt, k] = W[nt*128+n, k]
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P : (nt + 1) * _L8_P, 0:K]
            )
            nisa.activation(dst=wn8[0:_L8_P, nt, 0:K], op=nl.copy, data=wn, scale=sc[0:_L8_P, 0:1])
        for mt in nl.affine_range(per // _L8_P):
            m0 = pid * per + mt * _L8_P
            g = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0 : m0 + _L8_P, 0:N])
            nisa.activation(
                dst=g[0:_L8_P, V0:N], op=nl.copy, data=g[0:_L8_P, V0:N], scale=lm[0:_L8_P, 0:1]
            )
            ga = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=ga, op=nl.abs, data=g)
            gmax = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=ga, axis=1)
            nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)
            gs = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=gs, data=gmax)
            nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)
            cx = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=cx,
                data=gmax,
                op0=nl.multiply,
                operand0=sc[0:_L8_P, 1:2],
                op1=nl.multiply,
                operand1=6.0 / 240.0,
            )
            gsc = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
            gt = nl.ndarray((_L8_P, NT, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
            # Groups of at most 8 blocks; the tail group covers NT % 8 (36 = 4 x 8 + 4 at width 1536).
            for g0 in range(0, NT, 8):
                m = min(8, NT - g0)
                tpg = nl.ndarray((_L8_P, 8, _L8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nt = g0 + i
                    nisa.nc_transpose(
                        dst=tpg[0:_L8_P, i, 0:_L8_P],
                        data=gsc[0:_L8_P, nt * _L8_P : (nt + 1) * _L8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=gt[0:_L8_P, g0 : g0 + m, 0:_L8_P], src=tpg[0:_L8_P, 0:m, 0:_L8_P])
            xs = nl.ndarray((_L8_P, K), dtype=dy.dtype, buffer=nl.sbuf)
            for kb in range(K // 512):
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(NT // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=gt[0:_L8_P, 2 * s : 2 * s + 2, 0:_L8_P],
                        moving=wn8[0:_L8_P, 2 * s : 2 * s + 2, kb * 512 : (kb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=xs[0:_L8_P, kb * 512 : (kb + 1) * 512], op=nl.copy, data=ps, scale=cx
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0 : m0 + _L8_P, 0:K], src=xs)
        return dx


def _ve_qkv_wgrad(dy, x, ve, lam, wb):
    """dW (v rows scaled by lam0), dve and dlam for qkv = [q, k, lam0 * x Wv^T + lam1 * ve]."""
    c = x.shape[1]
    dw = (dy.t() @ x).float()
    dwv = dw[2 * c :]
    dlam = torch.stack([(dwv * wb[2 * c :].float()).sum(), (dy[:, 2 * c :].float() * ve.float()).sum()])
    dw = torch.cat((dw[: 2 * c], dwv * lam[0]), dim=0)
    return dw, dy[:, 2 * c :] * lam[1].to(dy.dtype), dlam


_COMPILED_VEQKV_WGRAD = None


class _Fp8QkvVe(torch.autograd.Function):
    """[q, k, lam0 * v + lam1 * ve] from the NKI FP8 QKV forward with the mix in its epilogue."""

    @staticmethod
    def forward(ctx, x, w, ve, lam):
        wb, sc = _COMPILED_LIN8_PREP(w)
        lam32 = lam.detach().float().contiguous()
        ctx.save_for_backward(x, wb, sc, ve, lam32)
        return lin8ve_fwd[2](x, wb, sc, ve, lam32)

    @staticmethod
    def backward(ctx, dy):
        x, wb, sc, ve, lam32 = ctx.saved_tensors
        g = dy.contiguous()
        dx = lin8ve_bwd_v[2](g, wb, sc, lam32)
        dw, dve, dlam = _COMPILED_VEQKV_WGRAD(g, x, ve, lam32, wb)
        return dx, dw, dve, dlam



# Fused FP8 QKV projection + value-embedding mix + RoPE + QK RMSNorm (training only).
# One 512-token unit per iteration: partition p holds tokens 4p..4p+3 of the unit, so every
# head-major store is a 1 KB contiguous run per partition. The GEMM epilogue evicts PSUM to a
# bf16 [128, 4 * 3C] tile (identical rounding to lin8(ve)_fwd), then the v4 RoPE/norm math runs
# on that tile on VectorE -- the engine lin8_fwd leaves idle -- instead of in a second kernel.
if _NKI_AVAILABLE:

    _QR_G = 2   # 4 at width 1024; 2 is 11-12% faster at 1536 and bitwise equal (support/check_qrg.py)
    _QR_SIN_ENGINE_FWD = nisa.unknown_engine  # GpSimd ICEs on the broadcast table APs (NCC_IB INTERNAL_ERROR)
    _QR_SIN_ENGINE_BWD = nisa.unknown_engine
    _QR_FWD_SCALARE_HEADS = 4   # last n q|k heads: final rstd scale on ScalarE (VectorE is the fwd bottleneck)


    def _qr_rope_bf16(src, src_ps, src_hs, src_off, dst, NH, cos_sb, sin_sb, tf, tab_off, inverse, sum_dtype,
                      sin_engine):
        """_qkv4__rope_bf16 for one slot (S=1), with the two sin half-products on `sin_engine`."""
        D = _qkv4_HEAD_DIM
        F = NH * D
        prod = nl.ndarray((_qkv4_P_TILE, F), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=_qkv4__v(prod, F, F, 1, D, NH, 0, D),
                           data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off, D),
                           data2=_qkv4__v(cos_sb, tf, D, 1, 0, NH, tab_off, D), op=nl.multiply)
        sin_lo, sin_hi = (tab_off + _qkv4_HALF, tab_off) if inverse else (tab_off, tab_off + _qkv4_HALF)
        tmp = nl.ndarray((_qkv4_P_TILE, F), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=_qkv4__v(tmp, F, F, 1, D, NH, 0, _qkv4_HALF),
                           data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off + _qkv4_HALF, _qkv4_HALF),
                           data2=_qkv4__v(sin_sb, tf, D, 1, 0, NH, sin_lo, _qkv4_HALF), op=nl.multiply,
                           engine=sin_engine)
        nisa.tensor_tensor(dst=_qkv4__v(tmp, F, F, 1, D, NH, _qkv4_HALF, _qkv4_HALF),
                           data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off, _qkv4_HALF),
                           data2=_qkv4__v(sin_sb, tf, D, 1, 0, NH, sin_hi, _qkv4_HALF), op=nl.multiply,
                           engine=sin_engine)
        nisa.tensor_tensor(dst=dst, data1=prod, data2=tmp, op=nl.add)

    @nki.jit
    def lin8ve_bwd_v(dy, w, scales, lam):
        """[max|x| as max(rowmax(x), -rowmin(x)) on VectorE instead of a ScalarE abs pass: same value, bitwise.] lin8_bwd for the fused value-embedding QKV: the v columns of dy are scaled by lam0 first."""
        M, N = dy.shape
        K = w.shape[1]
        NT = N // _L8_P
        dx = nl.ndarray((M, K), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr
        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        lm = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lm, src=lam.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        V0 = 2 * (N // 3)
        wn8 = nl.ndarray(
            (_L8_P, NT, K), dtype=_L8_F8, buffer=nl.sbuf
        )  # [n, nt, k] = W[nt*128+n, k]
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P : (nt + 1) * _L8_P, 0:K]
            )
            nisa.activation(dst=wn8[0:_L8_P, nt, 0:K], op=nl.copy, data=wn, scale=sc[0:_L8_P, 0:1])
        for mt in nl.affine_range(per // _L8_P):
            m0 = pid * per + mt * _L8_P
            g = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0 : m0 + _L8_P, 0:N])
            nisa.activation(
                dst=g[0:_L8_P, V0:N], op=nl.copy, data=g[0:_L8_P, V0:N], scale=lm[0:_L8_P, 0:1]
            )
            gmax = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=g, axis=1)
            gmax_neg = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax_neg, op=nl.minimum, data=g, axis=1, negate=True)
            nisa.tensor_tensor(dst=gmax, data1=gmax, data2=gmax_neg, op=nl.maximum)
            nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)
            gs = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=gs, data=gmax)
            nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)
            cx = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=cx,
                data=gmax,
                op0=nl.multiply,
                operand0=sc[0:_L8_P, 1:2],
                op1=nl.multiply,
                operand1=6.0 / 240.0,
            )
            gsc = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
            gt = nl.ndarray((_L8_P, NT, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
            # Groups of at most 8 blocks; the tail group covers NT % 8 (36 = 4 x 8 + 4 at width 1536).
            for g0 in range(0, NT, 8):
                m = min(8, NT - g0)
                tpg = nl.ndarray((_L8_P, 8, _L8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nt = g0 + i
                    nisa.nc_transpose(
                        dst=tpg[0:_L8_P, i, 0:_L8_P],
                        data=gsc[0:_L8_P, nt * _L8_P : (nt + 1) * _L8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=gt[0:_L8_P, g0 : g0 + m, 0:_L8_P], src=tpg[0:_L8_P, 0:m, 0:_L8_P])
            xs = nl.ndarray((_L8_P, K), dtype=dy.dtype, buffer=nl.sbuf)
            for kb in range(K // 512):
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(NT // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=gt[0:_L8_P, 2 * s : 2 * s + 2, 0:_L8_P],
                        moving=wn8[0:_L8_P, 2 * s : 2 * s + 2, kb * 512 : (kb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=xs[0:_L8_P, kb * 512 : (kb + 1) * 512], op=nl.copy, data=ps, scale=cx
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0 : m0 + _L8_P, 0:K], src=xs)
        return dx


def _ve_qkv_wgrad(dy, x, ve, lam, wb):
    """dW (v rows scaled by lam0), dve and dlam for qkv = [q, k, lam0 * x Wv^T + lam1 * ve]."""
    c = x.shape[1]
    dw = (dy.t() @ x).float()
    dwv = dw[2 * c :]
    dlam = torch.stack([(dwv * wb[2 * c :].float()).sum(), (dy[:, 2 * c :].float() * ve.float()).sum()])
    dw = torch.cat((dw[: 2 * c], dwv * lam[0]), dim=0)
    return dw, dy[:, 2 * c :] * lam[1].to(dy.dtype), dlam


_COMPILED_VEQKV_WGRAD = None


class _Fp8QkvVe(torch.autograd.Function):
    """[q, k, lam0 * v + lam1 * ve] from the NKI FP8 QKV forward with the mix in its epilogue."""

    @staticmethod
    def forward(ctx, x, w, ve, lam):
        wb, sc = _COMPILED_LIN8_PREP(w)
        lam32 = lam.detach().float().contiguous()
        ctx.save_for_backward(x, wb, sc, ve, lam32)
        return lin8ve_fwd[2](x, wb, sc, ve, lam32)

    @staticmethod
    def backward(ctx, dy):
        x, wb, sc, ve, lam32 = ctx.saved_tensors
        g = dy.contiguous()
        dx = lin8ve_bwd_v[2](g, wb, sc, lam32)
        dw, dve, dlam = _COMPILED_VEQKV_WGRAD(g, x, ve, lam32, wb)
        return dx, dw, dve, dlam



# Fused FP8 QKV projection + value-embedding mix + RoPE + QK RMSNorm (training only).
# One 512-token unit per iteration: partition p holds tokens 4p..4p+3 of the unit, so every
# head-major store is a 1 KB contiguous run per partition. The GEMM epilogue evicts PSUM to a
# bf16 [128, 4 * 3C] tile (identical rounding to lin8(ve)_fwd), then the v4 RoPE/norm math runs
# on that tile on VectorE -- the engine lin8_fwd leaves idle -- instead of in a second kernel.
if _NKI_AVAILABLE:

    _QR_G = 2   # 4 at width 1024; 2 is 11-12% faster at 1536 and bitwise equal (support/check_qrg.py)
    _QR_SIN_ENGINE_FWD = nisa.unknown_engine  # GpSimd ICEs on the broadcast table APs (NCC_IB INTERNAL_ERROR)
    _QR_SIN_ENGINE_BWD = nisa.unknown_engine
    _QR_FWD_SCALARE_HEADS = 4   # last n q|k heads: final rstd scale on ScalarE (VectorE is the fwd bottleneck)


    def _qr_rope_bf16(src, src_ps, src_hs, src_off, dst, NH, cos_sb, sin_sb, tf, tab_off, inverse, sum_dtype,
                      sin_engine):
        """_qkv4__rope_bf16 for one slot (S=1), with the two sin half-products on `sin_engine`."""
        D = _qkv4_HEAD_DIM
        F = NH * D
        prod = nl.ndarray((_qkv4_P_TILE, F), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=_qkv4__v(prod, F, F, 1, D, NH, 0, D),
                           data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off, D),
                           data2=_qkv4__v(cos_sb, tf, D, 1, 0, NH, tab_off, D), op=nl.multiply)
        sin_lo, sin_hi = (tab_off + _qkv4_HALF, tab_off) if inverse else (tab_off, tab_off + _qkv4_HALF)
        tmp = nl.ndarray((_qkv4_P_TILE, F), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=_qkv4__v(tmp, F, F, 1, D, NH, 0, _qkv4_HALF),
                           data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off + _qkv4_HALF, _qkv4_HALF),
                           data2=_qkv4__v(sin_sb, tf, D, 1, 0, NH, sin_lo, _qkv4_HALF), op=nl.multiply,
                           engine=sin_engine)
        nisa.tensor_tensor(dst=_qkv4__v(tmp, F, F, 1, D, NH, _qkv4_HALF, _qkv4_HALF),
                           data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off, _qkv4_HALF),
                           data2=_qkv4__v(sin_sb, tf, D, 1, 0, NH, sin_hi, _qkv4_HALF), op=nl.multiply,
                           engine=sin_engine)
        nisa.tensor_tensor(dst=dst, data1=prod, data2=tmp, op=nl.add)

    @nki.jit
    def lin8rope_fwd(x, w, scales, cos, sin, ve, lam):
        """q, k, v [B, H, T, 128] and rstd [N, 2H] from h [N, C] (RMS-normed), W [3C, C].

        ve/lam may be None (no value-embedding mix). cos/sin: bf16 [T, 128].
        """
        M, K = x.shape
        N3 = w.shape[0]
        C = N3 // 3
        D = _qkv4_HEAD_DIM
        H = C // D
        NH = 2 * H
        F = 2 * C
        G = _QR_G
        GD = G * D
        T = cos.shape[0]
        B = M // T
        n_blk = T // (_L8_P * G)
        KB = K // _L8_P
        NT = N3 // _L8_P
        has_ve = ve != None  # noqa: E711
        _qkv4_kernel_assert(T % (_L8_P * G) == 0, f"T={T} must be a multiple of {_L8_P * G}")
        _qkv4_kernel_assert(M % T == 0, f"M={M} must be a multiple of T={T}")
        _qkv4_kernel_assert(N3 % 512 == 0 and C % D == 0, "unsupported width")

        q_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        k_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        v_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        rstd_hbm = nl.ndarray((M, NH), dtype=nl.float32, buffer=nl.shared_hbm)

        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        V0 = 2 * C
        if has_ve:
            lm = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=lm, src=lam.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
            cv = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=cv, data=sc[0:_L8_P, 1:2], op0=nl.multiply, operand0=lm[0:_L8_P, 0:1])
        wt = nl.ndarray((_L8_P, KB, N3), dtype=_L8_F8, buffer=nl.sbuf)  # [k, kb, n] = W[n, kb*128+k]
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P:(nt + 1) * _L8_P, 0:K])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_L8_P, 8, _L8_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_L8_P, i, 0:_L8_P],
                                      data=wn[0:_L8_P, (g0 + i) * _L8_P:(g0 + i + 1) * _L8_P],
                                      engine=nisa.engine.tensor)
                nisa.activation(dst=wt[0:_L8_P, g0:g0 + m, nt * _L8_P:(nt + 1) * _L8_P], op=nl.copy,
                                data=tp[0:_L8_P, 0:m, 0:_L8_P], scale=sc[0:_L8_P, 0:1])

        eps_sb = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=_qkv4_RMS_EPS)
        cos_sb, tf = _qkv4__load_table(cos, T, G)
        sin_sb, _ = _qkv4__load_table(sin, T, G)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)

        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _L8_P * G
                head_off = b * H * T * D + blk * _L8_P * GD
                xs4 = nl.ndarray((_L8_P, G * K), dtype=x.dtype, buffer=nl.sbuf)       # (j, k)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs4,
                              src=x.ap(pattern=[[G * K, _L8_P], [1, G * K]], offset=row0 * K))
                if has_ve:
                    vs4 = nl.ndarray((_L8_P, G * C), dtype=x.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vs4,
                                  src=ve.ap(pattern=[[G * C, _L8_P], [1, G * C]], offset=row0 * C))
                ys = nl.ndarray((_L8_P, G * N3), dtype=x.dtype, buffer=nl.sbuf)      # (j, n)
                for j in range(G):
                    xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
                    for g0 in range(0, KB, 8):
                        m = min(8, KB - g0)
                        tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x.dtype, buffer=nl.psum)
                        for i in range(m):
                            kb = g0 + i
                            nisa.nc_transpose(dst=tpx[0:_L8_P, i, 0:_L8_P],
                                              data=xs4[0:_L8_P, j * K + kb * _L8_P:j * K + (kb + 1) * _L8_P],
                                              engine=nisa.engine.tensor)
                        nisa.activation(dst=xt[0:_L8_P, g0:g0 + m, 0:_L8_P], op=nl.copy,
                                        data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)
                    for nb in range(N3 // 512):
                        ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                        for s in range(KB // 2):
                            nisa.nc_matmul(dst=ps, stationary=xt[0:_L8_P, 2 * s:2 * s + 2, 0:_L8_P],
                                           moving=wt[0:_L8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512],
                                           perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                        c0 = j * N3 + nb * 512
                        if has_ve and nb * 512 >= V0:
                            j0 = nb * 512 - V0
                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps, scale=cv)
                            nisa.scalar_tensor_tensor(dst=ys[0:_L8_P, c0:c0 + 512],
                                                      data=vs4[0:_L8_P, j * C + j0:j * C + j0 + 512],
                                                      op0=nl.multiply, operand0=lm[0:_L8_P, 1:2],
                                                      op1=nl.add, operand1=ys[0:_L8_P, c0:c0 + 512])
                        else:
                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps,
                                            scale=sc[0:_L8_P, 1:2])
                # v: (j, h, d) columns of ys straight into head-major HBM
                nisa.dma_copy(dst=v_hbm.ap(pattern=[[GD, _L8_P], [D, G], [T * D, H], [1, D]], offset=head_off),
                              src=ys.ap(pattern=[[G * N3, _L8_P], [N3, G], [D, H], [1, D]], offset=V0))
                out_sb = nl.ndarray((_L8_P, NH * GD), dtype=x.dtype, buffer=nl.sbuf)   # (h, j, d)
                rstd_sb = nl.ndarray((_L8_P, G * NH), dtype=nl.float32, buffer=nl.sbuf)  # (j, h)
                for j in range(G):
                    tab_off = blk * GD + j * D
                    y = nl.ndarray((_L8_P, F), dtype=x.dtype, buffer=nl.sbuf)
                    _qr_rope_bf16(ys, G * N3, D, j * N3, y, NH, cos_sb, sin_sb, tf, tab_off,
                                  inverse=False, sum_dtype=x.dtype, sin_engine=_QR_SIN_ENGINE_FWD)
                    sq = nl.ndarray((_L8_P, F), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=sq, op=nl.square, data=y)
                    sumsq = nl.ndarray((_L8_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=sumsq, op=nl.add,
                                       data=sq.ap(pattern=[[F, _L8_P], [D, NH], [1, D]], offset=0), axis=2)
                    nisa.activation(dst=rstd_sb[0:_L8_P, j * NH:(j + 1) * NH], op=nl.rsqrt,
                                    data=sumsq, scale=1.0 / D, bias=eps_sb)
                    HV = NH - _QR_FWD_SCALARE_HEADS
                    nisa.tensor_tensor(dst=_qkv4__v(out_sb, NH * GD, D, 1, GD, HV, j * D, D),
                                       data1=_qkv4__v(y, F, F, 1, D, HV, 0, D),
                                       data2=_qkv4__col_bcast(rstd_sb, G * NH, NH, 1, HV, j * NH),
                                       op=nl.multiply)
                    for hh in range(HV, NH):
                        o0 = hh * GD + j * D
                        cidx = j * NH + hh
                        nisa.activation(dst=out_sb[0:_L8_P, o0:o0 + D], op=nl.copy,
                                        data=y[0:_L8_P, hh * D:(hh + 1) * D],
                                        scale=rstd_sb[0:_L8_P, cidx:cidx + 1])
                nisa.dma_copy(dst=q_hbm.ap(pattern=[[GD, _L8_P], [T * D, H], [1, GD]], offset=head_off),
                              src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, 0, GD))
                nisa.dma_copy(dst=k_hbm.ap(pattern=[[GD, _L8_P], [T * D, H], [1, GD]], offset=head_off),
                              src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, H * GD, GD))
                nisa.dma_copy(dst=rstd_hbm.ap(pattern=[[G * NH, _L8_P], [1, G * NH]], offset=row0 * NH),
                              src=rstd_sb)
        return q_hbm, k_hbm, v_hbm, rstd_hbm


    @nki.jit
    def ropenorm_bwd2(dq, dk, dv, q, k, cos, sin, rstd):
        """dqkv [N, 3C] token-major from dq, dk, dv and the saved post-norm q, k (all [B, H, T, 128]).

        With z = rope(x) and out = z * rstd:  dz = rstd * (dout - out * mean(dout * out)),
        dx = R^T dz.  Algebraically identical to qkv_rope_norm_bwd, without needing x.
        """
        B, H, T, D = q.shape
        C = H * D
        NH = 2 * H
        F = 2 * C
        G = _QR_G
        GD = G * D
        N = B * T
        n_blk = T // (_qkv4_P_TILE * G)
        dqkv_hbm = nl.ndarray((N, 3 * C), dtype=q.dtype, buffer=nl.shared_hbm)
        cos_sb, tf = _qkv4__load_table(cos, T, G)
        sin_sb, _ = _qkv4__load_table(sin, T, G)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)
        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _qkv4_P_TILE * G
                head_off = b * H * T * D + blk * _qkv4_P_TILE * GD
                do_sb = nl.ndarray((_qkv4_P_TILE, NH * GD), dtype=q.dtype, buffer=nl.sbuf)    # (h, j, d)
                o_sb = nl.ndarray((_qkv4_P_TILE, NH * GD), dtype=q.dtype, buffer=nl.sbuf)     # (h, j, d)
                hp = [[GD, _qkv4_P_TILE], [T * D, H], [1, GD]]
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, 0, GD), src=dq.ap(pattern=hp, offset=head_off))
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, H * GD, GD), src=dk.ap(pattern=hp, offset=head_off))
                nisa.dma_copy(dst=_qkv4__v(o_sb, NH * GD, 0, 1, GD, H, 0, GD), src=q.ap(pattern=hp, offset=head_off))
                nisa.dma_copy(dst=_qkv4__v(o_sb, NH * GD, 0, 1, GD, H, H * GD, GD), src=k.ap(pattern=hp, offset=head_off))
                rstd_sb = nl.ndarray((_qkv4_P_TILE, G * NH), dtype=nl.float32, buffer=nl.sbuf)  # (j, h)
                nisa.dma_copy(dst=rstd_sb, src=rstd.ap(pattern=[[G * NH, _qkv4_P_TILE], [1, G * NH]], offset=row0 * NH))
                out_sb = nl.ndarray((_qkv4_P_TILE, G * 3 * C), dtype=q.dtype, buffer=nl.sbuf)  # token rows (j, n)
                nisa.dma_copy(dst=out_sb.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [3 * C, G], [D, H], [1, D]], offset=F),
                              src=dv.ap(pattern=[[GD, _qkv4_P_TILE], [D, G], [T * D, H], [1, D]], offset=head_off))
                for j in range(G):
                    tab_off = blk * GD + j * D
                    # prod = dout * out (bf16), m = -mean over d (fp32)
                    prod = nl.ndarray((_qkv4_P_TILE, F), dtype=q.dtype, buffer=nl.sbuf)       # (h, d)
                    nisa.tensor_tensor(dst=_qkv4__v(prod, F, 0, 1, D, NH, 0, D),
                                       data1=_qkv4__v(do_sb, NH * GD, 0, 1, GD, NH, j * D, D),
                                       data2=_qkv4__v(o_sb, NH * GD, 0, 1, GD, NH, j * D, D), op=nl.multiply)
                    dot = nl.ndarray((_qkv4_P_TILE, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=dot, op=nl.add,
                                       data=prod.ap(pattern=[[F, _qkv4_P_TILE], [D, NH], [1, D]], offset=0), axis=2)
                    negm = nl.ndarray((_qkv4_P_TILE, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=negm, data=dot, op0=nl.multiply, operand0=-1.0 / D)
                    a = nl.ndarray((_qkv4_P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
                    dz = nl.ndarray((_qkv4_P_TILE, F), dtype=q.dtype, buffer=nl.sbuf)
                    for hh in range(NH):
                        o0 = hh * GD + j * D
                        cidx = j * NH + hh
                        # VectorE: a = out * (-m) + dout  (fp32), one op per head
                        nisa.scalar_tensor_tensor(dst=a[0:_qkv4_P_TILE, hh * D:(hh + 1) * D],
                                                  data=o_sb[0:_qkv4_P_TILE, o0:o0 + D],
                                                  op0=nl.multiply, operand0=negm[0:_qkv4_P_TILE, hh:hh + 1],
                                                  op1=nl.add, operand1=do_sb[0:_qkv4_P_TILE, o0:o0 + D])
                        # ScalarE: dz = bf16(a * rstd)
                        nisa.activation(dst=dz[0:_qkv4_P_TILE, hh * D:(hh + 1) * D], op=nl.copy,
                                        data=a[0:_qkv4_P_TILE, hh * D:(hh + 1) * D],
                                        scale=rstd_sb[0:_qkv4_P_TILE, cidx:cidx + 1])
                    # dx = R^T dz straight into the token-major q|k columns of slot j
                    _qr_rope_bf16(dz, F, D, 0,
                                  out_sb.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [1, F]], offset=j * 3 * C),
                                  NH, cos_sb, sin_sb, tf, tab_off, inverse=True, sum_dtype=q.dtype,
                                  sin_engine=_QR_SIN_ENGINE_BWD)
                nisa.dma_copy(dst=dqkv_hbm.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [1, G * 3 * C]], offset=row0 * 3 * C),
                              src=out_sb)
        return dqkv_hbm


class _Fp8QkvRope(torch.autograd.Function):
    """h [N, C] -> RoPE'd, QK-normed q, k and v [B, H, T, D] in one NKI kernel (VE mix optional)."""

    @staticmethod
    def forward(ctx, x, w, ve, lam, cos2d, sin2d):
        wb, sc = _COMPILED_LIN8_PREP(w)
        lam32 = lam.detach().float().contiguous() if lam is not None else None
        q, k, v, rstd = lin8rope_fwd[2](x, wb, sc, cos2d, sin2d, ve, lam32)
        ctx.has_ve = ve is not None
        ctx.save_for_backward(x, wb, sc, *( (ve, lam32) if ve is not None else ()), q, k, rstd, cos2d, sin2d)
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        saved = ctx.saved_tensors
        if ctx.has_ve:
            x, wb, sc, ve, lam32, q, k, rstd, cos2d, sin2d = saved
        else:
            x, wb, sc, q, k, rstd, cos2d, sin2d = saved
        g = ropenorm_bwd2[2](dq.contiguous(), dk.contiguous(), dv.contiguous(), q, k, cos2d, sin2d, rstd)
        if ctx.has_ve:
            dx = lin8ve_bwd_v[2](g, wb, sc, lam32)
            dw, dve, dlam = _COMPILED_VEQKV_WGRAD(g, x, ve, lam32, wb)
            return dx, dw, dve, dlam, None, None
        return lin8_bwd_v[2](g, wb, sc), _COMPILED_LIN8_BWD(g, x), None, None, None, None



# ---------------------------------------------------------------------------------------------
# Partition-major (PM) attention path (training only). See ATTN_PM.
if _NKI_AVAILABLE:

    _PM_P = 128

    def _pm_load_table(tab, T):
        """[128, (T/128)*D] bf16 table tile: partition p, tile t holds position t*128 + p."""
        D = _qkv4_HEAD_DIM
        NT = T // _PM_P
        t_sb = nl.ndarray((_PM_P, NT * D), dtype=tab.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=t_sb, src=tab.ap(pattern=[[D, _PM_P], [_PM_P * D, NT], [1, D]], offset=0))
        return t_sb, NT * D

    @nki.jit
    def lin8rope_fwd_pm(x, w, scales, cos, sin, ve, lam):
        """lin8rope_fwd writing q, k, v in PM layout. Slot j of a 512-token unit is the natural
        128-token tile 4*blk + j (partition p = token p of the tile)."""
        M, K = x.shape
        N3 = w.shape[0]
        C = N3 // 3
        D = _qkv4_HEAD_DIM
        H = C // D
        NH = 2 * H
        F = 2 * C
        G = _QR_G
        GD = G * D
        T = cos.shape[0]
        NT = T // _PM_P
        B = M // T
        n_blk = T // (_L8_P * G)
        KB = K // _L8_P
        NTW = N3 // _L8_P
        has_ve = ve != None  # noqa: E711
        _qkv4_kernel_assert(T % (_L8_P * G) == 0, f"T={T} must be a multiple of {_L8_P * G}")

        q_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        k_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        v_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        rstd_hbm = nl.ndarray((M, NH), dtype=nl.float32, buffer=nl.shared_hbm)

        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        V0 = 2 * C
        if has_ve:
            lm = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=lm, src=lam.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
            cv = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=cv, data=sc[0:_L8_P, 1:2], op0=nl.multiply, operand0=lm[0:_L8_P, 0:1])
        wt = nl.ndarray((_L8_P, KB, N3), dtype=_L8_F8, buffer=nl.sbuf)
        for nt in range(NTW):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P:(nt + 1) * _L8_P, 0:K])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_L8_P, 8, _L8_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_L8_P, i, 0:_L8_P],
                                      data=wn[0:_L8_P, (g0 + i) * _L8_P:(g0 + i + 1) * _L8_P],
                                      engine=nisa.engine.tensor)
                nisa.activation(dst=wt[0:_L8_P, g0:g0 + m, nt * _L8_P:(nt + 1) * _L8_P], op=nl.copy,
                                data=tp[0:_L8_P, 0:m, 0:_L8_P], scale=sc[0:_L8_P, 0:1])

        eps_sb = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=_qkv4_RMS_EPS)
        cos_sb, tf = _pm_load_table(cos, T)
        sin_sb, _ = _pm_load_table(sin, T)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)

        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _L8_P * G
                pm_off = b * H * T * D + blk * GD           # (b*H + h)*T*D + p*NT*D + (4*blk + j)*D
                xs4 = nl.ndarray((_L8_P, G * K), dtype=x.dtype, buffer=nl.sbuf)       # (j, k)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs4,
                              src=x.ap(pattern=[[K, _L8_P], [_L8_P * K, G], [1, K]], offset=row0 * K))
                if has_ve:
                    vs4 = nl.ndarray((_L8_P, G * C), dtype=x.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vs4,
                                  src=ve.ap(pattern=[[C, _L8_P], [_L8_P * C, G], [1, C]], offset=row0 * C))
                ys = nl.ndarray((_L8_P, G * N3), dtype=x.dtype, buffer=nl.sbuf)      # (j, n)
                for j in range(G):
                    xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
                    for g0 in range(0, KB, 8):
                        m = min(8, KB - g0)
                        tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x.dtype, buffer=nl.psum)
                        for i in range(m):
                            kb = g0 + i
                            nisa.nc_transpose(dst=tpx[0:_L8_P, i, 0:_L8_P],
                                              data=xs4[0:_L8_P, j * K + kb * _L8_P:j * K + (kb + 1) * _L8_P],
                                              engine=nisa.engine.tensor)
                        nisa.activation(dst=xt[0:_L8_P, g0:g0 + m, 0:_L8_P], op=nl.copy,
                                        data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)
                    for nb in range(N3 // 512):
                        ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                        for s in range(KB // 2):
                            nisa.nc_matmul(dst=ps, stationary=xt[0:_L8_P, 2 * s:2 * s + 2, 0:_L8_P],
                                           moving=wt[0:_L8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512],
                                           perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                        c0 = j * N3 + nb * 512
                        if has_ve and nb * 512 >= V0:
                            j0 = nb * 512 - V0
                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps, scale=cv)
                            nisa.scalar_tensor_tensor(dst=ys[0:_L8_P, c0:c0 + 512],
                                                      data=vs4[0:_L8_P, j * C + j0:j * C + j0 + 512],
                                                      op0=nl.multiply, operand0=lm[0:_L8_P, 1:2],
                                                      op1=nl.add, operand1=ys[0:_L8_P, c0:c0 + 512])
                        else:
                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps,
                                            scale=sc[0:_L8_P, 1:2])
                # v: (p, h, j, d) -> PM, 512 contiguous bytes per (partition, head)
                nisa.dma_copy(dst=v_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [D, G], [1, D]], offset=pm_off),
                              src=ys.ap(pattern=[[G * N3, _L8_P], [D, H], [N3, G], [1, D]], offset=V0))
                out_sb = nl.ndarray((_L8_P, NH * GD), dtype=x.dtype, buffer=nl.sbuf)   # (h, j, d)
                rstd_sb = nl.ndarray((_L8_P, G * NH), dtype=nl.float32, buffer=nl.sbuf)  # (j, h)
                for j in range(G):
                    tab_off = (blk * G + j) * D
                    y = nl.ndarray((_L8_P, F), dtype=x.dtype, buffer=nl.sbuf)
                    _qr_rope_bf16(ys, G * N3, D, j * N3, y, NH, cos_sb, sin_sb, tf, tab_off,
                                  inverse=False, sum_dtype=x.dtype, sin_engine=_QR_SIN_ENGINE_FWD)
                    sq = nl.ndarray((_L8_P, F), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=sq, op=nl.square, data=y)
                    sumsq = nl.ndarray((_L8_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=sumsq, op=nl.add,
                                       data=sq.ap(pattern=[[F, _L8_P], [D, NH], [1, D]], offset=0), axis=2)
                    nisa.activation(dst=rstd_sb[0:_L8_P, j * NH:(j + 1) * NH], op=nl.rsqrt,
                                    data=sumsq, scale=1.0 / D, bias=eps_sb)
                    HV = NH - _QR_FWD_SCALARE_HEADS
                    nisa.tensor_tensor(dst=_qkv4__v(out_sb, NH * GD, D, 1, GD, HV, j * D, D),
                                       data1=_qkv4__v(y, F, F, 1, D, HV, 0, D),
                                       data2=_qkv4__col_bcast(rstd_sb, G * NH, NH, 1, HV, j * NH),
                                       op=nl.multiply)
                    for hh in range(HV, NH):
                        o0 = hh * GD + j * D
                        cidx = j * NH + hh
                        nisa.activation(dst=out_sb[0:_L8_P, o0:o0 + D], op=nl.copy,
                                        data=y[0:_L8_P, hh * D:(hh + 1) * D],
                                        scale=rstd_sb[0:_L8_P, cidx:cidx + 1])
                nisa.dma_copy(dst=q_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off),
                              src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, 0, GD))
                nisa.dma_copy(dst=k_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off),
                              src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, H * GD, GD))
                nisa.dma_copy(dst=rstd_hbm.ap(pattern=[[NH, _L8_P], [_L8_P * NH, G], [1, NH]], offset=row0 * NH),
                              src=rstd_sb)
        return q_hbm, k_hbm, v_hbm, rstd_hbm


    @nki.jit
    def ropenorm_bwd2_pm(dq, dk, dv, q, k, cos, sin, rstd):
        """ropenorm_bwd2 with dq, dk, dv, q, k in PM layout; dqkv [N, 3C] token-major."""
        B, H, T, D = q.shape
        C = H * D
        NH = 2 * H
        F = 2 * C
        G = _QR_G
        GD = G * D
        N = B * T
        NT = T // _PM_P
        n_blk = T // (_PM_P * G)
        dqkv_hbm = nl.ndarray((N, 3 * C), dtype=q.dtype, buffer=nl.shared_hbm)
        cos_sb, tf = _pm_load_table(cos, T)
        sin_sb, _ = _pm_load_table(sin, T)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)
        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _PM_P * G
                pm_off = b * H * T * D + blk * GD
                hp = [[NT * D, _PM_P], [T * D, H], [1, GD]]
                do_sb = nl.ndarray((_PM_P, NH * GD), dtype=q.dtype, buffer=nl.sbuf)    # (h, j, d)
                o_sb = nl.ndarray((_PM_P, NH * GD), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, 0, GD), src=dq.ap(pattern=hp, offset=pm_off))
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, H * GD, GD), src=dk.ap(pattern=hp, offset=pm_off))
                nisa.dma_copy(dst=_qkv4__v(o_sb, NH * GD, 0, 1, GD, H, 0, GD), src=q.ap(pattern=hp, offset=pm_off))
                nisa.dma_copy(dst=_qkv4__v(o_sb, NH * GD, 0, 1, GD, H, H * GD, GD), src=k.ap(pattern=hp, offset=pm_off))
                rstd_sb = nl.ndarray((_PM_P, G * NH), dtype=nl.float32, buffer=nl.sbuf)  # (j, h)
                nisa.dma_copy(dst=rstd_sb, src=rstd.ap(pattern=[[NH, _PM_P], [_PM_P * NH, G], [1, NH]], offset=row0 * NH))
                out_sb = nl.ndarray((_PM_P, G * 3 * C), dtype=q.dtype, buffer=nl.sbuf)  # (j, n)
                # dv: PM (p, h, j, d) -> v columns of the token rows (p, j, h, d)
                nisa.dma_copy(dst=out_sb.ap(pattern=[[G * 3 * C, _PM_P], [3 * C, G], [D, H], [1, D]], offset=F),
                              src=dv.ap(pattern=[[NT * D, _PM_P], [D, G], [T * D, H], [1, D]], offset=pm_off))
                for j in range(G):
                    tab_off = (blk * G + j) * D
                    prod = nl.ndarray((_PM_P, F), dtype=q.dtype, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=_qkv4__v(prod, F, 0, 1, D, NH, 0, D),
                                       data1=_qkv4__v(do_sb, NH * GD, 0, 1, GD, NH, j * D, D),
                                       data2=_qkv4__v(o_sb, NH * GD, 0, 1, GD, NH, j * D, D), op=nl.multiply)
                    dot = nl.ndarray((_PM_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=dot, op=nl.add,
                                       data=prod.ap(pattern=[[F, _PM_P], [D, NH], [1, D]], offset=0), axis=2)
                    negm = nl.ndarray((_PM_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=negm, data=dot, op0=nl.multiply, operand0=-1.0 / D)
                    a = nl.ndarray((_PM_P, F), dtype=nl.float32, buffer=nl.sbuf)
                    dz = nl.ndarray((_PM_P, F), dtype=q.dtype, buffer=nl.sbuf)
                    for hh in range(NH):
                        o0 = hh * GD + j * D
                        cidx = j * NH + hh
                        nisa.scalar_tensor_tensor(dst=a[0:_PM_P, hh * D:(hh + 1) * D],
                                                  data=o_sb[0:_PM_P, o0:o0 + D],
                                                  op0=nl.multiply, operand0=negm[0:_PM_P, hh:hh + 1],
                                                  op1=nl.add, operand1=do_sb[0:_PM_P, o0:o0 + D])
                        nisa.activation(dst=dz[0:_PM_P, hh * D:(hh + 1) * D], op=nl.copy,
                                        data=a[0:_PM_P, hh * D:(hh + 1) * D],
                                        scale=rstd_sb[0:_PM_P, cidx:cidx + 1])
                    _qr_rope_bf16(dz, F, D, 0,
                                  out_sb.ap(pattern=[[G * 3 * C, _PM_P], [1, F]], offset=j * 3 * C),
                                  NH, cos_sb, sin_sb, tf, tab_off, inverse=True, sum_dtype=q.dtype,
                                  sin_engine=_QR_SIN_ENGINE_BWD)
                nisa.dma_copy(dst=dqkv_hbm.ap(pattern=[[3 * C, _PM_P], [_PM_P * 3 * C, G], [1, 3 * C]], offset=row0 * 3 * C),
                              src=out_sb)
        return dqkv_hbm


    def _pm_te_transpose(dst_T, nat, NT, D, dtype):
        """dst_T [D, NT*128] = transpose of nat [128, NT*D] (tile t -> columns t*128..): TensorE + VectorE eviction."""
        for g4 in range((NT + 3) // 4):
            m = min(4, NT - g4 * 4)
            tp = nl.ndarray((D, 4 * _PM_P), dtype=dtype, buffer=nl.psum)
            for i in range(m):
                nisa.nc_transpose(dst=tp[0:D, i * _PM_P:(i + 1) * _PM_P], data=nat[0:_PM_P, (g4 * 4 + i) * D:(g4 * 4 + i + 1) * D])
            nisa.tensor_copy(dst=dst_T[0:D, g4 * 4 * _PM_P:(g4 * 4 + m) * _PM_P], src=tp[0:D, 0:m * _PM_P],
                             engine=nisa.vector_engine)


    @nki.jit
    def fa_attn_fwd_pm(q, k, v, scale):
        """fa_attn_fwd on PM q, k, v [BH, S, D]; returns PM o, lse [BH, 128, S/128] and Q^T, K^T, V^T [BH, D, S]."""
        BH, S, D = q.shape
        NT = S // _FA_P
        o_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        lse_hbm = nl.ndarray((BH, S), dtype=nl.float32, buffer=nl.shared_hbm)
        qT_hbm = nl.ndarray((BH, D, S), dtype=q.dtype, buffer=nl.shared_hbm)
        kT_hbm = nl.ndarray((BH, D, S), dtype=q.dtype, buffer=nl.shared_hbm)
        vT_hbm = nl.ndarray((BH, D, S), dtype=q.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid = nl.program_id(axis=0)
            npr = nl.num_programs(axes=0)
        else:
            pid = 0
            npr = 1
        per = BH // npr
        pm = [[NT * D, _FA_P], [1, NT * D]]
        for hi in nl.affine_range(per):
            h = pid * per + hi
            base = h * S * D
            q_nat = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
            k_nat = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
            v_nat = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=q_nat, src=q.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=k_nat, src=k.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=v_nat, src=v.ap(pattern=pm, offset=base))
            qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            vT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            _pm_te_transpose(qT, q_nat, NT, D, q.dtype)
            _pm_te_transpose(kT, k_nat, NT, D, q.dtype)
            _pm_te_transpose(vT, v_nat, NT, D, q.dtype)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=qT_hbm[h, 0:D, 0:S], src=qT)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=kT_hbm[h, 0:D, 0:S], src=kT)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vT_hbm[h, 0:D, 0:S], src=vT)
            v_aug = nl.ndarray((_FA_P, NT, D + 1), dtype=q.dtype, buffer=nl.sbuf)
            nisa.memset(dst=v_aug[0:_FA_P, 0:NT, D:D + 1], value=1.0)
            nisa.tensor_copy(dst=v_aug[0:_FA_P, 0:NT, 0:D], src=v_nat.ap(pattern=[[NT * D, _FA_P], [D, NT], [1, D]], offset=0),
                             engine=nisa.gpsimd_engine)
            SLOT = D + 1
            n_banks = (NT + 2) // 3
            acc = []
            for bk in range(n_banks):
                a_t = nl.ndarray((_FA_P, 3 * SLOT), dtype=nl.float32, buffer=nl.psum)
                nisa.memset(dst=a_t, value=0.0)
                acc.append(a_t)
            for kt in range(NT):
                q0 = kt * _FA_P
                width = S - q0
                pT = nl.ndarray((_FA_P, width), dtype=q.dtype, buffer=nl.sbuf)
                n_chunks = (width + 511) // 512
                for ci in range(n_chunks):
                    c0 = ci * 512
                    w = min(512, width - c0)
                    st = nl.ndarray((_FA_P, w), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=st, stationary=kT[0:D, q0:q0 + _FA_P], moving=qT[0:D, q0 + c0:q0 + c0 + w])
                    nisa.activation(dst=pT[0:_FA_P, c0:c0 + w], op=nl.exp, data=st, scale=scale)
                nisa.affine_select(dst=pT[0:_FA_P, 0:_FA_P], pattern=[[1, _FA_P]], channel_multiplier=-1,
                                   on_true_tile=pT[0:_FA_P, 0:_FA_P], on_false_value=0.0,
                                   cmp_op=nl.greater_equal, offset=0)
                for qt in range(kt, NT):
                    f0 = (qt - kt) * _FA_P
                    bk = qt // 3
                    j = qt % 3
                    nisa.nc_matmul(dst=acc[bk][0:_FA_P, j * SLOT:(j + 1) * SLOT], stationary=pT[0:_FA_P, f0:f0 + _FA_P],
                                   moving=v_aug[0:_FA_P, kt, 0:D + 1])
            o_bf = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
            lse_sb = nl.ndarray((_FA_P, NT), dtype=nl.float32, buffer=nl.sbuf)
            for bk in range(n_banks):
                n = min(3, NT - bk * 3)
                acc_sb = nl.ndarray((_FA_P, 3 * SLOT), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=acc_sb[0:_FA_P, 0:n * SLOT], src=acc[bk][0:_FA_P, 0:n * SLOT])
                sums = acc_sb.ap(pattern=[[3 * SLOT, _FA_P], [SLOT, n]], offset=D)
                rs = nl.ndarray((_FA_P, n), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=rs, data=sums)
                nisa.activation(dst=lse_sb[0:_FA_P, bk * 3:bk * 3 + n], op=nl.log, data=sums)
                nisa.tensor_tensor(dst=o_bf.ap(pattern=[[NT * D, _FA_P], [D, n], [1, D]], offset=bk * 3 * D),
                                   data1=acc_sb.ap(pattern=[[3 * SLOT, _FA_P], [SLOT, n], [1, D]], offset=0),
                                   data2=rs.ap(pattern=[[n, _FA_P], [1, n], [0, D]], offset=0),
                                   op=nl.multiply)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_hbm.ap(pattern=pm, offset=base), src=o_bf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=lse_hbm.ap(pattern=[[NT, _FA_P], [1, NT]], offset=h * S), src=lse_sb)
        return o_hbm, lse_hbm, qT_hbm, kT_hbm, vT_hbm


    def _pm_store_T(dst_hbm, acc, offset, n_tiles, NT, D, mult, dtype):
        """Write acc^T (acc fp32 [D, n_tiles*128]) * mult into PM rows: tile t at dst offset + t*D."""
        acc_bf = nl.ndarray((D, n_tiles * _FA_P), dtype=dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=acc_bf, data=acc, op0=nl.multiply, operand0=mult)
        out = nl.ndarray((_FA_P, n_tiles * D), dtype=dtype, buffer=nl.sbuf)
        for g4 in range((n_tiles + 3) // 4):
            m = min(4, n_tiles - g4 * 4)
            tp = nl.ndarray((_FA_P, 4 * D), dtype=dtype, buffer=nl.psum)
            for j in range(m):
                t = g4 * 4 + j
                nisa.nc_transpose(dst=tp[0:_FA_P, j * D:(j + 1) * D], data=acc_bf[0:D, t * _FA_P:(t + 1) * _FA_P])
            nisa.tensor_copy(dst=out[0:_FA_P, g4 * 4 * D:(g4 * 4 + m) * D], src=tp[0:_FA_P, 0:m * D])
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dst_hbm.ap(pattern=[[NT * D, _FA_P], [1, n_tiles * D]], offset=offset), src=out)


    @nki.jit
    def fa_attn_bwd_pm(q, k, v, o, dy, lse, scale, qT_in, kT_in, vT_in):
        """fa_attn_bwd with q, k, o, dy, dq, dk, dv in PM layout, lse PM, Q^T/K^T/V^T saved by the forward."""
        BH, S, D = q.shape
        NQ = S // _FA_P
        KT = 512
        NK = S // KT
        QG = 4
        NB = KT // _FA_P
        dq_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dk_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dv_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid = nl.program_id(axis=0)
            npr = nl.num_programs(axes=0)
        else:
            pid = 0
            npr = 1
        per = BH // npr
        pm = [[NQ * D, _FA_P], [1, NQ * D]]
        for hi in nl.affine_range(per):
            h = pid * per + hi
            base = h * S * D
            qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            vT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            dyT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=qT, src=qT_in[h, 0:D, 0:S])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=kT, src=kT_in[h, 0:D, 0:S])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vT, src=vT_in[h, 0:D, 0:S])
            k_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            q_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            dy_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            o_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=k_nat, src=k.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=q_nat, src=q.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dy_nat, src=dy.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_nat, src=o.ap(pattern=pm, offset=base))
            _pm_te_transpose(dyT, dy_nat, NQ, D, q.dtype)
            neg_lse = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=neg_lse, src=lse.ap(pattern=[[NQ, _FA_P], [1, NQ]], offset=h * S))
            nisa.tensor_scalar(dst=neg_lse, data=neg_lse, op0=nl.multiply, operand0=-1.0)
            prod = nl.ndarray((_FA_P, NQ * D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=dy_nat, data2=o_nat, op=nl.multiply)
            delta = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=delta, op=nl.add, data=prod.ap(pattern=[[NQ * D, _FA_P], [D, NQ], [1, D]], offset=0), axis=2)
            dk_acc = nl.ndarray((D, S), dtype=nl.float32, buffer=nl.sbuf)
            dv_acc = nl.ndarray((D, S), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=dk_acc, value=0.0)
            nisa.memset(dst=dv_acc, value=0.0)
            for g in range(NQ // QG):
                dq_ps = nl.ndarray((D, QG * _FA_P), dtype=nl.float32, buffer=nl.psum)
                nisa.memset(dst=dq_ps, value=0.0)
                for kt in range(NK):
                    req = []
                    for i in range(QG):
                        req.append((g * QG + i + 1) * _FA_P - 1 >= kt * KT)
                    n_req = 0
                    for i in range(QG):
                        if req[i]:
                            n_req += 1
                    if n_req == 0:
                        continue
                    Ps = []
                    dSs = []
                    for i in range(QG):
                        if not req[i]:
                            Ps.append(None)
                            dSs.append(None)
                            continue
                        qt = g * QG + i
                        s_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=s_ps, stationary=qT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=kT[0:D, kt * KT:(kt + 1) * KT])
                        p_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.activation(dst=p_sb, op=nl.exp, data=s_ps, bias=neg_lse[0:_FA_P, qt:qt + 1], scale=scale)
                        if qt * _FA_P < kt * KT + KT - 1:
                            nisa.affine_select(dst=p_sb, pattern=[[-1, KT]], channel_multiplier=1,
                                               on_true_tile=p_sb, on_false_value=0.0,
                                               cmp_op=nl.greater_equal, offset=qt * _FA_P - kt * KT)
                        dp_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dp_ps, stationary=dyT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=vT[0:D, kt * KT:(kt + 1) * KT])
                        ds_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=ds_sb, data=dp_ps, op0=nl.subtract, operand0=delta[0:_FA_P, qt:qt + 1],
                                                  op1=nl.multiply, operand1=p_sb)
                        Ps.append(p_sb)
                        dSs.append(ds_sb)
                    dv_ps = nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum)
                    dk_ps = nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum)
                    first = True
                    for i in range(QG):
                        if not req[i]:
                            continue
                        qt = g * QG + i
                        nisa.nc_matmul(dst=dv_ps, stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=Ps[i], accumulate=not first)
                        nisa.nc_matmul(dst=dk_ps, stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=dSs[i], accumulate=not first)
                        first = False
                    nisa.tensor_tensor(dst=dv_acc[0:D, kt * KT:(kt + 1) * KT], data1=dv_acc[0:D, kt * KT:(kt + 1) * KT], data2=dv_ps, op=nl.add)
                    nisa.tensor_tensor(dst=dk_acc[0:D, kt * KT:(kt + 1) * KT], data1=dk_acc[0:D, kt * KT:(kt + 1) * KT], data2=dk_ps, op=nl.add)
                    for kb in range(NB):
                        kg = kt * NB + kb
                        dsT_ps = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.psum)
                        for i in range(QG):
                            if req[i]:
                                nisa.nc_transpose(dst=dsT_ps[0:_FA_P, i * _FA_P:(i + 1) * _FA_P], data=dSs[i][0:_FA_P, kb * _FA_P:(kb + 1) * _FA_P])
                        dsT = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.sbuf)
                        if n_req < QG:
                            n_lead = QG - n_req
                            nisa.memset(dst=dsT[0:_FA_P, 0:n_lead * _FA_P], value=0.0)
                            nisa.tensor_copy(dst=dsT[0:_FA_P, n_lead * _FA_P:QG * _FA_P], src=dsT_ps[0:_FA_P, n_lead * _FA_P:QG * _FA_P])
                        else:
                            nisa.tensor_copy(dst=dsT, src=dsT_ps)
                        nisa.nc_matmul(dst=dq_ps, stationary=k_nat[0:_FA_P, kg * D:(kg + 1) * D], moving=dsT)
                _pm_store_T(dq_hbm, dq_ps, base + g * QG * D, QG, NQ, D, scale, q.dtype)
            _pm_store_T(dk_hbm, dk_acc, base, NQ, NQ, D, scale, q.dtype)
            _pm_store_T(dv_hbm, dv_acc, base, NQ, NQ, D, 1.0, q.dtype)
        return dq_hbm, dk_hbm, dv_hbm


    @nki.jit
    def fa_attn_bwd_pm2(q, k, v, o, dy, lse, scale, qT_in, kT_in, vT_in):
        """fa_attn_bwd_pm with dK/dV accumulated in PSUM for the whole head (#5).

        One [D, KT] PSUM bank per key block for each of dK and dV, accumulated across query
        groups, so the per-(group, key block) fp32 SBUF adds, the two memsets and the SBUF
        accumulators disappear; the stores read PSUM directly."""
        BH, S, D = q.shape
        NQ = S // _FA_P
        KT = 512
        NK = S // KT
        QG = 4
        NB = KT // _FA_P
        dq_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dk_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dv_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid = nl.program_id(axis=0)
            npr = nl.num_programs(axes=0)
        else:
            pid = 0
            npr = 1
        per = BH // npr
        pm = [[NQ * D, _FA_P], [1, NQ * D]]
        for hi in nl.affine_range(per):
            h = pid * per + hi
            base = h * S * D
            qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            vT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            dyT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=qT, src=qT_in[h, 0:D, 0:S])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=kT, src=kT_in[h, 0:D, 0:S])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vT, src=vT_in[h, 0:D, 0:S])
            k_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            q_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            dy_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            o_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=k_nat, src=k.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=q_nat, src=q.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dy_nat, src=dy.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_nat, src=o.ap(pattern=pm, offset=base))
            _pm_te_transpose(dyT, dy_nat, NQ, D, q.dtype)
            neg_lse = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=neg_lse, src=lse.ap(pattern=[[NQ, _FA_P], [1, NQ]], offset=h * S))
            nisa.tensor_scalar(dst=neg_lse, data=neg_lse, op0=nl.multiply, operand0=-1.0)
            prod = nl.ndarray((_FA_P, NQ * D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=dy_nat, data2=o_nat, op=nl.multiply)
            delta = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=delta, op=nl.add, data=prod.ap(pattern=[[NQ * D, _FA_P], [D, NQ], [1, D]], offset=0), axis=2)
            dv_pss = []
            dk_pss = []
            started = []
            for kt in range(NK):
                dv_pss.append(nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum))
                dk_pss.append(nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum))
                started.append(False)
            for g in range(NQ // QG):
                dq_ps = nl.ndarray((D, QG * _FA_P), dtype=nl.float32, buffer=nl.psum)
                nisa.memset(dst=dq_ps, value=0.0)
                for kt in range(NK):
                    req = []
                    for i in range(QG):
                        req.append((g * QG + i + 1) * _FA_P - 1 >= kt * KT)
                    n_req = 0
                    for i in range(QG):
                        if req[i]:
                            n_req += 1
                    if n_req == 0:
                        continue
                    Ps = []
                    dSs = []
                    for i in range(QG):
                        if not req[i]:
                            Ps.append(None)
                            dSs.append(None)
                            continue
                        qt = g * QG + i
                        s_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=s_ps, stationary=qT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=kT[0:D, kt * KT:(kt + 1) * KT])
                        p_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.activation(dst=p_sb, op=nl.exp, data=s_ps, bias=neg_lse[0:_FA_P, qt:qt + 1], scale=scale)
                        if qt * _FA_P < kt * KT + KT - 1:
                            nisa.affine_select(dst=p_sb, pattern=[[-1, KT]], channel_multiplier=1,
                                               on_true_tile=p_sb, on_false_value=0.0,
                                               cmp_op=nl.greater_equal, offset=qt * _FA_P - kt * KT)
                        dp_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dp_ps, stationary=dyT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=vT[0:D, kt * KT:(kt + 1) * KT])
                        ds_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=ds_sb, data=dp_ps, op0=nl.subtract, operand0=delta[0:_FA_P, qt:qt + 1],
                                                  op1=nl.multiply, operand1=p_sb)
                        Ps.append(p_sb)
                        dSs.append(ds_sb)
                    for i in range(QG):
                        if not req[i]:
                            continue
                        qt = g * QG + i
                        nisa.nc_matmul(dst=dv_pss[kt], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=Ps[i],
                                       accumulate=started[kt])
                        nisa.nc_matmul(dst=dk_pss[kt], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=dSs[i],
                                       accumulate=started[kt])
                        started[kt] = True
                    for kb in range(NB):
                        kg = kt * NB + kb
                        dsT_ps = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.psum)
                        for i in range(QG):
                            if req[i]:
                                nisa.nc_transpose(dst=dsT_ps[0:_FA_P, i * _FA_P:(i + 1) * _FA_P], data=dSs[i][0:_FA_P, kb * _FA_P:(kb + 1) * _FA_P])
                        dsT = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.sbuf)
                        if n_req < QG:
                            n_lead = QG - n_req
                            nisa.memset(dst=dsT[0:_FA_P, 0:n_lead * _FA_P], value=0.0)
                            nisa.tensor_copy(dst=dsT[0:_FA_P, n_lead * _FA_P:QG * _FA_P], src=dsT_ps[0:_FA_P, n_lead * _FA_P:QG * _FA_P])
                        else:
                            nisa.tensor_copy(dst=dsT, src=dsT_ps)
                        nisa.nc_matmul(dst=dq_ps, stationary=k_nat[0:_FA_P, kg * D:(kg + 1) * D], moving=dsT)
                _pm_store_T(dq_hbm, dq_ps, base + g * QG * D, QG, NQ, D, scale, q.dtype)
            for kt in range(NK):
                _pm_store_T(dk_hbm, dk_pss[kt], base + kt * NB * D, NB, NQ, D, scale, q.dtype)
                _pm_store_T(dv_hbm, dv_pss[kt], base + kt * NB * D, NB, NQ, D, 1.0, q.dtype)
        return dq_hbm, dk_hbm, dv_hbm


    # ---- merge / XSA-merge on PM inputs: one whole sequence (all heads, all 128-row tiles) per step ----
    def _pm_seq_load(dst, x_pm, b, H, T, D):
        """dst [128, H*T/128*D] (h, t, d) <- PM tensor of batch b: one contiguous run per (partition, head)."""
        NT = T // _PM_P
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dst,
                      src=x_pm.ap(pattern=[[NT * D, _PM_P], [T * D, H], [1, NT * D]], offset=b * H * T * D))


    def _pm_seq_store(x_pm, src, b, H, T, D):
        NT = T // _PM_P
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge,
                      dst=x_pm.ap(pattern=[[NT * D, _PM_P], [T * D, H], [1, NT * D]], offset=b * H * T * D), src=src)


    def _tok_rows(x_btc, b, T, C):
        """[B, T, C] HBM view [128, T/128, C]: partition p <- rows t*128 + p (2 KB rows)."""
        NT = T // _PM_P
        return x_btc.ap(pattern=[[C, _PM_P], [_PM_P * C, NT], [1, C]], offset=b * T * C)


    @nki.jit
    def merge_fwd_pm(y):
        """[B, T, C] merge of a PM [B, H, T, D] tensor."""
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PM_P
        out = nl.ndarray((B, T, C), dtype=y.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)
        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            y_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)     # (h, t, d)
            _pm_seq_load(y_sb, y, b, H, T, D)
            o_sb = nl.ndarray((_PM_P, NT * C), dtype=y.dtype, buffer=nl.sbuf)          # (t, h, d)
            for h in range(H):
                nisa.tensor_copy(dst=o_sb.ap(pattern=[[NT * C, _PM_P], [C, NT], [1, D]], offset=h * D),
                                 src=y_sb.ap(pattern=[[H * NT * D, _PM_P], [D, NT], [1, D]], offset=h * NT * D),
                                 engine=_PM_MERGE_COPY_ENGINES[h % 2])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=_tok_rows(out, b, T, C), src=o_sb)
        return out


    @nki.jit
    def merge_bwd_pm(dout, H=8):
        """PM dy [B, H, T, D] from dout [B, T, C]."""
        B, T, C = dout.shape
        D = C // H
        NT = T // _PM_P
        dy = nl.ndarray((B, H, T, D), dtype=dout.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)
        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            d_sb = nl.ndarray((_PM_P, NT * C), dtype=dout.dtype, buffer=nl.sbuf)       # (t, h, d)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=d_sb, src=_tok_rows(dout, b, T, C))
            y_sb = nl.ndarray((_PM_P, H * NT * D), dtype=dout.dtype, buffer=nl.sbuf)   # (h, t, d)
            for h in range(H):
                nisa.tensor_copy(dst=y_sb.ap(pattern=[[H * NT * D, _PM_P], [D, NT], [1, D]], offset=h * NT * D),
                                 src=d_sb.ap(pattern=[[NT * C, _PM_P], [C, NT], [1, D]], offset=h * D),
                                 engine=_PM_MERGE_COPY_ENGINES[h % 2])
            _pm_seq_store(dy, y_sb, b, H, T, D)
        return dy


    @nki.jit
    def xsa_merge_fwd_pm(y, v):
        """xsa_merge_fwd on PM y, v: out [B, T, C] = merge(y - (y.v / max(v.v, eps)) v)."""
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PM_P
        out = nl.ndarray((B, T, C), dtype=y.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)
        hv = [[H * NT * D, _PM_P], [NT * D, H], [1, D]]      # [128, H, D] view of tile t in an (h, t, d) tile
        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            y_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            v_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            _pm_seq_load(y_sb, y, b, H, T, D)
            _pm_seq_load(v_sb, v, b, H, T, D)
            o_sb = nl.ndarray((_PM_P, NT * C), dtype=y.dtype, buffer=nl.sbuf)          # (t, h, d)
            for t in range(NT):
                yt = y_sb.ap(pattern=hv, offset=t * D)
                vt = v_sb.ap(pattern=hv, offset=t * D)
                prod = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod, data1=yt, data2=vt, op=nl.multiply)
                neg_yv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=neg_yv, op=nl.add, data=prod, axis=2, negate=True)
                vv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                junk = nl.ndarray((_PM_P, D), dtype=nl.float32, buffer=nl.sbuf)
                for h in range(H):
                    nisa.activation_reduce(dst=junk, op=nl.square,
                                           data=v_sb[0:_PM_P, h * NT * D + t * D:h * NT * D + (t + 1) * D],
                                           reduce_op=nl.add, reduce_res=vv[0:_PM_P, h:h + 1])
                nisa.tensor_scalar(dst=vv, data=vv, op0=nl.maximum, operand0=VV_EPS)
                rvv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=rvv, data=vv)
                neg_a = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=neg_a, data1=neg_yv, data2=rvv, op=nl.multiply)
                for h in range(H):
                    c0 = h * NT * D + t * D
                    nisa.scalar_tensor_tensor(dst=o_sb[0:_PM_P, t * C + h * D:t * C + (h + 1) * D],
                                              data=v_sb[0:_PM_P, c0:c0 + D],
                                              op0=nl.multiply, operand0=neg_a[0:_PM_P, h:h + 1],
                                              op1=nl.add, operand1=y_sb[0:_PM_P, c0:c0 + D])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=_tok_rows(out, b, T, C), src=o_sb)
        return out


    @nki.jit
    def xsa_merge_bwd_pm(dout, y, v):
        """xsa_merge_bwd on PM y, v; dy, dv returned in PM layout."""
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PM_P
        dy_out = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        dv_out = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)
        hv = [[H * NT * D, _PM_P], [NT * D, H], [1, D]]
        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            do_sb = nl.ndarray((_PM_P, NT * C), dtype=dout.dtype, buffer=nl.sbuf)      # (t, h, d)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=do_sb, src=_tok_rows(dout, b, T, C))
            y_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)      # (h, t, d)
            v_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            _pm_seq_load(y_sb, y, b, H, T, D)
            _pm_seq_load(v_sb, v, b, H, T, D)
            dy_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            dv_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            for t in range(NT):
                yt = y_sb.ap(pattern=hv, offset=t * D)
                vt = v_sb.ap(pattern=hv, offset=t * D)
                dot = do_sb.ap(pattern=[[NT * C, _PM_P], [D, H], [1, D]], offset=t * C)
                prod_yv = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod_yv, data1=yt, data2=vt, op=nl.multiply)
                yv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=yv, op=nl.add, data=prod_yv, axis=2)
                prod_dv = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod_dv, data1=dot, data2=vt, op=nl.multiply)
                dov = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                junk = nl.ndarray((_PM_P, D), dtype=nl.float32, buffer=nl.sbuf)
                for h in range(H):
                    nisa.activation_reduce(dst=junk, op=nl.copy, data=prod_dv[0:_PM_P, h, 0:D],
                                           reduce_op=nl.add, reduce_res=dov[0:_PM_P, h:h + 1])
                vv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                for h in range(H):
                    nisa.activation_reduce(dst=junk, op=nl.square,
                                           data=v_sb[0:_PM_P, h * NT * D + t * D:h * NT * D + (t + 1) * D],
                                           reduce_op=nl.add, reduce_res=vv[0:_PM_P, h:h + 1])
                nisa.tensor_scalar(dst=vv, data=vv, op0=nl.maximum, operand0=VV_EPS)
                rvv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=rvv, data=vv)
                a = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=a, data1=yv, data2=rvv, op=nl.multiply)
                neg_a = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=neg_a, data=a, op0=nl.multiply, operand0=-1.0)
                bb = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=bb, data1=dov, data2=rvv, op=nl.multiply)
                neg_b = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=neg_b, data=bb, op0=nl.multiply, operand0=-1.0)
                ab2 = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=ab2, data=a, op0=nl.multiply, operand0=2.0,
                                          op1=nl.multiply, operand1=bb)
                t1 = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                t2 = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                for h in range(H):
                    c0 = h * NT * D + t * D
                    do_h = do_sb[0:_PM_P, t * C + h * D:t * C + (h + 1) * D]
                    y_h = y_sb[0:_PM_P, c0:c0 + D]
                    v_h = v_sb[0:_PM_P, c0:c0 + D]
                    nisa.scalar_tensor_tensor(dst=dy_sb[0:_PM_P, c0:c0 + D], data=v_h,
                                              op0=nl.multiply, operand0=neg_b[0:_PM_P, h:h + 1],
                                              op1=nl.add, operand1=do_h)
                    nisa.activation(dst=t1[0:_PM_P, h, 0:D], op=nl.copy, data=do_h,
                                    scale=neg_a[0:_PM_P, h:h + 1])
                    nisa.scalar_tensor_tensor(dst=t2[0:_PM_P, h, 0:D], data=y_h,
                                              op0=nl.multiply, operand0=neg_b[0:_PM_P, h:h + 1],
                                              op1=nl.add, operand1=t1[0:_PM_P, h, 0:D])
                    nisa.scalar_tensor_tensor(dst=dv_sb[0:_PM_P, c0:c0 + D], data=v_h,
                                              op0=nl.multiply, operand0=ab2[0:_PM_P, h:h + 1],
                                              op1=nl.add, operand1=t2[0:_PM_P, h, 0:D])
            _pm_seq_store(dy_out, dy_sb, b, H, T, D)
            _pm_seq_store(dv_out, dv_sb, b, H, T, D)
        return dy_out, dv_out

    _PM_MERGE_COPY_ENGINES = (nisa.vector_engine, nisa.gpsimd_engine)

    # ---- #2: head merge (+XSA) fused with an FP8 out-projection, reading PM attention output ----
    def _xsa_tile_fwd(o_sb, y_sb, v_sb, t, H, NT, D, C):
        """o_sb[:, t*C:(t+1)*C] (h, d) <- y - (y.v / max(v.v, eps)) v for token tile t (as xsa_merge_fwd_pm)."""
        hv = [[H * NT * D, _PM_P], [NT * D, H], [1, D]]
        yt = y_sb.ap(pattern=hv, offset=t * D)
        vt = v_sb.ap(pattern=hv, offset=t * D)
        prod = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=yt, data2=vt, op=nl.multiply)
        neg_yv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=neg_yv, op=nl.add, data=prod, axis=2, negate=True)
        vv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
        junk = nl.ndarray((_PM_P, D), dtype=nl.float32, buffer=nl.sbuf)
        for h in range(H):
            nisa.activation_reduce(dst=junk, op=nl.square,
                                   data=v_sb[0:_PM_P, h * NT * D + t * D:h * NT * D + (t + 1) * D],
                                   reduce_op=nl.add, reduce_res=vv[0:_PM_P, h:h + 1])
        nisa.tensor_scalar(dst=vv, data=vv, op0=nl.maximum, operand0=VV_EPS)
        rvv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rvv, data=vv)
        neg_a = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=neg_a, data1=neg_yv, data2=rvv, op=nl.multiply)
        for h in range(H):
            c0 = h * NT * D + t * D
            nisa.scalar_tensor_tensor(dst=o_sb[0:_PM_P, t * C + h * D:t * C + (h + 1) * D],
                                      data=v_sb[0:_PM_P, c0:c0 + D],
                                      op0=nl.multiply, operand0=neg_a[0:_PM_P, h:h + 1],
                                      op1=nl.add, operand1=y_sb[0:_PM_P, c0:c0 + D])


    def _rows_to_fp8T(src, n_blocks, sc, dtype):
        """Per-row (token) dynamic FP8 quantisation + TensorE transpose of src [128, n_blocks*128].

        Returns (gt [128, n_blocks, 128] fp8 with gt[k, j, p] = src[p, j*128+k] * 240/amax_p,
        cx [128, 1] = amax_p * sc[:, 1] * 6/240, the per-token output descale)."""
        ga = nl.ndarray((_PM_P, n_blocks * _PM_P), dtype=dtype, buffer=nl.sbuf)
        nisa.activation(dst=ga, op=nl.abs, data=src)
        gmax = nl.ndarray((_PM_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=ga, axis=1)
        nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)
        gs = nl.ndarray((_PM_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=gs, data=gmax)
        nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)
        cx = nl.ndarray((_PM_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=cx, data=gmax, op0=nl.multiply, operand0=sc[0:_PM_P, 1:2],
                           op1=nl.multiply, operand1=6.0 / 240.0)
        gsc = nl.ndarray((_PM_P, n_blocks * _PM_P), dtype=dtype, buffer=nl.sbuf)
        nisa.activation(dst=gsc, op=nl.copy, data=src, scale=gs)
        gt = nl.ndarray((_PM_P, n_blocks, _PM_P), dtype=_L8_F8, buffer=nl.sbuf)
        for g0 in range(0, n_blocks, 8):
            m = min(8, n_blocks - g0)
            tpg = nl.ndarray((_PM_P, 8, _PM_P), dtype=dtype, buffer=nl.psum)
            for i in range(m):
                j = g0 + i
                nisa.nc_transpose(dst=tpg[0:_PM_P, i, 0:_PM_P], data=gsc[0:_PM_P, j * _PM_P:(j + 1) * _PM_P],
                                  engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=gt[0:_PM_P, g0:g0 + m, 0:_PM_P], src=tpg[0:_PM_P, 0:m, 0:_PM_P])
        return gt, cx


    def _fp8_rows_matmul(dst, gt, wmat, cx, n_k, n_out):
        """dst [128, n_out] = descale(cx) * (gt^T @ wmat) with double-row FP8, 512-wide PSUM banks."""
        for nb in range(n_out // 512):
            ps = nl.ndarray((_PM_P, 512), dtype=nl.float32, buffer=nl.psum)
            for s in range(n_k // 2):
                nisa.nc_matmul(dst=ps, stationary=gt[0:_PM_P, 2 * s:2 * s + 2, 0:_PM_P],
                               moving=wmat[0:_PM_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512],
                               perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
            nisa.activation(dst=dst[0:_PM_P, nb * 512:(nb + 1) * 512], op=nl.copy, data=ps, scale=cx)


    @nki.jit
    def proj8_fwd_pm(y, v, w, scales):
        """out = merge(y or XSA(y, v)) @ W^T for PM y, v [B, H, T, D]; FP8 double-row, per-token scales.

        Returns out [B, T, N] and the merged input m [B, T, C] (bf16, saved for the weight gradient)."""
        B, H, T, D = y.shape
        C = H * D
        N = w.shape[0]
        NT = T // _PM_P
        KB = C // _PM_P
        NW = N // _PM_P
        out = nl.ndarray((B, T, N), dtype=y.dtype, buffer=nl.shared_hbm)
        m_out = nl.ndarray((B, T, C), dtype=y.dtype, buffer=nl.shared_hbm)
        sc = nl.ndarray((_PM_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _PM_P], [1, 2]], offset=0))
        wt = nl.ndarray((_PM_P, KB, N), dtype=_L8_F8, buffer=nl.sbuf)  # [k, kb, n] = s W[n, kb*128+k]
        for nt in range(NW):
            wn = nl.ndarray((_PM_P, C), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _PM_P:(nt + 1) * _PM_P, 0:C])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_PM_P, 8, _PM_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_PM_P, i, 0:_PM_P],
                                      data=wn[0:_PM_P, (g0 + i) * _PM_P:(g0 + i + 1) * _PM_P],
                                      engine=nisa.engine.tensor)
                nisa.activation(dst=wt[0:_PM_P, g0:g0 + m, nt * _PM_P:(nt + 1) * _PM_P], op=nl.copy,
                                data=tp[0:_PM_P, 0:m, 0:_PM_P], scale=sc[0:_PM_P, 0:1])
        first_b, b_count = _xsa_program_shard(B)
        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            y_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)      # (h, t, d)
            _pm_seq_load(y_sb, y, b, H, T, D)
            o_sb = nl.ndarray((_PM_P, NT * C), dtype=y.dtype, buffer=nl.sbuf)          # (t, h, d)
            if v is None:
                for h in range(H):
                    nisa.tensor_copy(dst=o_sb.ap(pattern=[[NT * C, _PM_P], [C, NT], [1, D]], offset=h * D),
                                     src=y_sb.ap(pattern=[[H * NT * D, _PM_P], [D, NT], [1, D]], offset=h * NT * D),
                                     engine=_PM_MERGE_COPY_ENGINES[h % 2])
            else:
                v_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
                _pm_seq_load(v_sb, v, b, H, T, D)
                for t in range(NT):
                    _xsa_tile_fwd(o_sb, y_sb, v_sb, t, H, NT, D, C)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=_tok_rows(m_out, b, T, C), src=o_sb)
            ys = nl.ndarray((_PM_P, NT * N), dtype=y.dtype, buffer=nl.sbuf)            # (t, n)
            for t in range(NT):
                gt, cx = _rows_to_fp8T(o_sb[0:_PM_P, t * C:(t + 1) * C], KB, sc, y.dtype)
                _fp8_rows_matmul(ys[0:_PM_P, t * N:(t + 1) * N], gt, wt, cx, KB, N)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=_tok_rows(out, b, T, N), src=ys)
        return out, m_out


    @nki.jit
    def proj8_bwd_pm(dout, w, scales, y, v):
        """FP8 dgrad of proj8_fwd_pm: dm = dout W, then un-merge (or XSA backward) into PM dy (, dv)."""
        B, T, N = dout.shape
        _, H, _, D = y.shape
        C = H * D
        NT = T // _PM_P
        NW = N // _PM_P
        dy_out = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        dv_out = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm) if v is not None else None
        sc = nl.ndarray((_PM_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _PM_P], [1, 2]], offset=0))
        wn8 = nl.ndarray((_PM_P, NW, C), dtype=_L8_F8, buffer=nl.sbuf)  # [n, nt, k] = s W[nt*128+n, k]
        for nt in range(NW):
            wn = nl.ndarray((_PM_P, C), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _PM_P:(nt + 1) * _PM_P, 0:C])
            nisa.activation(dst=wn8[0:_PM_P, nt, 0:C], op=nl.copy, data=wn, scale=sc[0:_PM_P, 0:1])
        hv = [[H * NT * D, _PM_P], [NT * D, H], [1, D]]
        first_b, b_count = _xsa_program_shard(B)
        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            g_sb = nl.ndarray((_PM_P, NT * N), dtype=dout.dtype, buffer=nl.sbuf)      # (t, n)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g_sb, src=_tok_rows(dout, b, T, N))
            do_sb = nl.ndarray((_PM_P, NT * C), dtype=dout.dtype, buffer=nl.sbuf)     # (t, h, d)
            for t in range(NT):
                gt, cx = _rows_to_fp8T(g_sb[0:_PM_P, t * N:(t + 1) * N], NW, sc, dout.dtype)
                _fp8_rows_matmul(do_sb[0:_PM_P, t * C:(t + 1) * C], gt, wn8, cx, NW, C)
            dy_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)     # (h, t, d)
            if v is None:
                for h in range(H):
                    nisa.tensor_copy(dst=dy_sb.ap(pattern=[[H * NT * D, _PM_P], [D, NT], [1, D]], offset=h * NT * D),
                                     src=do_sb.ap(pattern=[[NT * C, _PM_P], [C, NT], [1, D]], offset=h * D),
                                     engine=_PM_MERGE_COPY_ENGINES[h % 2])
                _pm_seq_store(dy_out, dy_sb, b, H, T, D)
            else:
                y_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
                v_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
                _pm_seq_load(y_sb, y, b, H, T, D)
                _pm_seq_load(v_sb, v, b, H, T, D)
                dv_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
                for t in range(NT):
                    yt = y_sb.ap(pattern=hv, offset=t * D)
                    vt = v_sb.ap(pattern=hv, offset=t * D)
                    dot = do_sb.ap(pattern=[[NT * C, _PM_P], [D, H], [1, D]], offset=t * C)
                    prod_yv = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=prod_yv, data1=yt, data2=vt, op=nl.multiply)
                    yv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=yv, op=nl.add, data=prod_yv, axis=2)
                    prod_dv = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=prod_dv, data1=dot, data2=vt, op=nl.multiply)
                    dov = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    junk = nl.ndarray((_PM_P, D), dtype=nl.float32, buffer=nl.sbuf)
                    for h in range(H):
                        nisa.activation_reduce(dst=junk, op=nl.copy, data=prod_dv[0:_PM_P, h, 0:D],
                                               reduce_op=nl.add, reduce_res=dov[0:_PM_P, h:h + 1])
                    vv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    for h in range(H):
                        nisa.activation_reduce(dst=junk, op=nl.square,
                                               data=v_sb[0:_PM_P, h * NT * D + t * D:h * NT * D + (t + 1) * D],
                                               reduce_op=nl.add, reduce_res=vv[0:_PM_P, h:h + 1])
                    nisa.tensor_scalar(dst=vv, data=vv, op0=nl.maximum, operand0=VV_EPS)
                    rvv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=rvv, data=vv)
                    a = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=a, data1=yv, data2=rvv, op=nl.multiply)
                    neg_a = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_a, data=a, op0=nl.multiply, operand0=-1.0)
                    bb = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=bb, data1=dov, data2=rvv, op=nl.multiply)
                    neg_b = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_b, data=bb, op0=nl.multiply, operand0=-1.0)
                    ab2 = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=ab2, data=a, op0=nl.multiply, operand0=2.0,
                                              op1=nl.multiply, operand1=bb)
                    t1 = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                    t2 = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                    for h in range(H):
                        c0 = h * NT * D + t * D
                        do_h = do_sb[0:_PM_P, t * C + h * D:t * C + (h + 1) * D]
                        y_h = y_sb[0:_PM_P, c0:c0 + D]
                        v_h = v_sb[0:_PM_P, c0:c0 + D]
                        nisa.scalar_tensor_tensor(dst=dy_sb[0:_PM_P, c0:c0 + D], data=v_h,
                                                  op0=nl.multiply, operand0=neg_b[0:_PM_P, h:h + 1],
                                                  op1=nl.add, operand1=do_h)
                        nisa.activation(dst=t1[0:_PM_P, h, 0:D], op=nl.copy, data=do_h,
                                        scale=neg_a[0:_PM_P, h:h + 1])
                        nisa.scalar_tensor_tensor(dst=t2[0:_PM_P, h, 0:D], data=y_h,
                                                  op0=nl.multiply, operand0=neg_b[0:_PM_P, h:h + 1],
                                                  op1=nl.add, operand1=t1[0:_PM_P, h, 0:D])
                        nisa.scalar_tensor_tensor(dst=dv_sb[0:_PM_P, c0:c0 + D], data=v_h,
                                                  op0=nl.multiply, operand0=ab2[0:_PM_P, h:h + 1],
                                                  op1=nl.add, operand1=t2[0:_PM_P, h, 0:D])
                _pm_seq_store(dy_out, dy_sb, b, H, T, D)
                _pm_seq_store(dv_out, dv_sb, b, H, T, D)
        if v is None:
            return dy_out
        return dy_out, dv_out


if _NKI_AVAILABLE:

    # Fused head-merge + out-projection: y in PM layout [B, H, T, D] (partition p, tile j holds token
    # j*128+p of each (b, h)), W [C, C] bf16. out[b*T + t, :] = merge(y)[t] @ W^T.
    _PJ_P = 128

    @nki.jit
    def proj_pm_fwd(y, w):
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PJ_P
        KB = C // _PJ_P
        out = nl.ndarray((B * T, C), dtype=y.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        # W^T resident: wt[k, kb, n] = W[n, kb*128 + k]
        wt = nl.ndarray((_PJ_P, KB, C), dtype=w.dtype, buffer=nl.sbuf)
        for nt in range(KB):
            wn = nl.ndarray((_PJ_P, C), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _PJ_P:(nt + 1) * _PJ_P, 0:C])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_PJ_P, 8, _PJ_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_PJ_P, i, 0:_PJ_P],
                                      data=wn[0:_PJ_P, (g0 + i) * _PJ_P:(g0 + i + 1) * _PJ_P],
                                      engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=wt[0:_PJ_P, g0:g0 + m, nt * _PJ_P:(nt + 1) * _PJ_P],
                                 src=tp[0:_PJ_P, 0:m, 0:_PJ_P], engine=nisa.vector_engine)
        b_per = B // npr
        for bi in nl.affine_range(b_per):
            bb = pid * b_per + bi
            for j in range(NT):
                # merged rows [128 tokens, C]: head h occupies columns h*D..; token t = j*128 + p
                xm = nl.ndarray((_PJ_P, H, D), dtype=y.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xm,
                              src=y.ap(pattern=[[NT * D, _PJ_P], [T * D, H], [1, D]], offset=bb * H * T * D + j * D))
                xt = nl.ndarray((_PJ_P, KB, _PJ_P), dtype=y.dtype, buffer=nl.sbuf)
                for g0 in range(0, KB, 8):
                    m = min(8, KB - g0)
                    tx = nl.ndarray((_PJ_P, 8, _PJ_P), dtype=y.dtype, buffer=nl.psum)
                    for i in range(m):
                        nisa.nc_transpose(dst=tx[0:_PJ_P, i, 0:_PJ_P], data=xm[0:_PJ_P, g0 + i, 0:D],
                                          engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=xt[0:_PJ_P, g0:g0 + m, 0:_PJ_P], src=tx[0:_PJ_P, 0:m, 0:_PJ_P],
                                     engine=nisa.vector_engine)
                ys = nl.ndarray((_PJ_P, C), dtype=y.dtype, buffer=nl.sbuf)
                for nb in range(C // 512):
                    ps = nl.ndarray((_PJ_P, 512), dtype=nl.float32, buffer=nl.psum)
                    for kb in range(KB):
                        nisa.nc_matmul(dst=ps, stationary=xt[0:_PJ_P, kb, 0:_PJ_P],
                                       moving=wt[0:_PJ_P, kb, nb * 512:(nb + 1) * 512], accumulate=kb > 0)
                    nisa.activation(dst=ys[0:_PJ_P, nb * 512:(nb + 1) * 512], op=nl.copy, data=ps)
                row0 = bb * T + j * _PJ_P
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=out[row0:row0 + _PJ_P, 0:C], src=ys)
        return out


    @nki.jit
    def proj_pm_bwd(dy, y, w):
        """Backward of proj_pm_fwd: dy_pm [B,H,T,D] = unmerge(dy @ W) (bf16) and dW = bf16(dy^T merge(y)) as fp32.

        Programs split batches for the input gradient and output rows (N halves) for the weight
        gradient; merge(y) rows are gathered straight from the PM layout in both loops.
        """
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PJ_P
        KB = C // _PJ_P
        dy_pm = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        dw = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        # W natural layout resident: wn[n, nb, k] = W[nb*128 + n, k]
        wn = nl.ndarray((_PJ_P, KB, C), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn,
                      src=w.ap(pattern=[[C, _PJ_P], [_PJ_P * C, KB], [1, C]], offset=0))
        b_per = B // npr
        # ---- input gradient: d_merged = dy @ W, scattered back to PM ----
        for bi in nl.affine_range(b_per):
            bb = pid * b_per + bi
            for j in range(NT):
                row0 = bb * T + j * _PJ_P
                dys = nl.ndarray((_PJ_P, C), dtype=dy.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dys, src=dy[row0:row0 + _PJ_P, 0:C])
                dyt = nl.ndarray((_PJ_P, KB, _PJ_P), dtype=dy.dtype, buffer=nl.sbuf)
                for g0 in range(0, KB, 8):
                    m = min(8, KB - g0)
                    tp = nl.ndarray((_PJ_P, 8, _PJ_P), dtype=dy.dtype, buffer=nl.psum)
                    for i in range(m):
                        nb = g0 + i
                        nisa.nc_transpose(dst=tp[0:_PJ_P, i, 0:_PJ_P], data=dys[0:_PJ_P, nb * _PJ_P:(nb + 1) * _PJ_P],
                                          engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=dyt[0:_PJ_P, g0:g0 + m, 0:_PJ_P], src=tp[0:_PJ_P, 0:m, 0:_PJ_P],
                                     engine=nisa.vector_engine)
                dm = nl.ndarray((_PJ_P, H, D), dtype=y.dtype, buffer=nl.sbuf)
                for kc in range(C // 512):
                    ps = nl.ndarray((_PJ_P, 512), dtype=nl.float32, buffer=nl.psum)
                    for nb in range(KB):
                        nisa.nc_matmul(dst=ps, stationary=dyt[0:_PJ_P, nb, 0:_PJ_P],
                                       moving=wn[0:_PJ_P, nb, kc * 512:(kc + 1) * 512], accumulate=nb > 0)
                    nisa.activation(dst=dm.ap(pattern=[[H * D, _PJ_P], [1, 512]], offset=kc * 512), op=nl.copy, data=ps)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge,
                              dst=dy_pm.ap(pattern=[[NT * D, _PJ_P], [T * D, H], [1, D]], offset=bb * H * T * D + j * D),
                              src=dm)
        # ---- weight gradient: dW[n, k] = sum_t dy[t, n] merge(y)[t, k]; program owns n-half ----
        # One pass per 512-column block of merge(y): n_tiles fp32 PSUM banks live per pass (4 at width
        # 1024, 6 at 1536; holding all C // 512 blocks at once needs 18 of the 8 banks at 1536). Every
        # dW element accumulates the same (bb, j) sequence as before, so results are unchanged.
        n_per = C // npr
        n0 = pid * n_per
        n_tiles = n_per // _PJ_P
        HK = 512 // D
        for kc in range(C // 512):
            acc = []
            for ni in range(n_tiles):
                ps = nl.ndarray((_PJ_P, 512), dtype=nl.float32, buffer=nl.psum)
                nisa.memset(dst=ps, value=0.0)
                acc.append(ps)
            for bb in range(B):
                for j in range(NT):
                    row0 = bb * T + j * _PJ_P
                    dys = nl.ndarray((_PJ_P, n_per), dtype=dy.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dys, src=dy[row0:row0 + _PJ_P, n0:n0 + n_per])
                    xm = nl.ndarray((_PJ_P, HK, D), dtype=y.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xm,
                                  src=y.ap(pattern=[[NT * D, _PJ_P], [T * D, HK], [1, D]],
                                           offset=bb * H * T * D + kc * HK * T * D + j * D),
                                  engine=nisa.engine.scalar)
                    for ni in range(n_tiles):
                        nisa.nc_matmul(dst=acc[ni], stationary=dys[0:_PJ_P, ni * _PJ_P:(ni + 1) * _PJ_P],
                                       moving=xm.ap(pattern=[[HK * D, _PJ_P], [1, 512]], offset=0),
                                       accumulate=True)
            for ni in range(n_tiles):
                o = nl.ndarray((_PJ_P, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=o, op=nl.copy, data=acc[ni])
                o32 = nl.ndarray((_PJ_P, 512), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=o32, src=o, engine=nisa.vector_engine)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge,
                              dst=dw[n0 + ni * _PJ_P:n0 + (ni + 1) * _PJ_P, kc * 512:(kc + 1) * 512], src=o32)
        return dy_pm, dw


class _ProjPM(torch.autograd.Function):
    """Head-merge + out-projection from the PM attention output, as one NKI kernel each way."""

    @staticmethod
    def forward(ctx, y, weight):
        wb = _FP8_PREP_CACHE.get(id(weight))
        if wb is None:
            wb = weight.to(torch.bfloat16)
        ctx.save_for_backward(y, wb)
        return proj_pm_fwd[2](y, wb)

    @staticmethod
    def backward(ctx, dout):
        y, wb = ctx.saved_tensors
        dy_pm, dw = proj_pm_bwd[2](dout.reshape(-1, dout.shape[-1]).contiguous(), y, wb)
        return dy_pm, dw


class _Fp8QkvRopePM(torch.autograd.Function):
    """_Fp8QkvRope with PM outputs (q, k, v are PM [B, H, T, D] tensors)."""

    @staticmethod
    def forward(ctx, x, w, ve, lam, cos2d, sin2d):
        cached = _FP8_PREP_CACHE.get(id(w))
        wb, sc = cached if cached is not None else _COMPILED_LIN8_PREP(w)
        lam32 = lam.detach().float().contiguous() if lam is not None else None
        q, k, v, rstd = lin8rope_fwd_pm[2](x, wb, sc, cos2d, sin2d, ve, lam32)
        ctx.has_ve = ve is not None
        ctx.save_for_backward(x, wb, sc, *((ve, lam32) if ve is not None else ()), q, k, rstd, cos2d, sin2d)
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        saved = ctx.saved_tensors
        if ctx.has_ve:
            x, wb, sc, ve, lam32, q, k, rstd, cos2d, sin2d = saved
        else:
            x, wb, sc, q, k, rstd, cos2d, sin2d = saved
        g = ropenorm_bwd2_pm[2](dq.contiguous(), dk.contiguous(), dv.contiguous(), q, k, cos2d, sin2d, rstd)
        if ctx.has_ve:
            dx = lin8ve_bwd_v[2](g, wb, sc, lam32)
            dw, dve, dlam = _COMPILED_VEQKV_WGRAD(g, x, ve, lam32, wb)
            return dx, dw, dve, dlam, None, None
        return lin8_bwd_v[2](g, wb, sc), _COMPILED_LIN8_BWD(g, x), None, None, None, None


class _Proj8PM(torch.autograd.Function):
    """merge (+XSA) + out-projection from PM attention output in one FP8 NKI kernel pair (#2).

    Replaces _MergePM/_XsaMergePM + the compiled bf16 out-projection. The weight gradient
    stays the compiled bf16 `dy^T m` on the merged input the forward kernel saves."""

    @staticmethod
    def forward(ctx, y, v, w):
        wb, sc = _COMPILED_LIN8_PREP(w)
        y = y.contiguous()
        v = None if v is None else v.contiguous()
        out, m = proj8_fwd_pm[2](y, v, wb, sc)
        ctx.has_v = v is not None
        ctx.save_for_backward(m, wb, sc, y, *((v,) if v is not None else ()))
        return out

    @staticmethod
    def backward(ctx, dout):
        m, wb, sc, y, *rest = ctx.saved_tensors
        g = dout.contiguous()
        dw = _COMPILED_LIN8_BWD(g.view(-1, g.shape[-1]), m.view(-1, m.shape[-1]))
        if ctx.has_v:
            dy, dv = proj8_bwd_pm[2](g, wb, sc, y, rest[0])
            return dy, dv, dw
        return proj8_bwd_pm[2](g, wb, sc, y, None), None, dw


class _FastAttentionPM(torch.autograd.Function):
    """_FastAttention on PM q, k, v; returns PM o."""

    @staticmethod
    def forward(ctx, q, k, v, scale):
        b, h, s, d = q.shape
        assert scale * d <= 60.0, f"logit bound {scale * d} too large for max-free softmax"
        q3, k3, v3 = (t.contiguous().view(b * h, s, d) for t in (q, k, v))
        o, lse, qT, kT, vT = fa_attn_fwd_pm[2](q3, k3, v3, scale)
        ctx.scale = scale
        ctx.save_for_backward(q3, k3, v3, o, lse, qT, kT, vT)
        return o.view(b, h, s, d)

    @staticmethod
    def backward(ctx, dout):
        q3, k3, v3, o, lse, qT, kT, vT = ctx.saved_tensors
        b, h, s, d = dout.shape
        dq, dk, dv = (fa_attn_bwd_pm2 if ATTN_BWD_PSUM else fa_attn_bwd_pm)[2](q3, k3, v3, o, dout.contiguous().view(b * h, s, d), lse, ctx.scale, qT, kT, vT)
        return dq.view(b, h, s, d), dk.view(b, h, s, d), dv.view(b, h, s, d), None


class _XsaMergePM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, v):
        y, v = y.contiguous(), v.contiguous()
        ctx.save_for_backward(y, v)
        return xsa_merge_fwd_pm[2](y, v)

    @staticmethod
    def backward(ctx, dout):
        y, v = ctx.saved_tensors
        return xsa_merge_bwd_pm[2](dout.contiguous(), y, v)


class _MergePM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y):
        return merge_fwd_pm[2](y.contiguous())

    @staticmethod
    def backward(ctx, dout):
        return merge_bwd_pm[2](dout.contiguous())


def to_pm(x: torch.Tensor) -> torch.Tensor:
    """[B, H, T, D] natural -> PM memory (as a [B, H, T, D]-shaped tensor). Test helper."""
    b, h, t, d = x.shape
    return x.reshape(b, h, t // 128, 128, d).transpose(2, 3).contiguous().view(b, h, t, d)


def from_pm(x: torch.Tensor) -> torch.Tensor:
    b, h, t, d = x.shape
    return x.reshape(b, h, 128, t // 128, d).transpose(2, 3).contiguous().view(b, h, t, d)


def _qkv_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.linear(x, weight.to(x.dtype))


def _head_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.linear(norm(x), weight.to(x.dtype))


# NKI token-embedding backward (training only): dW = onehot(idx)^T @ grad on the tensor
# engine with the one-hot built on-chip and fp32 PSUM accumulation -- exact, and ~7x
# faster than the eager scatter-add, which serialises on repeated token ids.
if _NKI_AVAILABLE:

    _emb_P_TILE = 128
    _emb_PSUM_FREE = 512  # fp32 elements per PSUM bank per partition
    _emb_PSUM_BANKS = 8


    # ----------------------------------------------------------------------------
    # helpers (not jitted)
    # ----------------------------------------------------------------------------
    def _emb_kernel_assert(cond, msg):
        """Trace-time validation with a structured message."""
        # NKI rejects `raise` inside kernels; `assert` is the supported fatal check.
        assert cond, f"[NCC_INKI016] Kernel validation exception: {msg}"


    def _emb_div_ceil(n, d):
        return (n + d - 1) // d


    def _emb__program_shard(num_items):
        """Return (first_item, item_count) for this SPMD program."""
        if nl.program_ndim() != 0:
            num_progs = nl.num_programs(axes=0)
            prog_id = nl.program_id(axis=0)
        else:
            num_progs = 1
            prog_id = 0
        per_prog = _emb_div_ceil(num_items, num_progs)
        first_item = prog_id * per_prog
        item_count = max(0, min(per_prog, num_items - first_item))
        return first_item, item_count


    def _emb__load_ids(idx, n_tiles):
        """ids_f[p, t] = float(idx[p * n_tiles + t]), fp32 [128, n_tiles] (exact for ids < 2^24)."""
        ids_i = nl.ndarray((_emb_P_TILE, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ids_i, src=idx.ap(pattern=[[n_tiles, _emb_P_TILE], [1, n_tiles]], offset=0))
        ids_f = nl.ndarray((_emb_P_TILE, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ids_f, src=ids_i)
        return ids_f


    def _emb__group_iota(vocab_base, width):
        """fp32 [128, width] tile with value vocab_base + j in column j (every partition)."""
        iota_sb = nl.ndarray((_emb_P_TILE, width), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=iota_sb, pattern=[[1, width]], offset=vocab_base, channel_multiplier=0)
        return iota_sb


    # ----------------------------------------------------------------------------
    # kernel
    # ----------------------------------------------------------------------------
    @nki.jit
    def embedding_bwd(idx, grad, vocab=8192, blocks_per_group=0, tiles_per_dma=4):
        """dW = onehot(idx)^T @ grad with fp32 accumulation, computed on TensorE.

        Args:
            idx: int32 [N], token ids in [0, vocab). Repeats of any multiplicity allowed.
                Out-of-range ids contribute nothing (they match no one-hot column).
            grad: bf16 [N, D], row-major contiguous.
            vocab: number of embedding rows V (trace-time int, multiple of 128).
            blocks_per_group: 128-row vocab blocks accumulated in PSUM per pass over
                grad
                0 selects the PSUM maximum 8 // ceil(D / 512).
            tiles_per_dma: 128-token tiles fetched per grad DMA (must divide N / 128).

        Returns:
            dW: fp32 [vocab, D].

        Notes:
            SPMD: `embedding_bwd[2](...)` gives each program a contiguous half of the
            vocab blocks
            each program streams all of grad once per vocab group.
        """
        _emb_kernel_assert(len(idx.shape) == 1, f"idx must be 1D [N], got {tuple(idx.shape)}")
        _emb_kernel_assert(len(grad.shape) == 2, f"grad must be 2D [N, D], got {tuple(grad.shape)}")
        N, D = grad.shape
        _emb_kernel_assert(idx.shape[0] == N, f"idx has {idx.shape[0]} ids but grad has {N} rows")
        _emb_kernel_assert(N % _emb_P_TILE == 0, f"N={N} must be a multiple of {_emb_P_TILE}")
        _emb_kernel_assert(vocab % _emb_P_TILE == 0, f"vocab={vocab} must be a multiple of {_emb_P_TILE}")
        _emb_kernel_assert(vocab < (1 << 24), f"vocab={vocab} too large for exact fp32 id compare")
        n_tiles = N // _emb_P_TILE
        _emb_kernel_assert(n_tiles % tiles_per_dma == 0,
                      f"tiles_per_dma={tiles_per_dma} must divide N/128={n_tiles}")
        n_dchunks = _emb_div_ceil(D, _emb_PSUM_FREE)
        _emb_kernel_assert(n_dchunks <= _emb_PSUM_BANKS, f"D={D} needs more than {_emb_PSUM_BANKS} PSUM banks")
        group = blocks_per_group if blocks_per_group > 0 else _emb_PSUM_BANKS // n_dchunks
        _emb_kernel_assert(group * n_dchunks <= _emb_PSUM_BANKS,
                      f"blocks_per_group={group} x {n_dchunks} D-chunks exceeds {_emb_PSUM_BANKS} PSUM banks")

        dW = nl.ndarray((vocab, D), dtype=nl.float32, buffer=nl.shared_hbm)

        first_blk, blk_count = _emb__program_shard(vocab // _emb_P_TILE)
        ids_f = _emb__load_ids(idx, n_tiles)
        n_groups = _emb_div_ceil(blk_count, group)
        n_dma = n_tiles // tiles_per_dma

        for grp in range(n_groups):
            blk0 = first_blk + grp * group
            nb = min(group, first_blk + blk_count - blk0)
            width = nb * _emb_P_TILE
            iota_g = _emb__group_iota(int(blk0 * _emb_P_TILE), width)  # device iota wants an int offset

            acc = []
            for b in range(nb):
                row = []
                for c in range(n_dchunks):
                    csz = min(_emb_PSUM_FREE, D - c * _emb_PSUM_FREE)
                    row.append(nl.ndarray((_emb_P_TILE, csz), dtype=nl.float32, buffer=nl.psum))
                acc.append(row)

            for d_idx in nl.affine_range(n_dma):
                t0 = d_idx * tiles_per_dma
                # grad rows {p*T + t0 + i}, i < tiles_per_dma: contiguous per partition
                g_sb = nl.ndarray((_emb_P_TILE, tiles_per_dma * D), dtype=grad.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=g_sb, src=grad.ap(pattern=[[n_tiles * D, _emb_P_TILE],
                                                             [1, tiles_per_dma * D]],
                                                    offset=t0 * D))
                for i in range(tiles_per_dma):
                    t = t0 + i
                    oh = nl.ndarray((_emb_P_TILE, width), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=oh, data=iota_g, op0=nl.equal,
                                       operand0=ids_f[0:_emb_P_TILE, t:t + 1])
                    for b in range(nb):
                        for c in range(n_dchunks):
                            c0 = c * _emb_PSUM_FREE
                            csz = min(_emb_PSUM_FREE, D - c0)
                            nisa.nc_matmul(dst=acc[b][c],
                                           stationary=oh[0:_emb_P_TILE, b * _emb_P_TILE:(b + 1) * _emb_P_TILE],
                                           moving=g_sb[0:_emb_P_TILE, i * D + c0:i * D + c0 + csz],
                                           accumulate=(t > 0))

            for b in range(nb):
                out_sb = nl.ndarray((_emb_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
                for c in range(n_dchunks):
                    c0 = c * _emb_PSUM_FREE
                    csz = min(_emb_PSUM_FREE, D - c0)
                    nisa.tensor_copy(dst=out_sb[0:_emb_P_TILE, c0:c0 + csz], src=acc[b][c])
                v0 = (blk0 + b) * _emb_P_TILE
                nisa.dma_copy(dst=dW[v0:v0 + _emb_P_TILE, 0:D], src=out_sb)

        return dW

    @nki.jit
    def embedding_bwd8(idx, grad, scales, vocab=8192, tiles_per_dma=4):
        """embedding_bwd with FP8 double-row matmuls (#6): dW = onehot(idx)^T @ grad.

        The one-hot is exact in FP8. grad is quantised with ONE global scale s = scales[0]
        (a per-token scale would not factor out of the sum over tokens); the fp32 PSUM
        result is multiplied by scales[1] = 1/s on eviction. Pairs of 128-token tiles form
        the K=256 contraction of each double-row matmul."""
        N, D = grad.shape
        n_tiles = N // _emb_P_TILE
        n_dchunks = _emb_div_ceil(D, _emb_PSUM_FREE)
        group = _emb_PSUM_BANKS // n_dchunks
        _emb_kernel_assert(tiles_per_dma % 2 == 0 and n_tiles % tiles_per_dma == 0, "tiles_per_dma must be even and divide N/128")
        dW = nl.ndarray((vocab, D), dtype=nl.float32, buffer=nl.shared_hbm)
        sc = nl.ndarray((_emb_P_TILE, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _emb_P_TILE], [1, 2]], offset=0))
        first_blk, blk_count = _emb__program_shard(vocab // _emb_P_TILE)
        ids_f = _emb__load_ids(idx, n_tiles)
        n_groups = _emb_div_ceil(blk_count, group)
        n_dma = n_tiles // tiles_per_dma
        for grp in range(n_groups):
            blk0 = first_blk + grp * group
            nb = min(group, first_blk + blk_count - blk0)
            width = nb * _emb_P_TILE
            iota_g = _emb__group_iota(int(blk0 * _emb_P_TILE), width)
            acc = []
            for b in range(nb):
                row = []
                for c in range(n_dchunks):
                    csz = min(_emb_PSUM_FREE, D - c * _emb_PSUM_FREE)
                    row.append(nl.ndarray((_emb_P_TILE, csz), dtype=nl.float32, buffer=nl.psum))
                acc.append(row)
            for d_idx in nl.affine_range(n_dma):
                t0 = d_idx * tiles_per_dma
                g_sb = nl.ndarray((_emb_P_TILE, tiles_per_dma * D), dtype=grad.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=g_sb, src=grad.ap(pattern=[[n_tiles * D, _emb_P_TILE], [1, tiles_per_dma * D]],
                                                    offset=t0 * D))
                g8 = nl.ndarray((_emb_P_TILE, tiles_per_dma, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                nisa.activation(dst=g8, op=nl.copy, data=g_sb.ap(pattern=[[tiles_per_dma * D, _emb_P_TILE], [D, tiles_per_dma], [1, D]], offset=0),
                                scale=sc[0:_emb_P_TILE, 0:1])
                oh = nl.ndarray((_emb_P_TILE, tiles_per_dma, width), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                for i in range(tiles_per_dma):
                    t = t0 + i
                    nisa.tensor_scalar(dst=oh[0:_emb_P_TILE, i, 0:width], data=iota_g, op0=nl.equal,
                                       operand0=ids_f[0:_emb_P_TILE, t:t + 1])
                for j in range(tiles_per_dma // 2):
                    for b in range(nb):
                        for c in range(n_dchunks):
                            c0 = c * _emb_PSUM_FREE
                            csz = min(_emb_PSUM_FREE, D - c0)
                            nisa.nc_matmul(dst=acc[b][c],
                                           stationary=oh[0:_emb_P_TILE, 2 * j:2 * j + 2, b * _emb_P_TILE:(b + 1) * _emb_P_TILE],
                                           moving=g8[0:_emb_P_TILE, 2 * j:2 * j + 2, c0:c0 + csz],
                                           perf_mode=nisa.matmul_perf_mode.double_row,
                                           accumulate=(t0 + 2 * j > 0))
            for b in range(nb):
                out_sb = nl.ndarray((_emb_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
                for c in range(n_dchunks):
                    c0 = c * _emb_PSUM_FREE
                    csz = min(_emb_PSUM_FREE, D - c0)
                    nisa.activation(dst=out_sb[0:_emb_P_TILE, c0:c0 + csz], op=nl.copy, data=acc[b][c],
                                    scale=sc[0:_emb_P_TILE, 1:2])
                v0 = (blk0 + b) * _emb_P_TILE
                nisa.dma_copy(dst=dW[v0:v0 + _emb_P_TILE, 0:D], src=out_sb)
        return dW

# NKI embedding RMSNorm + SmearGate (training only), forward and backward fused.
if _NKI_AVAILABLE:

    _sm_RMS_EPS = 1.1920928955078125e-07  # torch.finfo(torch.float32).eps, F.rms_norm default
    _sm_P_TILE = 128


    # ----------------------------------------------------------------------------
    # helpers (not jitted)
    # ----------------------------------------------------------------------------
    def _sm_kernel_assert(cond, msg):
        """Trace-time validation with a structured message."""
        # NKI rejects `raise` inside kernels; `assert` is the supported fatal check.
        assert cond, f"[NCC_INKI016] Kernel validation exception: {msg}"


    def _sm_div_ceil(n, d):
        return (n + d - 1) // d


    def _sm__program_shard(num_items):
        """Return (first_item, item_count, prog_id, num_progs) for this SPMD program."""
        if nl.program_ndim() != 0:
            num_progs = nl.num_programs(axes=0)
            prog_id = nl.program_id(axis=0)
        else:
            num_progs = 1
            prog_id = 0
        per_prog = _sm_div_ceil(num_items, num_progs)
        first_item = min(prog_id * per_prog, num_items)
        item_count = min(per_prog, num_items - first_item)
        return first_item, item_count, prog_id, num_progs


    def _sm__check_shapes(e, T):
        _sm_kernel_assert(len(e.shape) == 2, f"expected [N, D], got {tuple(e.shape)}")
        N, D = e.shape
        _sm_kernel_assert(T % _sm_P_TILE == 0, f"T={T} must be a multiple of {_sm_P_TILE}")
        _sm_kernel_assert(N % T == 0, f"N={N} must be a multiple of T={T}")
        return N, D


    def _sm__gate_tiles(gate, D):
        """g = sigmoid(gate) broadcast to [128, D] fp32 (partition-stride-0 DMA + ScalarE)."""
        _sm_kernel_assert(tuple(gate.shape) == (D,), f"gate must be [{D}], got {tuple(gate.shape)}")
        gate_sb = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gate_sb, src=gate.ap(pattern=[[0, _sm_P_TILE], [1, D]], offset=0))
        g_sb = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=g_sb, op=nl.sigmoid, data=gate_sb)
        return g_sb


    def _sm__eps_tile():
        eps_sb = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=_sm_RMS_EPS)
        return eps_sb


    def _sm__norm_rows(e_sb, eps_sb, D, x_sb, rstd_sb):
        """ScalarE only: rstd = rsqrt(mean(e^2)+eps)
        x = e*rstd (rounded to x_sb.dtype).

        Used for both the aligned and the shifted tile and for the backward
        recompute, so x and x_prev are bit-identical to each other and to fwd.
        """
        sq_junk = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        sumsq = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=sq_junk, op=nl.square, data=e_sb,
                               reduce_op=nl.add, reduce_res=sumsq)
        nisa.activation(dst=rstd_sb, op=nl.rsqrt, data=sumsq, scale=1.0 / D, bias=eps_sb)
        nisa.activation(dst=x_sb, op=nl.copy, data=e_sb, scale=rstd_sb)


    # ----------------------------------------------------------------------------
    # 1. norm_smear_fwd
    # ----------------------------------------------------------------------------
    def _sm__fwd_tile(e, row0, seq_start, D, g_sb, eps_sb, out_hbm, write_x, x_hbm, rstd_hbm):
        """One 128-row tile. seq_start (trace-time bool): row0 is position 0."""
        e_sb = nl.ndarray((_sm_P_TILE, D), dtype=e.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=e_sb, src=e[row0:row0 + _sm_P_TILE, 0:D])

        # second read of e, one row earlier
        ep_sb = nl.ndarray((_sm_P_TILE, D), dtype=e.dtype, buffer=nl.sbuf)
        if seq_start:
            nisa.memset(dst=ep_sb[0:1, 0:D], value=0.0)
            nisa.dma_copy(dst=ep_sb[1:_sm_P_TILE, 0:D], src=e[row0:row0 + _sm_P_TILE - 1, 0:D])
        else:
            nisa.dma_copy(dst=ep_sb, src=e[row0 - 1:row0 + _sm_P_TILE - 1, 0:D])

        x_sb = nl.ndarray((_sm_P_TILE, D), dtype=e.dtype, buffer=nl.sbuf)
        rstd_sb = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        _sm__norm_rows(e_sb, eps_sb, D, x_sb, rstd_sb)
        xp_sb = nl.ndarray((_sm_P_TILE, D), dtype=e.dtype, buffer=nl.sbuf)
        rstdp_sb = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        _sm__norm_rows(ep_sb, eps_sb, D, xp_sb, rstdp_sb)

        # out = x + g*(x_prev - x), fp32, one rounding
        diff = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=diff, data1=xp_sb, data2=x_sb, op=nl.subtract)
        gdiff = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gdiff, data1=diff, data2=g_sb, op=nl.multiply)
        out_sb = nl.ndarray((_sm_P_TILE, D), dtype=e.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=out_sb, data1=gdiff, data2=x_sb, op=nl.add)

        nisa.dma_copy(dst=out_hbm[row0:row0 + _sm_P_TILE, 0:D], src=out_sb)
        if write_x:
            nisa.dma_copy(dst=x_hbm[row0:row0 + _sm_P_TILE, 0:D], src=x_sb)
        nisa.dma_copy(dst=rstd_hbm[row0:row0 + _sm_P_TILE, 0:1], src=rstd_sb)


    @nki.jit
    def norm_smear_fwd(e, gate, T, return_x=True):
        """out = bf16(x + sigmoid(gate)*(x_prev - x)), x = bf16(rms_norm(e)).

        Args:
            e: bf16 [N, D] gathered embeddings, N = B*T.
            gate: fp32 [D] SmearGate logit.
            T: sequence length (trace-time int, multiple of 128).
            return_x: also write x (bf16 [N, D]). Not needed if the backward is
                given e (input_is_x=False), which saves a 2*N*D-byte HBM write.

        Returns:
            (out bf16 [N, D], x bf16 [N, D], rstd fp32 [N, 1]) if return_x,
            else (out, rstd).
        """
        N, D = _sm__check_shapes(e, T)
        n_tb = T // _sm_P_TILE

        out_hbm = nl.ndarray((N, D), dtype=e.dtype, buffer=nl.shared_hbm)
        x_hbm = nl.ndarray((N, D), dtype=e.dtype, buffer=nl.shared_hbm) if return_x else None
        rstd_hbm = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        g_sb = _sm__gate_tiles(gate, D)
        eps_sb = _sm__eps_tile()
        first_seq, seq_count, _, _ = _sm__program_shard(N // T)

        if seq_count > 0:
            for s_idx in nl.affine_range(seq_count):
                base = (first_seq + s_idx) * T
                _sm__fwd_tile(e, base, True, D, g_sb, eps_sb, out_hbm, return_x, x_hbm, rstd_hbm)
                if n_tb > 1:
                    for tb in nl.affine_range(n_tb - 1):
                        _sm__fwd_tile(e, base + (tb + 1) * _sm_P_TILE, False, D, g_sb, eps_sb,
                                  out_hbm, return_x, x_hbm, rstd_hbm)

        if return_x:
            return out_hbm, x_hbm, rstd_hbm
        return out_hbm, rstd_hbm


    # ----------------------------------------------------------------------------
    # 2. norm_smear_bwd
    # ----------------------------------------------------------------------------
    def _sm__bwd_tile(dout, src, rstd, row0, seq_end, input_is_x, D, g_sb, zero_row, acc, de_hbm):
        """One 128-row tile. seq_end (trace-time bool): row0+127 is position T-1."""
        do_sb = nl.ndarray((_sm_P_TILE, D), dtype=dout.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=do_sb, src=dout[row0:row0 + _sm_P_TILE, 0:D])
        # second read of dout, one row later
        dn_sb = nl.ndarray((_sm_P_TILE, D), dtype=dout.dtype, buffer=nl.sbuf)
        if seq_end:
            nisa.dma_copy(dst=dn_sb[0:_sm_P_TILE - 1, 0:D], src=dout[row0 + 1:row0 + _sm_P_TILE, 0:D])
            nisa.dma_copy(dst=dn_sb[_sm_P_TILE - 1:_sm_P_TILE, 0:D], src=zero_row)
        else:
            nisa.dma_copy(dst=dn_sb, src=dout[row0 + 1:row0 + _sm_P_TILE + 1, 0:D])

        src_sb = nl.ndarray((_sm_P_TILE, D), dtype=src.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=src_sb, src=src[row0:row0 + _sm_P_TILE, 0:D])
        rstd_sb = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=rstd_sb, src=rstd[row0:row0 + _sm_P_TILE, 0:1])

        if input_is_x:
            x_sb = src_sb
        else:
            # ScalarE: recompute x = bf16(e*rstd), bit-identical to the forward
            x_sb = nl.ndarray((_sm_P_TILE, D), dtype=src.dtype, buffer=nl.sbuf)
            nisa.activation(dst=x_sb, op=nl.copy, data=src_sb, scale=rstd_sb)

        # smear backward (VectorE, fp32)
        ddiff = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ddiff, data1=dn_sb, data2=do_sb, op=nl.subtract)
        gdd = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gdd, data1=ddiff, data2=g_sb, op=nl.multiply)
        dx = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=dx, data1=gdd, data2=do_sb, op=nl.add)

        # dgate partial: acc += x*ddiff (product on VectorE, accumulate on GpSimd)
        xdd = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=xdd, data1=x_sb, data2=ddiff, op=nl.multiply)
        nisa.tensor_tensor(dst=acc, data1=acc, data2=xdd, op=nl.add)

        # RMSNorm backward. y = src (e or x); dot = sum_d dx*y (VectorE product, ScalarE sum)
        prod = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=dx, data2=src_sb, op=nl.multiply)
        junk = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        dot = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=junk, op=nl.copy, data=prod, reduce_op=nl.add, reduce_res=dot)

        coef = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        if input_is_x:
            # de = rstd*dx + x*coef, coef = -dot*rstd/D
            nisa.tensor_scalar(dst=coef, data=dot, op0=nl.multiply, operand0=rstd_sb,
                               op1=nl.multiply, operand1=-1.0 / D)
        else:
            # de = rstd*dx + e*coef, coef = -dot*rstd^3/D
            rstd3 = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=rstd3, data1=rstd_sb, data2=rstd_sb, op=nl.multiply)
            nisa.tensor_tensor(dst=rstd3, data1=rstd3, data2=rstd_sb, op=nl.multiply)
            nisa.tensor_scalar(dst=coef, data=dot, op0=nl.multiply, operand0=rstd3,
                               op1=nl.multiply, operand1=-1.0 / D)
        # ScalarE: yc = y*coef ; VectorE: de = dx*rstd + yc (rounded to bf16)
        yc = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=yc, op=nl.copy, data=src_sb, scale=coef)
        de_sb = nl.ndarray((_sm_P_TILE, D), dtype=dout.dtype, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=de_sb, data=dx, op0=nl.multiply, operand0=rstd_sb,
                                  op1=nl.add, operand1=yc)

        nisa.dma_copy(dst=de_hbm[row0:row0 + _sm_P_TILE, 0:D], src=de_sb)


    @nki.jit
    def norm_smear_bwd(dout, e_or_x, rstd, gate, T, input_is_x=False):
        """Backward of norm_smear_fwd.

        Args:
            dout: bf16 [N, D] gradient of out.
            e_or_x: bf16 [N, D]. Either the embeddings e (default
            x is recomputed
                bit-identically on ScalarE and the norm backward uses e exactly, as
                eager autograd does) or the saved normed x (input_is_x=True
                the
                norm backward then uses xhat = bf16 x).
            rstd: fp32 [N, 1] from the forward.
            gate: fp32 [D].
            T: sequence length (trace-time int, multiple of 128).
            input_is_x: selects the meaning of e_or_x.

        Returns:
            de: bf16 [N, D].
            dgate: fp32 [D], fully reduced over all N rows. With kernel[2] the
                programs exchange [1, D] partials via sendrecv and each writes the
                identical total, so the caller does NOT sum anything.
        """
        N, D = _sm__check_shapes(dout, T)
        _sm_kernel_assert(tuple(e_or_x.shape) == (N, D), f"e_or_x must be [{N}, {D}]")
        _sm_kernel_assert(tuple(rstd.shape) == (N, 1), f"rstd must be [{N}, 1]")
        n_tb = T // _sm_P_TILE

        de_hbm = nl.ndarray((N, D), dtype=dout.dtype, buffer=nl.shared_hbm)
        dgate_hbm = nl.ndarray((D,), dtype=nl.float32, buffer=nl.shared_hbm)

        g_sb = _sm__gate_tiles(gate, D)
        zero_row = nl.ndarray((1, D), dtype=dout.dtype, buffer=nl.sbuf)
        nisa.memset(dst=zero_row, value=0.0)
        acc = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=acc, value=0.0)

        first_seq, seq_count, prog_id, num_progs = _sm__program_shard(N // T)
        if seq_count > 0:
            for s_idx in nl.affine_range(seq_count):
                base = (first_seq + s_idx) * T
                if n_tb > 1:
                    for tb in nl.affine_range(n_tb - 1):
                        _sm__bwd_tile(dout, e_or_x, rstd, base + tb * _sm_P_TILE, False, input_is_x, D,
                                  g_sb, zero_row, acc, de_hbm)
                _sm__bwd_tile(dout, e_or_x, rstd, base + (n_tb - 1) * _sm_P_TILE, True, input_is_x, D,
                          g_sb, zero_row, acc, de_hbm)

        # dgate = g(1-g) * sum over rows (cross-partition reduce, then across programs)
        total = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_partition_reduce(dst=total, op=nl.add, data=acc)
        if num_progs > 1:
            remote = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.sendrecv(src=total, dst=remote, pipe_id=0,
                          send_to_rank=(1 - prog_id), recv_from_rank=(1 - prog_id))
            nisa.tensor_tensor(dst=total, data1=total, data2=remote, op=nl.add)
        # dsig = g - g^2 on partition 0
        g0 = g_sb[0:1, 0:D]
        g2 = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=g2, data1=g0, data2=g0, op=nl.multiply)
        dsig = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=dsig, data1=g0, data2=g2, op=nl.subtract)
        dgate_sb = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=dgate_sb, data1=total, data2=dsig, op=nl.multiply)
        nisa.dma_copy(dst=dgate_hbm.ap(pattern=[[D, 1], [1, D]], offset=0), src=dgate_sb)

        return de_hbm, dgate_hbm

# NKI fused AdamW for the two large tables (training only). Inlined verbatim from
# aws-neuron/nki-library nkilib/experimental/optimizer/fused_adam.py (sha256 6ae83c22...),
# Copyright Amazon.com, Inc. or its affiliates, Apache License 2.0; helper names prefixed.
if _NKI_AVAILABLE:

    # Free-dim tile size. Needs ~5 SBUF tiles per iteration (p, g, ea, eas, t0).
    _adam__F_SIZE_BF16 = 4096
    _adam__F_SIZE_F32 = 2048


    def _adam__adam_tile_compute(
        param,
        grad,
        exp_avg,
        exp_avg_sq,
        max_exp_avg_sq,
        step_size,
        inv_bc2_sqrt,
        weight_decay,
        beta1,
        beta2,
        eps,
        one_minus_beta1,
        one_minus_beta2,
        decoupled_wd,
        amsgrad,
    ):
        """
        Pure Adam compute for one tile.

        All inputs/outputs are SBUF tensors. Performs the core Adam/AdamW/AMSGrad
        update computation including moment updates and parameter updates.

        Args:
            param (nl.ndarray): Parameter tensor in SBUF
            grad (nl.ndarray): Gradient tensor in SBUF
            exp_avg (nl.ndarray): First moment estimate in SBUF
            exp_avg_sq (nl.ndarray): Second moment estimate in SBUF
            max_exp_avg_sq (nl.ndarray): Max second moment (AMSGrad only) in SBUF
            step_size (nl.ndarray): Bias-corrected learning rate in SBUF
            inv_bc2_sqrt (nl.ndarray): Inverse bias correction sqrt in SBUF
            weight_decay (nl.ndarray): Weight decay factor in SBUF
            beta1 (float): First moment decay factor
            beta2 (float): Second moment decay factor
            eps (float): Epsilon for numerical stability
            one_minus_beta1 (float): 1 - beta1
            one_minus_beta2 (float): 1 - beta2
            decoupled_wd (bool): If True, use AdamW decoupled weight decay
            amsgrad (bool): If True, use AMSGrad variant

        Returns:
            tuple: (param, exp_avg, exp_avg_sq, max_exp_avg_sq) updated tensors
        """
        # Adam L2 reg: grad = grad + weight_decay * param
        if not decoupled_wd:
            nisa.scalar_tensor_tensor(
                dst=grad, data=param, op0=nl.multiply, operand0=weight_decay, op1=nl.add, operand1=grad
            )

        # First moment: exp_avg = beta1 * exp_avg + (1 - beta1) * grad
        temp0 = nl.ndarray(exp_avg.shape, dtype=exp_avg.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=temp0, data=exp_avg, op0=nl.multiply, operand0=beta1, engine=nisa.scalar_engine)
        nisa.scalar_tensor_tensor(
            dst=exp_avg, data=grad, op0=nl.multiply, operand0=one_minus_beta1, op1=nl.add, operand1=temp0
        )

        # Second moment: exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad^2
        nisa.tensor_scalar(dst=temp0, data=exp_avg_sq, op0=nl.multiply, operand0=beta2, engine=nisa.scalar_engine)
        nisa.tensor_tensor(dst=grad, data1=grad, data2=grad, op=nl.multiply)  # grad = grad^2
        nisa.scalar_tensor_tensor(
            dst=exp_avg_sq, data=grad, op0=nl.multiply, operand0=one_minus_beta2, op1=nl.add, operand1=temp0
        )

        # AMSGrad: denom_src = max(max_exp_avg_sq, exp_avg_sq)
        if amsgrad:
            nisa.tensor_tensor(dst=max_exp_avg_sq, data1=max_exp_avg_sq, data2=exp_avg_sq, op=nl.maximum)
            denom_src = max_exp_avg_sq
        else:
            denom_src = exp_avg_sq

        # denom = sqrt(denom_src) * inv_bc2_sqrt + eps; update = exp_avg / denom * step_size
        nisa.activation(dst=temp0, op=nl.sqrt, data=denom_src)
        nisa.tensor_scalar(
            dst=temp0,
            data=temp0,
            op0=nl.multiply,
            operand0=inv_bc2_sqrt,
            op1=nl.add,
            operand1=eps,
            engine=nisa.scalar_engine,
        )
        nisa.activation(dst=temp0, data=temp0, op=nl.reciprocal)
        nisa.tensor_tensor(dst=grad, data1=exp_avg, data2=temp0, op=nl.multiply)
        nisa.tensor_scalar(dst=grad, data=grad, op0=nl.multiply, operand0=step_size, engine=nisa.scalar_engine)

        # param_new: AdamW decoupled decay param = param * weight_decay - update; Adam: param = param - update
        if decoupled_wd:
            nisa.scalar_tensor_tensor(
                dst=param, data=param, op0=nl.multiply, operand0=weight_decay, op1=nl.subtract, operand1=grad
            )
        else:
            nisa.tensor_tensor(dst=param, data1=param, data2=grad, op=nl.subtract)

        return param, exp_avg, exp_avg_sq, max_exp_avg_sq


    def _adam__adam_tile_step(
        param_ptr,
        grad_ptr,
        exp_avg_ptr,
        exp_avg_sq_ptr,
        max_exp_avg_sq_ptr,
        param_out,
        exp_avg_out,
        exp_avg_sq_out,
        max_exp_avg_sq_out,
        shape,
        access_pattern,
        offset,
        step_size,
        inv_bc2_sqrt,
        weight_decay,
        beta1,
        beta2,
        eps,
        one_minus_beta1,
        one_minus_beta2,
        decoupled_wd,
        amsgrad,
    ):
        """
        Load inputs, call _adam__adam_tile_compute, store outputs.

        Shape/access_pattern/offset differ between main and tail tiles.

        Args:
            param_ptr (nl.ndarray): Parameter tensor pointer on HBM
            grad_ptr (nl.ndarray): Gradient tensor pointer on HBM
            exp_avg_ptr (nl.ndarray): First moment pointer on HBM
            exp_avg_sq_ptr (nl.ndarray): Second moment pointer on HBM
            max_exp_avg_sq_ptr (nl.ndarray): Max second moment pointer on HBM
            param_out (nl.ndarray): Output parameter tensor on HBM
            exp_avg_out (nl.ndarray): Output first moment on HBM
            exp_avg_sq_out (nl.ndarray): Output second moment on HBM
            max_exp_avg_sq_out (nl.ndarray): Output max second moment on HBM
            shape (tuple): Shape of the tile
            access_pattern (list): Access pattern for DMA
            offset (int): Offset for DMA
            step_size (nl.ndarray): Bias-corrected learning rate
            inv_bc2_sqrt (nl.ndarray): Inverse bias correction sqrt
            weight_decay (nl.ndarray): Weight decay factor
            beta1 (float): First moment decay factor
            beta2 (float): Second moment decay factor
            eps (float): Epsilon for numerical stability
            one_minus_beta1 (float): 1 - beta1
            one_minus_beta2 (float): 1 - beta2
            decoupled_wd (bool): If True, use AdamW decoupled weight decay
            amsgrad (bool): If True, use AMSGrad variant
        """
        param = nl.ndarray(shape, dtype=param_ptr.dtype, buffer=nl.sbuf)
        grad = nl.ndarray(shape, dtype=grad_ptr.dtype, buffer=nl.sbuf)
        exp_avg = nl.ndarray(shape, dtype=exp_avg_ptr.dtype, buffer=nl.sbuf)
        exp_avg_sq = nl.ndarray(shape, dtype=exp_avg_sq_ptr.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=param, src=param_ptr.ap(access_pattern, offset))
        nisa.dma_copy(dst=grad, src=grad_ptr.ap(access_pattern, offset))
        nisa.dma_copy(dst=exp_avg, src=exp_avg_ptr.ap(access_pattern, offset))
        nisa.dma_copy(dst=exp_avg_sq, src=exp_avg_sq_ptr.ap(access_pattern, offset))

        if amsgrad:
            max_exp_avg_sq = nl.ndarray(shape, dtype=max_exp_avg_sq_ptr.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=max_exp_avg_sq, src=max_exp_avg_sq_ptr.ap(access_pattern, offset))
        else:
            max_exp_avg_sq = None

        param, exp_avg, exp_avg_sq, max_exp_avg_sq = _adam__adam_tile_compute(
            param,
            grad,
            exp_avg,
            exp_avg_sq,
            max_exp_avg_sq,
            step_size,
            inv_bc2_sqrt,
            weight_decay,
            beta1,
            beta2,
            eps,
            one_minus_beta1,
            one_minus_beta2,
            decoupled_wd,
            amsgrad,
        )

        nisa.dma_copy(dst=param_out.ap(access_pattern, offset), src=param)
        nisa.dma_copy(dst=exp_avg_out.ap(access_pattern, offset), src=exp_avg)
        nisa.dma_copy(dst=exp_avg_sq_out.ap(access_pattern, offset), src=exp_avg_sq)
        if amsgrad:
            nisa.dma_copy(dst=max_exp_avg_sq_out.ap(access_pattern, offset), src=max_exp_avg_sq)


    def _adam__adam_kernel_impl(
        param_ptr,
        grad_ptr,
        exp_avg_ptr,
        exp_avg_sq_ptr,
        max_exp_avg_sq_ptr,
        step_size_ptr,
        inv_bc2_sqrt_ptr,
        wd_factor_ptr,
        numel,
        beta1,
        beta2,
        eps,
        decoupled_wd,
        amsgrad,
    ):
        """
        Internal implementation for Adam/AdamW/AMSGrad optimizer kernel with SPMD tiling and Scalar Engine fusion.

        This kernel implements the Adam optimizer family (Adam, AdamW, AMSGrad) with efficient
        SPMD parallelization across 2 cores and fused scalar operations. It uses flat memory
        access patterns via .ap() for optimal performance.

        TODO: Specify intended usage range (e.g., parameter count, batch size)

        Dimensions:
            N: Number of elements in the parameter tensor (numel)
            P_MAX: Partition dimension size (128)

        Args:
            param_ptr (nl.ndarray): [N], Parameter tensor on HBM
            grad_ptr (nl.ndarray): [N], Gradient tensor on HBM
            exp_avg_ptr (nl.ndarray): [N], First moment estimate tensor on HBM
            exp_avg_sq_ptr (nl.ndarray): [N], Second moment estimate tensor on HBM
            max_exp_avg_sq_ptr (nl.ndarray): [N], Max second moment tensor on HBM (AMSGrad only)
            step_size_ptr (nl.ndarray): [P_MAX, 1], Bias-corrected step size on HBM
            inv_bc2_sqrt_ptr (nl.ndarray): [P_MAX, 1], Inverse bias correction sqrt on HBM
            wd_factor_ptr (nl.ndarray): [P_MAX, 1], Weight decay factor on HBM
            numel (int): Number of elements in the parameter tensor
            beta1 (float): First moment decay factor (typically 0.9)
            beta2 (float): Second moment decay factor (typically 0.999)
            eps (float): Epsilon for numerical stability (typically 1e-8)
            decoupled_wd (bool): If True, use AdamW decoupled weight decay
            else Adam L2 reg
            amsgrad (bool): If True, use AMSGrad variant with max second moment

        Returns:
            param_out (nl.ndarray): [N], Updated parameter tensor on HBM
            exp_avg_out (nl.ndarray): [N], Updated first moment tensor on HBM
            exp_avg_sq_out (nl.ndarray): [N], Updated second moment tensor on HBM
            max_exp_avg_sq_out (nl.ndarray): [N], Updated max second moment tensor on HBM (if amsgrad=True)

        Notes:
            - SPMD parallelization splits work across num_programs cores
            - Scalar tensors (step_size, inv_bc2_sqrt, wd_factor) have shape [P_MAX, 1]
            - For AdamW (decoupled_wd=True): param = param * wd_factor - update
            - For Adam (decoupled_wd=False): grad = grad + wd_factor * param, then param = param - update
            - AMSGrad uses max(max_exp_avg_sq, exp_avg_sq) as denominator

        Pseudocode:
            # Variable naming conventions:
            # param = parameter tensor
            # grad = gradient tensor
            # exp_avg = first moment estimate (m_t = E[grad])
            # exp_avg_sq = second moment estimate (v_t = E[grad^2])
            # max_exp_avg_sq = running max of v_t (AMSGrad only, v_hat_t)
            # step_size = lr / (1 - beta1^t), bias-corrected learning rate
            # inv_bc2_sqrt = 1 / sqrt(1 - beta2^t), bias correction for v_t
            # wd_factor = weight decay factor: (1 - lr*lambda) for AdamW, lambda for Adam

            one_minus_beta1 = 1.0 - beta1
            one_minus_beta2 = 1.0 - beta2

            # SPMD split work across cores
            per_core = (numel + num_cores - 1) // num_cores
            core_base = core_id * per_core
            core_n = min(per_core, numel - core_base)

            # Process tiles
            for tile_idx in range(num_tiles):
                # Load tile from HBM to SBUF
                param_tile = load(param_ptr[tile_offset:tile_offset+tile_size])
                grad_tile = load(grad_ptr[tile_offset:tile_offset+tile_size])
                exp_avg_tile = load(exp_avg_ptr[tile_offset:tile_offset+tile_size])
                exp_avg_sq_tile = load(exp_avg_sq_ptr[tile_offset:tile_offset+tile_size])

                # Adam L2 regularization (if not decoupled)
                if not decoupled_wd:
                    grad_tile = grad_tile + wd_factor * param_tile

                # Update first moment
                exp_avg_tile = beta1 * exp_avg_tile + (1 - beta1) * grad_tile

                # Update second moment
                exp_avg_sq_tile = beta2 * exp_avg_sq_tile + (1 - beta2) * grad_tile^2

                # Compute denominator
                if amsgrad:
                    max_exp_avg_sq_tile = max(max_exp_avg_sq_tile, exp_avg_sq_tile)
                    denom = sqrt(max_exp_avg_sq_tile) * inv_bc2_sqrt + eps
                else:
                    denom = sqrt(exp_avg_sq_tile) * inv_bc2_sqrt + eps

                # Compute update
                update = exp_avg_tile / denom * step_size

                # Update parameter
                if decoupled_wd:
                    param_tile = param_tile * wd_factor - update
                else:
                    param_tile = param_tile - update

                # Store tile back to HBM
                store(param_out[tile_offset:tile_offset+tile_size], param_tile)
                store(exp_avg_out[tile_offset:tile_offset+tile_size], exp_avg_tile)
                store(exp_avg_sq_out[tile_offset:tile_offset+tile_size], exp_avg_sq_tile)

            # Handle tail (remainder elements)
            if tail > 0:
                # Process tail with adjusted tile size
                ...
        """
        P_MAX = nl.tile_size.pmax
        one_minus_beta1 = 1.0 - beta1
        one_minus_beta2 = 1.0 - beta2

        param_out = nl.ndarray(param_ptr.shape, dtype=param_ptr.dtype, buffer=nl.shared_hbm)
        exp_avg_out = nl.ndarray(param_ptr.shape, dtype=param_ptr.dtype, buffer=nl.shared_hbm)
        exp_avg_sq_out = nl.ndarray(param_ptr.shape, dtype=param_ptr.dtype, buffer=nl.shared_hbm)
        max_exp_avg_sq_out = nl.ndarray(param_ptr.shape, dtype=param_ptr.dtype, buffer=nl.shared_hbm)

        # Load scalar tensors (shape [P_MAX, 1], same value across all partitions)
        step_size = nl.ndarray(step_size_ptr.shape, dtype=step_size_ptr.dtype, buffer=nl.sbuf)
        inv_bc2_sqrt = nl.ndarray(inv_bc2_sqrt_ptr.shape, dtype=inv_bc2_sqrt_ptr.dtype, buffer=nl.sbuf)
        weight_decay = nl.ndarray(wd_factor_ptr.shape, dtype=wd_factor_ptr.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=step_size, src=step_size_ptr)
        nisa.dma_copy(dst=inv_bc2_sqrt, src=inv_bc2_sqrt_ptr)
        nisa.dma_copy(dst=weight_decay, src=wd_factor_ptr)

        f_size = _adam__F_SIZE_F32 if param_ptr.dtype == nl.float32 else _adam__F_SIZE_BF16
        tile_size = P_MAX * f_size

        # SPMD split
        num_progs = nl.num_programs(0)
        prog_id = nl.program_id(0)
        per_prog = (numel + num_progs - 1) // num_progs
        core_base = prog_id * per_prog
        core_n = min(per_prog, numel - core_base)
        core_n_aligned = (core_n // P_MAX) * P_MAX
        tail = core_n - core_n_aligned
        num_tiles = (core_n_aligned + tile_size - 1) // tile_size

        for tile_idx in nl.affine_range(num_tiles):
            offset = core_base + tile_idx * tile_size
            masked_f = min(f_size, (core_n_aligned - tile_idx * tile_size) // P_MAX)
            _adam__adam_tile_step(
                param_ptr,
                grad_ptr,
                exp_avg_ptr,
                exp_avg_sq_ptr,
                max_exp_avg_sq_ptr,
                param_out,
                exp_avg_out,
                exp_avg_sq_out,
                max_exp_avg_sq_out,
                (P_MAX, masked_f),
                [[masked_f, P_MAX], [1, masked_f]],
                offset,
                step_size,
                inv_bc2_sqrt,
                weight_decay,
                beta1,
                beta2,
                eps,
                one_minus_beta1,
                one_minus_beta2,
                decoupled_wd,
                amsgrad,
            )

        if tail > 0:
            tail_offset = core_base + core_n_aligned
            _adam__adam_tile_step(
                param_ptr,
                grad_ptr,
                exp_avg_ptr,
                exp_avg_sq_ptr,
                max_exp_avg_sq_ptr,
                param_out,
                exp_avg_out,
                exp_avg_sq_out,
                max_exp_avg_sq_out,
                (tail, 1),
                [[1, tail], [1, 1]],
                tail_offset,
                step_size[0:tail, 0:1],
                inv_bc2_sqrt[0:tail, 0:1],
                weight_decay[0:tail, 0:1],
                beta1,
                beta2,
                eps,
                one_minus_beta1,
                one_minus_beta2,
                decoupled_wd,
                amsgrad,
            )

        if amsgrad:
            return param_out, exp_avg_out, exp_avg_sq_out, max_exp_avg_sq_out
        return param_out, exp_avg_out, exp_avg_sq_out


    @nki.jit
    def _adam_adam_kernel(
        param_ptr,
        grad_ptr,
        exp_avg_ptr,
        exp_avg_sq_ptr,
        max_exp_avg_sq_ptr,
        step_size_ptr,
        inv_bc2_sqrt_ptr,
        wd_factor_ptr,
        numel,
        beta1,
        beta2,
        eps,
        amsgrad=False,
    ):
        """
        Adam optimizer kernel with L2 regularization.

        This kernel implements the Adam optimizer with L2 weight regularization.
        For decoupled weight decay (AdamW), use adamw_kernel instead.

        TODO: Specify intended usage range (e.g., parameter count, batch size)

        Dimensions:
            N: Number of elements in the parameter tensor (numel)
            P_MAX: Partition dimension size (128)

        Args:
            param_ptr (nl.ndarray): [N], Parameter tensor on HBM
            grad_ptr (nl.ndarray): [N], Gradient tensor on HBM
            exp_avg_ptr (nl.ndarray): [N], First moment estimate tensor on HBM
            exp_avg_sq_ptr (nl.ndarray): [N], Second moment estimate tensor on HBM
            max_exp_avg_sq_ptr (nl.ndarray): [N], Max second moment tensor on HBM (AMSGrad only)
            step_size_ptr (nl.ndarray): [P_MAX, 1], Bias-corrected step size on HBM
            inv_bc2_sqrt_ptr (nl.ndarray): [P_MAX, 1], Inverse bias correction sqrt on HBM
            wd_factor_ptr (nl.ndarray): [P_MAX, 1], Weight decay coefficient (lambda) on HBM
            numel (int): Number of elements in the parameter tensor
            beta1 (float): First moment decay factor (typically 0.9)
            beta2 (float): Second moment decay factor (typically 0.999)
            eps (float): Epsilon for numerical stability (typically 1e-8)
            amsgrad (bool): If True, use AMSGrad variant (default: False)

        Returns:
            param_out (nl.ndarray): [N], Updated parameter tensor on HBM
            exp_avg_out (nl.ndarray): [N], Updated first moment tensor on HBM
            exp_avg_sq_out (nl.ndarray): [N], Updated second moment tensor on HBM
            max_exp_avg_sq_out (nl.ndarray): [N], Updated max second moment (if amsgrad=True)

        Notes:
            - Uses L2 regularization: grad = grad + lambda * param
            - For decoupled weight decay (AdamW), use adamw_kernel instead

        Pseudocode:
            # Adam with L2 regularization
            grad = grad + wd_factor * param
            exp_avg = beta1 * exp_avg + (1 - beta1) * grad
            exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad^2
            denom = sqrt(exp_avg_sq) * inv_bc2_sqrt + eps
            update = exp_avg / denom * step_size
            param = param - update
        """
        return _adam__adam_kernel_impl(
            param_ptr,
            grad_ptr,
            exp_avg_ptr,
            exp_avg_sq_ptr,
            max_exp_avg_sq_ptr,
            step_size_ptr,
            inv_bc2_sqrt_ptr,
            wd_factor_ptr,
            numel,
            beta1,
            beta2,
            eps,
            decoupled_wd=False,
            amsgrad=amsgrad,
        )


    @nki.jit
    def adamw_kernel(
        param_ptr,
        grad_ptr,
        exp_avg_ptr,
        exp_avg_sq_ptr,
        max_exp_avg_sq_ptr,
        step_size_ptr,
        inv_bc2_sqrt_ptr,
        wd_factor_ptr,
        numel,
        beta1,
        beta2,
        eps,
        amsgrad=False,
    ):
        """
        AdamW optimizer kernel with decoupled weight decay.

        This kernel implements the AdamW optimizer with decoupled weight decay.
        For L2 regularization (Adam), use _adam_adam_kernel instead.

        TODO: Specify intended usage range (e.g., parameter count, batch size)

        Dimensions:
            N: Number of elements in the parameter tensor (numel)
            P_MAX: Partition dimension size (128)

        Args:
            param_ptr (nl.ndarray): [N], Parameter tensor on HBM
            grad_ptr (nl.ndarray): [N], Gradient tensor on HBM
            exp_avg_ptr (nl.ndarray): [N], First moment estimate tensor on HBM
            exp_avg_sq_ptr (nl.ndarray): [N], Second moment estimate tensor on HBM
            max_exp_avg_sq_ptr (nl.ndarray): [N], Max second moment tensor on HBM (AMSGrad only)
            step_size_ptr (nl.ndarray): [P_MAX, 1], Bias-corrected step size on HBM
            inv_bc2_sqrt_ptr (nl.ndarray): [P_MAX, 1], Inverse bias correction sqrt on HBM
            wd_factor_ptr (nl.ndarray): [P_MAX, 1], Weight decay factor (1 - lr*lambda) on HBM
            numel (int): Number of elements in the parameter tensor
            beta1 (float): First moment decay factor (typically 0.9)
            beta2 (float): Second moment decay factor (typically 0.999)
            eps (float): Epsilon for numerical stability (typically 1e-8)
            amsgrad (bool): If True, use AMSGrad variant (default: False)

        Returns:
            param_out (nl.ndarray): [N], Updated parameter tensor on HBM
            exp_avg_out (nl.ndarray): [N], Updated first moment tensor on HBM
            exp_avg_sq_out (nl.ndarray): [N], Updated second moment tensor on HBM
            max_exp_avg_sq_out (nl.ndarray): [N], Updated max second moment (if amsgrad=True)

        Notes:
            - Uses decoupled weight decay: param = param * wd_factor - update
            - For L2 regularization (Adam), use _adam_adam_kernel instead

        Pseudocode:
            # AdamW with decoupled weight decay
            exp_avg = beta1 * exp_avg + (1 - beta1) * grad
            exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad^2
            denom = sqrt(exp_avg_sq) * inv_bc2_sqrt + eps
            update = exp_avg / denom * step_size
            param = param * wd_factor - update
        """
        return _adam__adam_kernel_impl(
            param_ptr,
            grad_ptr,
            exp_avg_ptr,
            exp_avg_sq_ptr,
            max_exp_avg_sq_ptr,
            step_size_ptr,
            inv_bc2_sqrt_ptr,
            wd_factor_ptr,
            numel,
            beta1,
            beta2,
            eps,
            decoupled_wd=True,
            amsgrad=amsgrad,
        )


def _emb8_scale(g: torch.Tensor) -> torch.Tensor:
    """[240 / amax(g), amax(g) / 240]: the global FP8 scale pair for embedding_bwd8."""
    m = g.float().abs().amax().clamp_min(1e-30)
    return torch.stack([240.0 / m, m / 240.0])


_COMPILED_EMB8_SCALE = None


def _expand_rows(compact_grad: torch.Tensor, ids: torch.Tensor, vocab: int) -> torch.Tensor:
    """Dense [vocab, D] gradient from compact rows at unique ids (other rows zero)."""
    return compact_grad.new_zeros((vocab, compact_grad.shape[1])).index_copy(0, ids.long(), compact_grad)


class _EmbeddingNki(torch.autograd.Function):
    """bf16 embedding lookup whose table gradient comes from the NKI one-hot GEMM."""

    @staticmethod
    def forward(ctx, idx, weight):
        compact = _EMB_COMPACT if EMB_BWD_FP8 else None
        ctx.compact = compact is not None
        ctx.save_for_backward(idx, *(compact if compact is not None else ()))
        ctx.vocab = weight.shape[0]
        # Cast the table (32 MB) before the gather rather than the gathered rows (128 MB): same bits.
        return F.embedding(idx, weight.to(COMPUTE_DTYPE))

    @staticmethod
    def backward(ctx, grad):
        idx = ctx.saved_tensors[0]
        flat = grad.reshape(-1, grad.shape[-1]).contiguous()
        if ctx.compact:
            inv, ids = ctx.saved_tensors[1:]
            rows = embedding_bwd8[2](inv, flat, _COMPILED_EMB8_SCALE(flat), EMB_COMPACT_VOCAB)
            return None, _compiled(f"expand_rows_{ctx.vocab}", _expand_rows)(rows, ids, ctx.vocab)
        if EMB_BWD_FP8:
            return None, embedding_bwd8[2](idx.reshape(-1).to(torch.int32), flat, _COMPILED_EMB8_SCALE(flat),
                                           ctx.vocab)
        return None, embedding_bwd[2](idx.reshape(-1).to(torch.int32), flat, ctx.vocab)


def ngram_ids(idx: torch.Tensor, table: int, rows: int) -> torch.Tensor:
    """Bucket of each (previous, current) token pair under hash head `table`, in [0, NGRAM_PRIME).

    The first position of every row has no previous token and uses the reserved last row. Causal,
    per-row and stateless; int32 arithmetic stays below 2**31 for token ids below 32768."""
    a, b = NGRAM_HASHES[table]
    t = idx.to(torch.int32)
    pair = (a * t[:, 1:] + b * t[:, :-1]) % NGRAM_PRIME
    return torch.cat((torch.full_like(t[:, :1], rows - 1), pair), dim=1)


class _HashEmbeddingNki(torch.autograd.Function):
    """_EmbeddingNki for hashed ids: the table gradient always comes from the full-row one-hot GEMM
    on the given ids, because the compact path's token mapping does not apply to hashed rows."""

    @staticmethod
    def forward(ctx, ids, weight, inv=None, uid=None):
        ctx.compact = inv is not None and EMB_BWD_FP8
        ctx.save_for_backward(ids, *((inv, uid) if ctx.compact else ()))
        ctx.vocab = weight.shape[0]
        return F.embedding(ids, weight.to(COMPUTE_DTYPE))

    @staticmethod
    def backward(ctx, grad):
        ids = ctx.saved_tensors[0]
        flat = grad.reshape(-1, grad.shape[-1]).contiguous()
        if ctx.compact:
            inv, uid = ctx.saved_tensors[1:]
            rows = embedding_bwd8[2](inv, flat, _COMPILED_EMB8_SCALE(flat), inv.shape[0])
            return None, _compiled(f"expand_rows_{ctx.vocab}", _expand_rows)(rows, uid, ctx.vocab), None, None
        if EMB_BWD_FP8:
            return None, embedding_bwd8[2](ids.reshape(-1).to(torch.int32), flat, _COMPILED_EMB8_SCALE(flat),
                                           ctx.vocab), None, None
        return None, embedding_bwd[2](ids.reshape(-1).to(torch.int32), flat, ctx.vocab), None, None


def hostmem_rows(idx: torch.Tensor, spec, prime: int, rows: int,
                 case_heads: tuple = (), case_ids: torch.Tensor | None = None) -> torch.Tensor:
    """[B, T, K] int64 row of every position under each host-memory head, computed on the CPU.

    Head k with multipliers (c_0, ..., c_{o-1}) maps the o-token window ending at position p to
    (c_0 * x[p] + c_1 * x[p-1] + ... + c_{o-1} * x[p-o+1]) mod prime. Positions p < o-1 have no full window
    and use the reserved row rows-1-p. Exact int64 arithmetic (every sum stays below 2**41); causal, per-row
    and stateless, so the training gather and the scoring lookup index identical rows on any device."""
    x = idx.detach().to("cpu").to(torch.int64)   # move first: no int64 tensor on the device
    if any(k < 0 or k >= len(spec) for k in case_heads):
        raise ValueError("Case-sharing head outside memory specification")
    if case_heads and case_ids is None:
        raise ValueError("Case-sharing heads require the fixed memory key map")
    canonical = case_ids[x].to(torch.int64) if case_heads else None
    b, t = x.shape
    out = torch.empty((b, t, len(spec)), dtype=torch.int64)
    for k, mults in enumerate(spec):
        tokens = canonical if k in case_heads else x
        order = len(mults)
        for p in range(min(order - 1, t)):
            out[:, p, k] = rows - 1 - p
        if t >= order:
            h = mults[0] * tokens[:, order - 1:]
            for j in range(1, order):
                h = h + mults[j] * tokens[:, order - 1 - j:t - j]
            out[:, order - 1:, k] = h % prime
    return out


class HostKeyMap(nn.Module):
    """Fixed CPU lookup keys, registered as non-parameter checkpoint data."""

    def __init__(self):
        super().__init__()
        self.register_buffer("ids", _HOSTMEM_CASE_IDS.clone(), persistent=True)

    def _apply(self, fn, recurse=True):
        # Host lookups must keep integer keys on CPU, like HostEmbedding below.
        return self


class HostEmbedding(nn.Embedding):
    """Scoring table that stays in host memory (the checkpoint's memory-mapped tensor): `.to(device)` leaves it in
    place and `GPT.hostmem_lookup` gathers its rows on the CPU. At 68.7 GB it cannot live on every scoring rank."""

    def _apply(self, fn, recurse=True):
        return self


def _raise_system_exit(signum, _frame):
    """SIGTERM -> SystemExit, so rank 0's exit handler removes the host-memory files."""
    raise SystemExit(128 + signum)


class HostMemory:
    """Training-time host-memory tables (40-hostmem; 44 alternates two device leaves), shared by all ranks of the run.

    One directory per run attempt under $HOSTMEM_SHM_ROOT (default /dev/shm), created by rank 0:
      state.i32   [K*R, 2d]               per key head*R + row: fp32 master (d words), then bf16 Adam m and v
      shadow.bf16 [K*R, d]                bf16 copy of the masters: read by the gathers, exported as checkpoint
      grads.bf16  [S, W, B*T*K, d]        each rank's mem.grad per exchange slot (its device-to-host copy target)
      index.i64   [S, W, W+1 + 2*B*T*K]   each rank's owner offsets, keys sorted by owner, positions in grads
    S = HOSTMEM_SLOTS, cycled by step. Rank r owns rows [r*R//W, (r+1)*R//W) of every head.

    Deterministic pipeline, HOSTMEM_STALENESS = L steps stale. gather(j), at the publish of batch j, waits for the
    global update j-1-L, hashes the CPU ids and copies the bf16 rows into the device leaf mem[j % 2] (two leaves,
    alternating like 42's batch buffer sets). push(s), after the boundary of step s, copies mem[s % 2].grad into
    its slot and queues update s. The update thread
    then (1) writes this rank's owner-sorted keys and passes barrier A; (2) aggregates as owner: every
    contribution to its rows, summed in rank order and then token order, divided by W (the data-parallel mean);
    (3) waits for the local gather of batch s+L and barrier B, so no rank still reads rows that update s changes;
    (4) applies Adam to those rows only and refreshes their bf16 copy; (5) passes barrier C, after which update
    s is complete on every rank, before any gather of batch s+L+1.
    """

    def __init__(self, config: GPTConfig, batch_size: int, seq_len: int, device: torch.device, group=None):
        world, rank = _dp_world_rank()
        if world > 1 and group is None:
            raise ValueError("HostMemory needs the gloo group of its update thread")
        if not 0 < world <= 256:
            raise ValueError("owner ids are sorted as uint8")
        if HOSTMEM_STALENESS < 1 or HOSTMEM_SLOTS < 2:
            raise ValueError("the pipeline needs one step of staleness and two exchange slots")
        self.world, self.rank, self.group = world, rank, group
        self.spec = tuple(tuple(int(c) for c in head) for head in config.hostmem_spec)
        self.case_heads = tuple(config.hostmem_case_heads)
        self.heads, self.rows = config.hostmem_heads, config.hostmem_rows
        self.dim, self.prime = config.hostmem_dim, config.hostmem_prime
        if len(self.spec) != self.heads or self.heads * self.dim > config.n_embd:
            raise ValueError("host-memory heads must fit in n_embd")
        if not (self.spec and min(map(len, self.spec)) >= 1
                and self.prime + max(map(len, self.spec)) - 1 <= self.rows):
            raise ValueError("host-memory rows must hold the hash range and the reserved rows")
        k_, r_, d_, s_ = self.heads, self.rows, self.dim, HOSTMEM_SLOTS
        self.entries = e_ = batch_size * seq_len * k_
        self.lr0 = VALUE_EMBED_LR * (config.n_embd / 768) ** -0.5
        self.updates = 0
        name = [None]
        if rank == 0:
            root = os.environ.get("HOSTMEM_SHM_ROOT", "/dev/shm")
            name = [tempfile.mkdtemp(prefix=f"hostmem-{os.getpid()}-", dir=root)]
        if world > 1:
            dist.broadcast_object_list(name, src=0, group=group)
        self.dir = Path(name[0])
        if rank == 0:
            atexit.register(self.remove_files)
            if threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGTERM, _raise_system_exit)
        layout = {"state.i32": ((k_ * r_, 2 * d_), torch.int32),
                  "shadow.bf16": ((k_ * r_, d_), torch.bfloat16),
                  "grads.bf16": ((s_, world, e_, d_), torch.bfloat16),
                  "index.i64": ((s_, world, world + 1 + 2 * e_), torch.int64)}
        if rank == 0:
            for fname, (shape, dtype) in layout.items():
                with open(self.dir / fname, "wb") as handle:   # sparse: the tables start at zero
                    handle.truncate(math.prod(shape) * torch.empty((), dtype=dtype).element_size())
        self._barrier()
        maps = {fname: torch.from_file(str(self.dir / fname), shared=True, size=math.prod(shape),
                                       dtype=dtype).view(shape)
                for fname, (shape, dtype) in layout.items()}
        self._state, self._shadow, self._grads = maps["state.i32"], maps["shadow.bf16"], maps["grads.bf16"]
        index = maps["index.i64"]
        self._offsets = index[..., :world + 1]
        self._keys = index[..., world + 1:world + 1 + e_]
        self._pos = index[..., world + 1 + e_:]
        # First touch of the owned rows (local pages), then map every shared page this rank reads.
        lo, hi = rank * r_ // world, (rank + 1) * r_ // world
        for k in range(k_):
            self._state[k * r_ + lo:k * r_ + hi].zero_()
            self._shadow[k * r_ + lo:k * r_ + hi].zero_()
        self._grads[:, rank].zero_()
        index[:, rank].zero_()
        self._barrier()
        for shared in (self._shadow, self._grads, index):
            flat = shared.view(-1)
            flat[::4096 // flat.element_size()].float().sum()
        self._head_offsets = torch.arange(k_, dtype=torch.int64) * r_
        self._host_rows = torch.zeros((e_, d_), dtype=torch.bfloat16)
        c = HOSTMEM_CHUNK
        self._acc = torch.zeros((e_, d_))                       # owner sums of one update, grown on demand
        self._rowbuf = torch.zeros((c, 2 * d_), dtype=torch.int32)
        self._m, self._v, self._den = (torch.zeros((c, d_)) for _ in range(3))
        self._bf = torch.zeros((c, d_), dtype=torch.bfloat16)
        self._g16 = torch.zeros((4 * c, d_), dtype=torch.bfloat16)
        self._g32 = torch.zeros((4 * c, d_))
        # Two device leaves by batch parity, like 42's input buffer sets: the publish of batch j fills mem[j % 2],
        # whose previous reader (batch j-2) has completed. `mem` is the leaf of the latest gathered batch.
        self._mems = [torch.zeros((batch_size, seq_len, k_ * d_), dtype=torch.bfloat16, device=device,
                                  requires_grad=True) for _ in range(2)]
        self.mem = self._mems[0]
        self._cond = threading.Condition()
        self._jobs: queue.Queue = queue.Queue()
        self._pending: deque = deque()
        self._published, self._gathered, self._applied = 0, -1, -1
        self._final = False
        self._error = None
        self._stats = self._fresh_stats()
        torch.set_num_threads(max(torch.get_num_threads(), HOSTMEM_CPU_THREADS))
        self._thread = threading.Thread(target=self._run, name="hostmem-update", daemon=True)
        self._thread.start()
        print0(f"hostmem: {k_} heads x [{r_}, {d_}] ({k_ * r_ * d_:,} parameters), orders "
               f"{[len(h) for h in self.spec]}, lr {self.lr0:.6f} x lrm, {HOSTMEM_STALENESS} steps stale, "
               f"in {self.dir}")

    @staticmethod
    def _fresh_stats() -> dict:
        return {"jobs": 0, "aggregate": 0.0, "apply": 0.0, "busy_max": 0.0, "gathers": 0, "gather": 0.0,
                "wait": 0.0, "rows": 0}

    def _barrier(self) -> None:
        if self.world > 1:
            dist.barrier(group=self.group)

    # -- main thread ----------------------------------------------------------
    @torch.no_grad()
    def gather(self, cpu_inputs: torch.Tensor) -> torch.Tensor:
        """At the publish of batch j: its rows from the tables after update j-1-L, into device leaf mem[j % 2]."""
        j, lag = self._published, HOSTMEM_STALENESS + 1
        t0 = time.perf_counter()
        with self._cond:
            while self._applied < j - lag and self._error is None:
                self._cond.wait()
            if self._error is not None:
                raise RuntimeError("host-memory update thread failed") from self._error
            if self._applied != max(j - lag, -1):
                raise RuntimeError(f"host-memory order broken: batch {j} after update {self._applied}")
        t1 = time.perf_counter()
        keys = hostmem_rows(cpu_inputs, self.spec, self.prime, self.rows,
                            self.case_heads, _HOSTMEM_CASE_IDS).add_(self._head_offsets).view(-1)
        torch.index_select(self._shadow, 0, keys, out=self._host_rows)
        self.mem = self._mems[j % 2]
        self.mem.copy_(self._host_rows.view(self.mem.shape))
        self._pending.append(keys)
        with self._cond:
            self._gathered = j
            self._cond.notify_all()
        self._published += 1
        st = self._stats
        st["gathers"] += 1
        st["wait"] += t1 - t0
        st["gather"] += time.perf_counter() - t1
        return self.mem

    @torch.no_grad()
    def push(self, step: int, lrm: float) -> None:
        """After the boundary of `step`: mem[step % 2].grad into host shared memory, then queue update `step`."""
        if len(self._pending) != 2:
            raise RuntimeError("host-memory push needs the rows of batches step and step+1")
        target = self._grads[step % HOSTMEM_SLOTS, self.rank]
        leaf = self._mems[step % 2]   # batch `step`'s leaf (one micro-batch per update: batch j is step j)
        grad = leaf.grad
        if grad is None:
            target.zero_()
        else:
            target.copy_(grad.reshape(self.entries, self.dim))
        leaf.grad = None
        self._jobs.put((step, self._pending.popleft(), float(lrm)))

    def drain(self) -> None:
        """Apply every pushed update; every rank calls this after its last gather, before the checkpoint."""
        with self._cond:
            self._final = True     # no gather follows, so the last updates need not wait for one
            self._cond.notify_all()
        self._jobs.put(None)
        self._thread.join()
        if self._error is not None:
            raise RuntimeError("host-memory update thread failed") from self._error

    def report(self) -> str:
        """Mean per-update timings since the last report (rank 0 logs it)."""
        st = self._stats
        jobs, gathers = max(1, st["jobs"]), max(1, st["gathers"])
        line = (f"update {self._applied} | aggregate {1e3 * st['aggregate'] / jobs:.1f} ms | "
                f"apply {1e3 * st['apply'] / jobs:.1f} ms | busy max {1e3 * st['busy_max']:.1f} ms | "
                f"gather {1e3 * st['gather'] / gathers:.1f} ms | wait {1e3 * st['wait'] / gathers:.1f} ms | "
                f"rows/owner {st['rows'] // jobs}")
        self._stats = self._fresh_stats()
        return line

    @torch.no_grad()
    def export(self) -> dict:
        """bf16 tables under the scoring model's parameter names (rank 0, after drain)."""
        threads = torch.get_num_threads()
        torch.set_num_threads(max(threads, min(16, os.cpu_count() or 1)))
        try:
            return {f"hostmem.{k}.weight": self._shadow[k * self.rows:(k + 1) * self.rows].clone()
                    for k in range(self.heads)}
        finally:
            torch.set_num_threads(threads)

    def close(self) -> None:
        """Drop the shared-memory views; rank 0 removes the run's directory."""
        self._state = self._shadow = self._grads = self._offsets = self._keys = self._pos = None
        if self.rank == 0:
            self.remove_files()

    def remove_files(self) -> None:
        """Delete the run's shared-memory files (rank 0; idempotent; also at exit and on SIGTERM)."""
        if not self.dir.is_dir():
            return
        for item in self.dir.iterdir():
            item.unlink(missing_ok=True)
        self.dir.rmdir()

    # -- update thread ----------------------------------------------------------
    def _run(self) -> None:
        try:
            while True:
                job = self._jobs.get()
                if job is None:
                    return
                self._update(*job)
                with self._cond:
                    self._applied = job[0]
                    self._cond.notify_all()
        except BaseException as exc:  # surfaced to the main thread by gather() and drain()
            with self._cond:
                self._error = exc
                self._cond.notify_all()

    @torch.no_grad()
    def _update(self, step: int, keys: torch.Tensor, lrm: float) -> None:
        t0 = time.perf_counter()
        p, w_, r = step % HOSTMEM_SLOTS, self.world, self.rank
        r_, d_, e_ = self.rows, self.dim, self.entries
        # (1) This rank's entries, stably sorted by owner; its gradients already sit in grads[p, r].
        owner = (keys % r_) * w_ // r_
        order = torch.sort(owner.to(torch.uint8), stable=True).indices
        self._offsets[p, r, 0] = 0
        torch.cumsum(torch.bincount(owner, minlength=w_), 0, out=self._offsets[p, r, 1:])
        torch.index_select(keys, 0, order, out=self._keys[p, r])
        torch.add(order, r * e_, out=self._pos[p, r])
        self._barrier()                                                   # A: every slot p is written
        # (2) Owner aggregate: every contribution to the owned rows, in rank order and then token order.
        bounds = self._offsets[p, :, r:r + 2].tolist()
        keys_all = torch.cat([self._keys[p, q, lo:hi] for q, (lo, hi) in enumerate(bounds)])
        pos_all = torch.cat([self._pos[p, q, lo:hi] for q, (lo, hi) in enumerate(bounds)])
        uniq, inv, counts = torch.unique(keys_all, sorted=True, return_inverse=True, return_counts=True)
        perm = torch.sort(inv, stable=True).indices
        inv, pos = inv[perm], pos_all[perm]
        ends = torch.cumsum(counts, 0).tolist()
        n_keys, c = uniq.numel(), HOSTMEM_CHUNK
        if n_keys > self._acc.shape[0]:
            self._acc = torch.zeros((n_keys, d_))
        grads = self._grads[p].view(w_ * e_, d_)
        for u0 in range(0, n_keys, c):
            u1 = min(n_keys, u0 + c)
            e0, e1 = ends[u0 - 1] if u0 else 0, ends[u1 - 1]
            if e1 - e0 > self._g16.shape[0]:
                self._g16 = torch.zeros((e1 - e0, d_), dtype=torch.bfloat16)
                self._g32 = torch.zeros((e1 - e0, d_))
            g16, g32, acc = self._g16[:e1 - e0], self._g32[:e1 - e0], self._acc[u0:u1]
            torch.index_select(grads, 0, pos[e0:e1], out=g16)
            g32.copy_(g16)
            acc.zero_()
            acc.index_add_(0, inv[e0:e1] - u0, g32)
            acc.div_(w_)
        t1 = time.perf_counter()
        # (3) Every rank has gathered batch step+L: no remaining gather may see update `step`.
        with self._cond:
            while self._gathered < step + HOSTMEM_STALENESS and not self._final:
                self._cond.wait()
        self._barrier()                                                   # B
        t2 = time.perf_counter()
        # (4) Adam on the owned touched rows: fp32 math, fp32 master, bf16 moments; refresh the bf16 copy.
        self.updates += 1
        (beta1, beta2), t = HOSTMEM_BETAS, self.updates
        step_size, bias2_sqrt = self.lr0 * lrm / (1.0 - beta1 ** t), math.sqrt(1.0 - beta2 ** t)
        state = self._state
        for u0 in range(0, n_keys, c):
            u1 = min(n_keys, u0 + c)
            n = u1 - u0
            rows, g = uniq[u0:u1], self._acc[u0:u1]
            packed = self._rowbuf[:n]
            torch.index_select(state, 0, rows, out=packed)
            w = packed[:, :d_].view(torch.float32)
            moments = packed[:, d_:].view(torch.bfloat16)
            m, v, den = self._m[:n], self._v[:n], self._den[:n]
            m.copy_(moments[:, :d_])
            v.copy_(moments[:, d_:])
            m.lerp_(g, 1.0 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            moments[:, :d_].copy_(m)
            moments[:, d_:].copy_(v)
            torch.sqrt(v, out=den)
            den.div_(bias2_sqrt).add_(HOSTMEM_EPS)
            w.addcdiv_(m, den, value=-step_size)
            state.index_copy_(0, rows, packed)
            self._bf[:n].copy_(w)
            self._shadow.index_copy_(0, rows, self._bf[:n])
        # (5) Every owner is done: update `step` is globally complete.
        self._barrier()                                                   # C
        t3 = time.perf_counter()
        st = self._stats
        st["jobs"] += 1
        st["aggregate"] += t1 - t0
        st["apply"] += t3 - t2
        st["busy_max"] = max(st["busy_max"], (t1 - t0) + (t3 - t2))
        st["rows"] += n_keys


class _NormSmear(torch.autograd.Function):
    """smear(rms_norm(e)) over [N, D] rows of T-token sequences, as one NKI kernel pair."""

    @staticmethod
    def forward(ctx, e, gate, seq_len):
        out, rstd = norm_smear_fwd[2](e, gate, seq_len, return_x=False)
        ctx.save_for_backward(e, rstd, gate)
        ctx.seq_len = seq_len
        return out

    @staticmethod
    def backward(ctx, dout):
        e, rstd, gate = ctx.saved_tensors
        de, dgate = norm_smear_bwd[2](dout.contiguous(), e, rstd, gate, ctx.seq_len)
        return de, dgate, None


class Block(nn.Module):
    def __init__(self, config: GPTConfig, layer_idx: int):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(
        self, x: torch.Tensor, x0: torch.Tensor, scale: torch.Tensor,
        cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None,
    ):
        x = scale[0] * x + scale[1] * x0
        x = x + self.attn(norm(x), cos, sin, ve)
        x = x + self.mlp(norm(x))
        return x

    def forward_glue(
        self, x: torch.Tensor, x0: torch.Tensor, skip: torch.Tensor | None,
        scale: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None,
    ):
        """Same block as `forward` (with the U-skip add folded in) on the NKI glue kernels."""
        b, t, c = x.shape
        flat = (b * t, c)
        r, h = _MixNorm.apply(x.view(flat), x0.view(flat),
                              None if skip is None else skip.view(flat), scale)
        a = self.attn(h.view(b, t, c), cos, sin, ve)
        r2, h2 = _AddNorm.apply(r, a.view(flat))
        if self.mlp.use_fp8:
            return _Fp8Mlp.apply(h2, r2, self.mlp.c_fc.weight, self.mlp.c_proj.weight).view(b, t, c)
        if self.mlp.compiled_residual is not None:
            return self.mlp.compiled_residual(h2, r2).view(b, t, c)
        return (r2 + self.mlp(h2.view(b, t, c)).view(flat)).view(b, t, c)


class GPT(nn.Module):
    compiled_tail = None
    compiled_head = None
    use_nki_glue = False
    # FP8 weight copies are refreshed by the first training forward after each optimizer step only:
    # with gradient accumulation the later micro-steps reuse them (weights are unchanged until the step).
    fp8_stale = True

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.hostmem_keys = HostKeyMap() if config.hostmem_case_heads else None
        padded_vocab_size = ((config.vocab_size + 63) // 64) * 64
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab_size, config.n_embd),
            "h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        })
        self.bigram = (
            BigramHashEmbedding(config.bigram_vocab_size, config.bigram_dim, config.n_embd)
            if config.use_bigram_hash else None
        )
        self.smear = SmearGate(config.n_embd) if config.use_smear else None
        self.lm_head = Linear(config.n_embd, padded_vocab_size, bias=False)
        ve_dim = VALUE_EMBED_DIM or config.n_embd
        self.value_embeds = nn.ModuleList(
            [nn.Embedding(padded_vocab_size, ve_dim) for _ in range(config.value_embeds)])
        self.ve_proj = nn.ModuleList(
            [Linear(ve_dim, config.n_embd, bias=False) for _ in range(config.value_embeds)]
            if VALUE_EMBED_DIM else [])
        # Zero tables built without drawing from the RNG, so every other initial weight matches 31.
        self.ngram_embeds = nn.ModuleList(
            [nn.Embedding(padded_vocab_size, config.n_embd, _weight=torch.zeros(padded_vocab_size, config.n_embd))
             for _ in range(config.ngram_tables)])
        # Host-memory tables (40): bf16 scoring parameters, built without the RNG. In training (HOSTMEM_EXTERNAL)
        # they live in HostMemory and forward receives their gathered rows as `mem`.
        if config.hostmem_heads and config.hostmem_heads * config.hostmem_dim > config.n_embd:
            raise ValueError("host-memory heads must fit in n_embd")
        self.hostmem = nn.ModuleList(
            [HostEmbedding(config.hostmem_rows, config.hostmem_dim, _weight=torch.zeros(
                config.hostmem_rows, config.hostmem_dim, dtype=torch.bfloat16, device=_HOSTMEM_BUILD_DEVICE))
             for _ in range(config.hostmem_heads)] if not HOSTMEM_EXTERNAL else [])
        self.block_scales = nn.Parameter(torch.empty(config.n_layer, 2))
        self.needs_vocab_slice = padded_vocab_size != config.vocab_size
        cos, sin = self._precompute_rotary_embeddings(
            config.sequence_len, config.n_embd // config.n_head
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.blocks = list(self.transformer.h)

    @torch.no_grad()
    def init_weights(self) -> None:
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        for ve in self.value_embeds:
            torch.nn.init.normal_(ve.weight, mean=0.0, std=0.8)
        for ng in self.ngram_embeds:
            torch.nn.init.zeros_(ng.weight)
        for table in self.hostmem:
            torch.nn.init.zeros_(table.weight)
        for proj in self.ve_proj:
            torch.nn.init.orthogonal_(proj.weight, gain=1.0)
            proj.weight.mul_(math.sqrt(proj.weight.shape[0] / proj.weight.shape[1]))
        for block in self.transformer.h:
            if block.attn.ve_lambdas is not None:
                block.attn.ve_lambdas.fill_(0.5)
        s = math.sqrt(3.0) * self.config.n_embd**-0.5
        n = self.config.n_embd
        for block in self.transformer.h:
            qkv = block.attn.c_qkv.weight
            if self.config.use_ortho_init:
                # Orthogonalize each logical matrix independently even though QKV is fused.
                torch.nn.init.orthogonal_(qkv[0:n], gain=1.0)
                torch.nn.init.orthogonal_(qkv[n:2 * n], gain=1.0)
                torch.nn.init.orthogonal_(qkv[2 * n:3 * n], gain=1.0)
                torch.nn.init.orthogonal_(block.mlp.c_fc.weight, gain=1.0)
            else:
                torch.nn.init.uniform_(qkv[0:n], -s, s)
                torch.nn.init.uniform_(qkv[n:2 * n], -s, s)
                torch.nn.init.uniform_(qkv[2 * n:3 * n], -s, s)
                torch.nn.init.uniform_(block.mlp.c_fc.weight, -0.4 * s, 0.4 * s)
            # Preserve the control's zero-init residual branches.
            torch.nn.init.zeros_(block.attn.c_proj.weight)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)

        # Bigram table starts neutral, but its projection must be nonzero or the
        # zero table + zero projection pair would be gradient-dead.
        if self.bigram is not None:
            torch.nn.init.zeros_(self.bigram.embed.weight)
            if self.config.use_ortho_init:
                torch.nn.init.orthogonal_(self.bigram.proj.weight, gain=1.0)
                # Canonical Parameter Golf OrthoInit scales projection matrices by
                # 1/sqrt(2L). This projection injects an auxiliary residual feature, so
                # keep the same depth-aware damping rather than hitting the stream at
                # full orthogonal gain on step zero.
                self.bigram.proj.weight.mul_(1.0 / math.sqrt(2.0 * self.config.n_layer))
            else:
                torch.nn.init.uniform_(self.bigram.proj.weight, -s, s)
            self.bigram.scale.fill_(0.05)
        if self.smear is not None:
            self.smear.gate.zero_()

        self.block_scales[:, 0].fill_(1.0)
        self.block_scales[:, 1].fill_(0.05)
        cos, sin = self._precompute_rotary_embeddings(
            self.config.sequence_len, self.config.n_embd // self.config.n_head
        )
        self.cos.copy_(cos)
        self.sin.copy_(sin)

    def _precompute_rotary_embeddings(self, seq_len: int, head_dim: int, base: int = 100000):
        device = self.transformer.wte.weight.device
        freqs = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (freqs / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        table = torch.outer(t, inv_freq)
        cos_half = table.cos().to(COMPUTE_DTYPE)
        sin_half = table.sin().to(COMPUTE_DTYPE)
        cos = torch.cat((cos_half, cos_half), dim=-1)[None, :, None, :]
        sin = torch.cat((sin_half, -sin_half), dim=-1)[None, :, None, :]
        return cos, sin

    def setup_optimizer(self) -> "AnvilAdamW":
        matrix_specs = []
        for block in self.transformer.h:
            matrix_specs.append((block.attn.c_qkv.weight, 3))
            matrix_specs.append((block.attn.c_proj.weight, 1))
            matrix_specs.append((block.mlp.c_fc.weight, 1))
            matrix_specs.append((block.mlp.c_proj.weight, 1))
        if self.bigram is not None:
            matrix_specs.append((self.bigram.proj.weight, 1))
        for proj in self.ve_proj:
            matrix_specs.append((proj.weight, 1))

        by_unit: dict[tuple[int, int], list] = {}
        for param, split in matrix_specs:
            unit = (param.shape[0] // split, param.shape[1])
            by_unit.setdefault(unit, []).append((param, split))

        dmodel_lr_scale = (self.config.n_embd / 768) ** -0.5
        ve_params = [ve.weight for ve in self.value_embeds] + [ng.weight for ng in self.ngram_embeds]
        embed_params = list(self.transformer.wte.parameters()) + (ve_params if VALUE_EMBED_LR is None else [])
        ve_lambdas = [b.attn.ve_lambdas for b in self.transformer.h if b.attn.ve_lambdas is not None]
        aux_params: list[torch.Tensor] = []
        if self.bigram is not None:
            embed_params.append(self.bigram.embed.weight)
            aux_params.append(self.bigram.scale)
        if self.smear is not None:
            aux_params.append(self.smear.gate)

        param_groups = [
            dict(kind="adamw", params=embed_params,
                 lr=EMBEDDING_LR * dmodel_lr_scale, betas=(0.8, 0.995),
                 eps=1e-10, weight_decay=0.000299),
            dict(kind="adamw", params=list(self.lm_head.parameters()),
                 lr=UNEMBEDDING_LR * dmodel_lr_scale, betas=(0.8, 0.96),
                 eps=1e-10, weight_decay=0.00299),
            *([dict(kind="adamw", params=ve_params, lr=VALUE_EMBED_LR * dmodel_lr_scale, betas=(0.8, 0.995),
                    eps=1e-10, weight_decay=0.0)] if VALUE_EMBED_LR is not None and ve_params else []),
            dict(kind="adamw", params=[self.block_scales] + ve_lambdas,
                 lr=SCALAR_LR, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0),
            dict(kind="adamw", params=aux_params,
                 lr=AUX_SCALAR_LR, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        for unit in sorted(by_unit):
            entries = by_unit[unit]
            param_groups.append(dict(
                kind="anvil", params=[e[0] for e in entries],
                splits=[e[1] for e in entries], unit_shape=unit,
                lr=MATRIX_LR, momentum=0.95,
            ))
        for group in param_groups:
            group["initial_lr"] = group["lr"]
        packed = PACKED_COMM and _dp_world_rank()[0] > 1
        opt = (PackedAnvilAdamW if packed else AnvilAdamW)(param_groups)
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
        return opt

    def hostmem_lookup(self, idx: torch.Tensor) -> torch.Tensor:
        """[B, T, K*d] bf16 host-memory rows of idx through the scoring tables (rows hashed on the CPU)."""
        if len(self.hostmem) == 0:
            raise RuntimeError("the host-memory tables live in HostMemory during training; pass mem")
        c = self.config
        rows = hostmem_rows(idx, c.hostmem_spec, c.hostmem_prime, c.hostmem_rows,
                            c.hostmem_case_heads, None if self.hostmem_keys is None else self.hostmem_keys.ids)
        rows = rows.permute(2, 0, 1).contiguous()
        # The tables are host-resident (HostEmbedding): gather on the CPU, then move the small [B, T, K*d] result.
        return torch.cat([table(rows[k]) for k, table in enumerate(self.hostmem)], dim=-1).to(idx.device)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, mem: torch.Tensor | None = None):
        _b, t = idx.shape
        assert t <= self.config.sequence_len
        cos, sin = self.cos[:, :t], self.sin[:, :t]

        if targets is not None and self.use_nki_glue and idx.device.type == "neuron" and self.fp8_stale:
            refresh_fp8_preps(self.blocks)
            self.fp8_stale = False
        if (self.use_nki_glue and idx.device.type == "neuron" and self.bigram is None
                and self.smear is not None):
            b, t = idx.shape
            e = _EmbeddingNki.apply(idx, self.transformer.wte.weight)
            x = _NormSmear.apply(e.view(b * t, -1), self.smear.gate, t).view(b, t, -1)
        else:
            x = self.transformer.wte(idx).to(COMPUTE_DTYPE)
            if self.bigram is not None:
                x = x + self.bigram(idx).to(dtype=x.dtype)
            x = norm(x)
            if self.smear is not None:
                x = self.smear(x)
        x0 = x
        ves = None
        if len(self.value_embeds) > 0:
            if self.use_nki_glue and idx.device.type == "neuron":
                ves = [_EmbeddingNki.apply(idx, e.weight) for e in self.value_embeds]
            else:
                ves = [e(idx).to(COMPUTE_DTYPE) for e in self.value_embeds]
            if len(self.ve_proj) > 0:
                ves = [proj(v) for proj, v in zip(self.ve_proj, ves)]
        ng = None
        if len(self.ngram_embeds) > 0:
            rows = self.ngram_embeds[0].weight.shape[0]
            glue = self.use_nki_glue and idx.device.type == "neuron"
            if glue and _NGRAM_COMPACT and _NGRAM_COMPACT[0][2].shape == idx.shape:
                ids = [c[2] for c in _NGRAM_COMPACT]       # hashed on the loader thread (same values)
            else:
                ids = [ngram_ids(idx, i, rows) for i in range(len(self.ngram_embeds))]
            if glue:
                compact = [c[:2] for c in _NGRAM_COMPACT] if _NGRAM_COMPACT else [(None, None)] * len(ids)
                parts = [_HashEmbeddingNki.apply(j, e.weight, *c) for j, e, c in zip(ids, self.ngram_embeds, compact)]
            else:
                parts = [e(j).to(COMPUTE_DTYPE) for j, e in zip(ids, self.ngram_embeds)]
            ng = parts[0]
            for part in parts[1:]:
                ng = ng + part
        if self.config.hostmem_heads:
            # Host-memory rows (40): gathered by HostMemory in training, by the scoring tables otherwise.
            mem = (self.hostmem_lookup(idx) if mem is None else mem).to(COMPUTE_DTYPE)
            if mem.shape[-1] < self.config.n_embd:   # K*d < n_embd: zeros pad the remaining value dims
                mem = F.pad(mem, (0, self.config.n_embd - mem.shape[-1]))
            ng = mem if ng is None else ng + mem
        elif mem is not None:
            raise ValueError("mem was given to a model without host-memory heads")

        scales = self.block_scales.unbind(0)
        # Pair early block outputs with late block inputs, leaving at least one
        # intervening block. The final pair is block 0 -> block 6 at depth 7.
        skip_pairs = (len(self.blocks) - 1) // 2
        encoder_outputs: list[torch.Tensor] = []
        use_glue = self.use_nki_glue and x.device.type == "neuron"
        for layer_idx, (block, scale) in enumerate(zip(self.blocks, scales)):
            skip = encoder_outputs.pop() if layer_idx >= len(self.blocks) - skip_pairs else None
            vi = block.attn.ve_index
            ve = ves[vi] if ves is not None and vi is not None else None
            if ng is not None and ve is not None and layer_idx < self.config.value_embeds:
                ve = ve + ng
            if use_glue:
                x = block.forward_glue(x, x0, skip, scale, cos, sin, ve)
            else:
                if skip is not None:
                    x = x + skip
                x = block(x, x0, scale, cos, sin, ve)
            if layer_idx < skip_pairs:
                encoder_outputs.append(x)

        if targets is not None and self.use_nki_glue and x.device.type == "neuron" and HEAD_FUSED:
            return _HeadCE.apply(x, self.lm_head.weight, targets)
        if targets is not None and self.use_nki_glue and x.device.type == "neuron":
            logits = self.compiled_head(x, self.lm_head.weight)
            return _SoftcapCE.apply(logits.view(-1, logits.size(-1)),
                                    targets.reshape(-1).to(torch.int32))
        if targets is not None and self.compiled_tail is not None:
            return self.compiled_tail(x, self.lm_head.weight, targets)
        x = norm(x)
        logits = self.lm_head(x)
        if self.needs_vocab_slice:
            logits = logits[..., :self.config.vocab_size]
        logits = logits.float()
        logits = LOGIT_SOFTCAP * torch.tanh(logits / LOGIT_SOFTCAP)
        if targets is None:
            return logits
        return _loss_tail_eager(logits, targets)


def _loss_tail_eager(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1).long(),
        ignore_index=-1,
    )


def _loss_tail(x: torch.Tensor, head_weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Final norm, unembedding GEMM, logit softcap and cross-entropy as one unit.

    Identical arithmetic to the eager path above, written as a single function so the
    Neuron backend can fuse it. The fp32 logits are `batch x seq x 32768` -- 4 GiB at
    the current training shape -- and are pure intermediate: fusing the GEMM with its epilogue
    means they never have to be materialized. Worth -2.3% of the step over compiling
    the softcap and cross-entropy alone.
    """
    logits = F.linear(norm(x), head_weight.to(x.dtype))
    logits = LOGIT_SOFTCAP * torch.tanh(logits / LOGIT_SOFTCAP)
    flat = logits.reshape(-1, logits.size(-1))
    return F.nll_loss(
        F.log_softmax(flat, dim=-1),
        targets.reshape(-1).long(),
        ignore_index=-1,
    )


def install_compiled_islands(model: GPT) -> None:
    """Hand the three largest compilable subgraphs to the Neuron backend.

    Whole-model `torch.compile` is impossible on this SDK -- `neuronx-cc` fails with
    `[NCC_IMGN901] MacroGeneration assertion error: Expected Store as root!` -- and so
    does a whole `Block`. Measured on four ranks, what decides it is the **residual
    add**: `x + attn(norm(x))` ICEs, `attn(norm(x))` compiles. Each block's attention
    submodule (`F.scaled_dot_product_attention` included) and MLP submodule are
    therefore the widest islands available, and pulling even the pre-norm in with them
    measured *slower*, twice (0.1720 -> 0.1752 at six layers, 0.2105 -> 0.2147 at
    eight). Four-rank medians, same instrument that predicted 9450 steps against 9353
    actual:

        all eager               0.2037
        + MLP islands           0.1928
        + attention islands     0.1873
        + compiled loss tail    0.1720   (-15.6%)

    Same pattern as the Muon dense core: compile the subgraphs that pay for it and
    leave everything else eager.
    """
    for block in model.blocks:
        # The whole attention island is not installed: it is 9x slower than eager
        # off its tuned shape on the current Neuron SDK.
        block.mlp.compiled_forward = torch.compile(
            block.mlp.train_forward, backend="neuron", dynamic=False)
        block.mlp.compiled_residual = torch.compile(
            block.mlp.train_residual, backend="neuron", dynamic=False)
        # Compile the pre-sdpa preamble only. sdpa stays eager: the whole-attention island
        # is 9x slower than eager off its tuned 512/4-head shape, but sdpa itself already
        # lowers to a good flash kernel, so the boundary that pays is before it.
        block.attn.compiled_preamble = torch.compile(
            block.attn.eager_preamble, backend="neuron", dynamic=False)
    # `_loss_tail` omits the padded-vocab slice, which is a no-op for this tokenizer.
    # If a future tokenizer ever made it real, fall back rather than score wrong logits.
    if not model.needs_vocab_slice:
        model.compiled_tail = torch.compile(_loss_tail, backend="neuron", dynamic=False)
    # The NKI glue path is training-only, like the islands; scoring stays eager.
    model.use_nki_glue = _NKI_AVAILABLE
    for block in model.blocks:
        block.attn.use_nki_merge = _NKI_AVAILABLE
        block.attn.compiled_qkv = torch.compile(_qkv_gemm, backend="neuron", dynamic=False)
        # Contiguous 2-D RoPE tables built once, not two eager copies per layer per step.
        block.attn.rope_tables = (model.cos[0, :, 0, :].contiguous(), model.sin[0, :, 0, :].contiguous())
        block.attn.compiled_proj = torch.compile(_qkv_gemm, backend="neuron", dynamic=False)
    model.compiled_head = torch.compile(_head_gemm, backend="neuron", dynamic=False)
    global _COMPILED_EMB8_SCALE
    _COMPILED_EMB8_SCALE = torch.compile(_emb8_scale, backend="neuron", dynamic=False)
    if _NKI_AVAILABLE and MLP_FP8:
        global _COMPILED_FP8_PREP, _COMPILED_FP8_BWD
        _COMPILED_FP8_PREP = torch.compile(_fp8_mlp_prep, backend="neuron", dynamic=False)
        if QKV_FP8:
            global _COMPILED_FP8_PREP_ALL
            _COMPILED_FP8_PREP_ALL = torch.compile(_fp8_prep_all, backend="neuron", dynamic=False)
        _COMPILED_FP8_BWD = torch.compile(_fp8_mlp_bwd, backend="neuron", dynamic=False)
        for block in model.blocks:
            block.mlp.use_fp8 = True
    if _NKI_AVAILABLE and QKV_FP8:
        global _COMPILED_LIN8_PREP, _COMPILED_LIN8_BWD
        _COMPILED_LIN8_PREP = torch.compile(_fp8_lin_prep, backend="neuron", dynamic=False)
        _COMPILED_LIN8_BWD = torch.compile(_fp8_lin_bwd, backend="neuron", dynamic=False)
        global _COMPILED_VEQKV_WGRAD
        _COMPILED_VEQKV_WGRAD = torch.compile(_ve_qkv_wgrad, backend="neuron", dynamic=False)
        for block in model.blocks:
            block.attn.use_fp8_qkv = True


def remove_compiled_islands(model: GPT) -> None:
    """Put the eager path back before anything reads logits out of the model.

    Scoring calls `model(x)` with no targets, at batch sizes 1 and 2 rather than the
    training shape, so leaving the islands installed would trace fresh inference-only
    graphs inside `EVAL_TIMEOUT_SECONDS`. Nothing on the scored forward path should
    depend on the compiler
    `load_for_eval` builds a fresh model and never installs
    them at all.
    """
    for block in model.blocks:
        block.attn.compiled_preamble = None
        block.mlp.compiled_forward = None
        block.mlp.compiled_residual = None
        block.mlp.use_fp8 = False
    _FP8_PREP_CACHE.clear()
    model.compiled_tail = None
    model.use_nki_glue = False
    for block in model.blocks:
        block.attn.use_nki_merge = False
        block.attn.compiled_proj = None
        block.attn.use_fp8_qkv = False
        block.attn.rope_tables = None


def build_config(depth: int = DEPTH, n_embd: int = N_EMBD) -> GPTConfig:
    assert n_embd % HEAD_DIM == 0, (n_embd, HEAD_DIM)
    return GPTConfig(
        sequence_len=SEQ_LEN,
        vocab_size=TOKENIZER_VOCAB_SIZE,
        n_layer=depth,
        n_head=n_embd // HEAD_DIM,
        n_embd=n_embd,
        use_bigram_hash=USE_BIGRAM_HASH,
        bigram_vocab_size=BIGRAM_VOCAB_SIZE,
        bigram_dim=BIGRAM_DIM,
        xsa_last_n=XSA_LAST_N,
        use_smear=USE_SMEAR,
        value_embeds=VALUE_EMBEDS,
        ngram_tables=NGRAM_TABLES,
        hostmem_heads=len(HOSTMEM_HEADS),
        hostmem_rows=HOSTMEM_ROWS if HOSTMEM_HEADS else 0,
        hostmem_dim=HOSTMEM_DIM if HOSTMEM_HEADS else 0,
        hostmem_prime=HOSTMEM_PRIME if HOSTMEM_HEADS else 0,
        hostmem_spec=tuple(tuple(int(c) for c in head) for head in HOSTMEM_HEADS),
        hostmem_case_heads=HOSTMEM_CASE_HEADS,
        use_ortho_init=USE_ORTHO_INIT,
    )


# -----------------------------------------------------------------------------
# Optimizer

POLAR_EXPRESS_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


ANVIL_MAPS = [
    (3.923798038567, -6.095026865488, 3.905234618423),
    (3.278126713798, -3.328923386476, 0.989127286973),
    (3.505298394150, -5.137358782410, 1.968325560615),
    (2.815058591845, -3.685181239622, 1.417196497642),
    (2.245503932403, -2.443826979899, 0.963091710461),
    (2.256537145403, -2.166840097229, 0.929501253245),
]
ANVIL_FROBENIUS_MARGIN = 1.05
ANVIL_FROBENIUS_EPS = 1e-6
ANVIL_FAST_BETA = 0.85
ANVIL_SLOW_BETA = 0.98
ANVIL_FAST_WEIGHT = 0.4385
ANVIL_ENGAGE_STEP = 514
ANVIL_BETA_MIN = 0.85
ANVIL_BETA_MAX = 0.93
ANVIL_BETA_WARMUP = 240
ANVIL_BETA_COOLDOWN = 50


@torch.no_grad()
def _anvil_tensor_core(g, w, velocity, second, lr, rails):
    """Update a rank's packed matrices with twin rails and the six-map Anvil cascade.

    FP32 masters replace upstream's equivalent split bf16/uint16 representation.
    ``rails`` holds Nesterov lookahead, fast EMA beta and fast blend weight. All
    schedule values enter as runtime tensors, avoiding scalar-specialized recompiles.
    Weight decay retains the control's coefficient, with the Anvil slow-rail gate.
    """
    velocity[0].lerp_(g, 1.0 - rails[1])
    velocity[1].lerp_(g, 1.0 - ANVIL_SLOW_BETA)
    blend = rails[2] * velocity[0] + (1.0 - rails[2]) * velocity[1]
    mixed = g.lerp(blend, rails[0])
    x = mixed.bfloat16()
    tall = x.shape[-2] > x.shape[-1]
    gram = x.mT @ x if tall else x @ x.mT
    trace = gram.diagonal(dim1=-2, dim2=-1).float().sum(-1)[..., None, None]
    divisor = trace.clamp_min(0.0).sqrt() * ANVIL_FROBENIUS_MARGIN + ANVIL_FROBENIUS_EPS
    x = (x.float() / divisor).bfloat16()
    gram = (gram.float() / divisor.square()).bfloat16()
    for index, (a, b, c) in enumerate(ANVIL_MAPS):
        if index > 0:
            gram = x.mT @ x if tall else x @ x.mT
        polynomial = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = (torch.baddbmm(x, x, polynomial, beta=a) if tall
             else torch.baddbmm(x, polynomial, x, beta=a))
    # Same equalizer axis and beta2=0.9 as upstream and the current control.
    red_dim = -1 if w.shape[-2] >= w.shape[-1] else -2
    power = x.float().square().mean(dim=red_dim, keepdim=True)
    lanes = x.size(red_dim)
    norm_before = (power.sum(dim=(-2, -1), keepdim=True) * lanes).sqrt()
    second.lerp_(power, 0.1)
    gain = second.clamp_min(1e-10).rsqrt()
    norm_after = ((power * lanes) * gain.square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    update = x * (gain * norm_before / norm_after.clamp_min(1e-10)).to(x.dtype)
    effective_lr = lr * max(1.0, w.shape[-2] / w.shape[-1]) ** 0.5
    aligned = (velocity[1] * w) >= 0
    w.sub_(effective_lr * update.float() + effective_lr * WEIGHT_DECAY * w * aligned)
    return w


_COMPILED_ANVIL_TENSOR_CORE = None


@torch.no_grad()
def _small_adamw_core(p, grad, exp_avg, exp_avg_sq, scalars, one_minus_beta1: float,
                      one_minus_beta2: float, eps: float):
    """Eager AdamW for one small parameter
    `scalars` = [decay, lr / bias1, 1 / bias2].

    The schedule values are a runtime fp32 tensor, never Python constants, so a changing
    LR or bias correction cannot trigger the recompiles that sank compiled-scalar-adamw.
    """
    p.mul_(scalars[0])
    exp_avg.lerp_(grad, one_minus_beta1)
    exp_avg_sq.lerp_(grad.square(), one_minus_beta2)
    p.sub_(scalars[1] * exp_avg / ((exp_avg_sq * scalars[2]).sqrt() + eps))


_COMPILED_SMALL_ADAMW = None


def _small_adamw_multi(ps, grads, exp_avgs, exp_avg_sqs, scalars, one_minus_beta1: float,
                       one_minus_beta2: float, eps: float):
    """`_small_adamw_core` over a list of tensors in one graph (identical per-element math)."""
    for p, g, a, b in zip(ps, grads, exp_avgs, exp_avg_sqs):
        _small_adamw_core(p, g, a, b, scalars, one_minus_beta1, one_minus_beta2, eps)


_COMPILED_SMALL_ADAMW_MULTI = None


def _compiled_small_adamw_multi():
    global _COMPILED_SMALL_ADAMW_MULTI
    if _COMPILED_SMALL_ADAMW_MULTI is None:
        _COMPILED_SMALL_ADAMW_MULTI = torch.compile(_small_adamw_multi, backend="neuron", dynamic=False)
    return _COMPILED_SMALL_ADAMW_MULTI


def _compiled_small_adamw():
    global _COMPILED_SMALL_ADAMW
    if _COMPILED_SMALL_ADAMW is None:
        _COMPILED_SMALL_ADAMW = torch.compile(_small_adamw_core, backend="neuron", dynamic=False)
    return _COMPILED_SMALL_ADAMW


def _compiled_anvil_tensor_core():
    """Lazily create the Neuron graph
    Dynamo specializes separately per static shape."""
    global _COMPILED_ANVIL_TENSOR_CORE
    if _COMPILED_ANVIL_TENSOR_CORE is None:
        _COMPILED_ANVIL_TENSOR_CORE = torch.compile(
            _anvil_tensor_core,
            backend="neuron",
            dynamic=False,
        )
    return _COMPILED_ANVIL_TENSOR_CORE


class AnvilAdamW(torch.optim.Optimizer):
    """AdamW for embeddings/head/scalars, packed Muon for same-shaped matrices.

    Per-group state is cached in the group dict on first use so the step path does
    no dict-of-dict lookups, no `unbind` re-derivation and no list rebuilding
    the
    device operations it issues are the same ones, in the same order.
    """

    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        self._adamw_groups = [g for g in self.param_groups if g["kind"] == "adamw"]
        self._anvil_groups = [g for g in self.param_groups if g["kind"] == "anvil"]
        if len(self._adamw_groups) + len(self._anvil_groups) != len(self.param_groups):
            raise ValueError("param groups must be 'adamw' or 'anvil'")
        # step() must issue groups in construction order, as the device queue and the
        # collectives before it are ordered; keep the original sequence.
        self._ordered = [(g["kind"] == "anvil", g) for g in self.param_groups]

    @torch.no_grad()
    def prepare_packed_grads(self) -> None:
        """Allocate each Muon group's packed gradient buffer (filled by the gradient sync)."""
        for group in self._anvil_groups:
            if not group["params"]:
                continue
            state = self._anvil_state(group)
            if "grads_packed" not in state:
                state["grads_packed"] = torch.zeros_like(state["params_packed"])
            for param in state["params"]:
                param.grad = None      # packed by the gradient sync, never aliased (see zero_grad)
        self._packed = True

    def zero_grad(self, set_to_none: bool = True) -> None:
        if not getattr(self, "_packed", False):
            return super().zero_grad(set_to_none=set_to_none)
        for group in self._adamw_groups:
            for p in group["params"]:
                p.grad = None
        for group in self._anvil_groups:
            state = group.get("_state")
            if state is not None and "grads_packed" in state:
                # `.grad = None`, not views into `grads_packed`: with a live `.grad` autograd
                # zero-fills 377 MB and then adds each new gradient in place (36 extra
                # launches). The sync packs the fresh gradients with one `cat` instead.
                for param in state["params"]:
                    param.grad = None

    def set_schedule(self, lrm: float, momentum: float) -> None:
        for group in self.param_groups:
            group["lr"] = group["initial_lr"] * lrm
        for group in self._anvil_groups:
            group["momentum"] = momentum

    @torch.no_grad()
    def _adamw_state(self, group):
        state = group.get("_state")
        if state is None:
            entries = []
            for p in group["params"]:
                entries.append((p, torch.zeros_like(p), torch.zeros_like(p)))
            beta1, beta2 = group["betas"]
            state = group["_state"] = {
                "entries": entries, "beta1": beta1, "beta2": beta2,
                "one_minus_beta1": 1 - beta1, "one_minus_beta2": 1 - beta2,
                "eps": group["eps"], "weight_decay": group["weight_decay"], "step": 0,
            }
            p0 = group["params"][0] if group["params"] else None
            # The NKI AdamW pays off only on the two large tables; tiny scalar groups
            # stay eager. Off-device it is unavailable and everything stays eager.
            if (p0 is not None and _NKI_AVAILABLE and p0.device.type == "neuron"
                    and all(p.numel() >= (1 << 20) and p.numel() % 128 == 0
                            and p.dtype == torch.float32 for p in group["params"])):
                scalars = torch.zeros((3, 128, 1), dtype=torch.float32, device=p0.device)
                state.update(nki=True, scalars=scalars,
                             scalars_host=torch.zeros((3, 128, 1), dtype=torch.float32),
                             step_size=scalars[0], inv_bc2_sqrt=scalars[1], wd_factor=scalars[2])
            elif p0 is not None and p0.device.type == "neuron":
                # The scalar groups (block_scales, SmearGate): ~13 eager launches per
                # parameter cost 1.3-1.5 ms per group for 14 and 1024 values.
                state.update(small=True,
                             small_scalars=torch.zeros(3, dtype=torch.float32, device=p0.device),
                             small_scalars_host=torch.zeros(3, dtype=torch.float32))
        return state

    @torch.no_grad()
    def _adamw_step(self, group):
        state = self._adamw_state(group)
        state["step"] += 1
        lr = group["lr"]
        decay = 1 - lr * state["weight_decay"]
        eps = state["eps"]
        one_minus_beta1 = state["one_minus_beta1"]
        one_minus_beta2 = state["one_minus_beta2"]
        bias1 = 1 - state["beta1"] ** state["step"]
        bias2 = 1 - state["beta2"] ** state["step"]
        if state.get("nki"):
            # Schedule scalars are device tensors, so a changing LR is a runtime input,
            # not a new compiled kernel. The kernel returns new tensors: copy the
            # parameter back in place and adopt the new moment buffers.
            # Written from the host, never with `fill_`: eager ops bake scalar values into
            # compiled kernels, and bias correction changes every step, so `fill_` would
            # compile a new kernel on every step (measured: 451 -> 2019 ms).
            host = state["scalars_host"]
            host[0].fill_(lr / bias1)
            host[1].fill_(1.0 / math.sqrt(bias2))
            host[2].fill_(decay)
            state["scalars"].copy_(host)
            entries = []
            for p, exp_avg, exp_avg_sq in state["entries"]:
                if p.grad is None:
                    entries.append((p, exp_avg, exp_avg_sq))
                    continue
                res = adamw_kernel[2](
                    p.view(-1), p.grad.view(-1), exp_avg.view(-1), exp_avg_sq.view(-1), None,
                    state["step_size"], state["inv_bc2_sqrt"], state["wd_factor"],
                    p.numel(), state["beta1"], state["beta2"], eps)
                p.data = res[0].view_as(p)   # adopt, like the moments: no 200 MB copy-back
                entries.append((p, res[1].view_as(p), res[2].view_as(p)))
            state["entries"] = entries
            return
        if state.get("small"):
            host = state["small_scalars_host"]
            host[0] = decay
            host[1] = lr / bias1
            host[2] = 1.0 / bias2
            state["small_scalars"].copy_(host)
            live = [e for e in state["entries"] if e[0].grad is not None]
            if live:
                # One compiled graph per group over all its tensors, not one launch per tensor.
                _compiled_small_adamw_multi()(
                    [p.detach() for p, _, _ in live], [p.grad for p, _, _ in live],
                    [a for _, a, _ in live], [b for _, _, b in live], state["small_scalars"],
                    one_minus_beta1, one_minus_beta2, eps)
            return
        for p, exp_avg, exp_avg_sq in state["entries"]:
            grad = p.grad
            if grad is None:
                continue
            p.mul_(decay)
            exp_avg.lerp_(grad, one_minus_beta1)
            exp_avg_sq.lerp_(grad.square(), one_minus_beta2)
            update = exp_avg / bias1 / ((exp_avg_sq / bias2).sqrt() + eps)
            p.add_(update, alpha=-lr)

    @torch.no_grad()
    def _anvil_state(self, group):
        state = group.get("_state")
        if state is not None:
            return state
        params = group["params"]
        splits = group["splits"]
        unit = tuple(group["unit_shape"])
        p0 = params[0]
        n = sum(splits)
        offsets, run = [], 0
        for split in splits:
            offsets.append(run)
            run += split

        # Data-parallel sharding of the orthogonalization.  Every rank holds the same
        # all-reduced gradients, so today every rank runs the identical Newton-Schulz
        # over every matrix -- three quarters of that work is redundant.  Own one
        # contiguous slice of the packed rows instead and `all_gather` the updated
        # master weights afterwards.  A packed row is an independently orthogonalized
        # matrix (that is what `splits` means), so a shard boundary may fall inside a
        # parameter without changing any update.
        world, rank = _dp_world_rank()
        # Round the row count up to a multiple of the world size so every rank owns an
        # equally sized slice, which is what `all_gather_into_tensor` requires.  The
        # pad rows stay zero for the life of the run: Newton-Schulz on a zero gradient
        # yields a zero update (the 1e-6 and clamp_min guards keep it finite), and no
        # `param_views` entry ever reads them.
        shard = (n + world - 1) // world
        n_pad = shard * world
        lo = rank * shard

        state_cols = (unit[0], 1) if unit[0] >= unit[1] else (1, unit[1])
        velocity = torch.zeros(2, shard, *unit, dtype=p0.dtype, device=p0.device)
        second = torch.zeros(shard, *state_cols, dtype=torch.float32, device=p0.device)
        # Zeros, not `empty`: the pad rows are never written and must not be garbage.
        shard_grads = torch.zeros(shard, *unit, dtype=p0.dtype, device=p0.device)
        stacked_params = torch.zeros(n_pad, *unit, dtype=p0.dtype, device=p0.device)
        # Per-parameter copy, not a foreach batch: the packed initialization is the
        # one place this optimizer has been observed to stall on Neuron.
        for param, split, off in zip(params, splits, offsets):
            stacked_params[off:off + split].copy_(param.reshape(split, *unit))
        # Re-point every parameter at its rows of the packed buffer, so the all_gather
        # below writes the model weights directly and the per-step `_foreach_copy_`
        # writeback (1.8 ms/step measured) disappears. Gradients are separate tensors
        # and are unaffected; checkpoints copy each view to the CPU on its own.
        for param, split, off in zip(params, splits, offsets):
            param.data = stacked_params[off:off + split].view_as(param)
        if world > 1:
            shard_params = stacked_params[lo:lo + shard].clone()
        else:
            # One rank owns everything; alias the packed buffer so the step needs no
            # gather and no copy at all.
            shard_params = stacked_params

        # Which slice of which parameter's gradient lands where in `shard_grads`.
        # Parameters with no overlap are absent, so this rank never touches them.
        plan = []
        for param, split, off in zip(params, splits, offsets):
            begin, end = max(off, lo), min(off + split, lo + shard)
            if begin < end:
                plan.append((param, split, begin - off, end - off, begin - lo, end - lo))

        state = group["_state"] = {
            "params": params,
            "splits": splits,
            "offsets": offsets,
            "unit": unit,
            "plan": plan,
            "grads": shard_grads,
            "params_packed": stacked_params,
            "shard_params": shard_params,
            # One writeback view per parameter, shaped like the parameter itself.
            "velocity": velocity,
            "second": second,
            "lr": torch.zeros((), dtype=torch.float32, device=p0.device),
            "momentum": torch.zeros((), dtype=torch.float32, device=p0.device),
            "sched_host": torch.zeros(2, dtype=torch.float32),
            "neuron": p0.device.type == "neuron",
            "world": world,
        }
        print0(
            f"anvil group {unit[0]}x{unit[1]}: {n} matrices -> {shard} per rank "
            f"({world} ranks, {n_pad - n} padded), {len(plan)} local grad copies"
        )
        return state

    @torch.no_grad()
    def _anvil_step(self, group):
        if not group["params"]:
            return
        state = self._anvil_state(group)
        unit = state["unit"]
        g = state["grads"]
        for param, split, src_lo, src_hi, dst_lo, dst_hi in ([] if "grads_packed" in state else state["plan"]):
            grad = param.grad
            if grad is None:
                g[dst_lo:dst_hi].zero_()
            else:
                g[dst_lo:dst_hi].copy_(grad.reshape(split, *unit)[src_lo:src_hi])
        # One shared H2D copy refreshes all four scalars, and only when they change.
        sched = self.__dict__.setdefault("_anvil_sched", {
            "values": torch.zeros(4, dtype=torch.float32, device=state["lr"].device),
            "host": torch.zeros(4, dtype=torch.float32), "last": None})
        step = self.__dict__.get("_anvil_step_index", 0)
        fast_beta = group["momentum"] if step < ANVIL_ENGAGE_STEP else ANVIL_FAST_BETA
        fast_weight = 1.0 if step < ANVIL_ENGAGE_STEP else ANVIL_FAST_WEIGHT
        key = (group["lr"], group["momentum"], fast_beta, fast_weight)
        if sched["last"] != key:
            for i, value in enumerate(key):
                sched["host"][i] = value
            sched["values"].copy_(sched["host"])
            sched["last"] = key
        core = _compiled_anvil_tensor_core() if state["neuron"] else _anvil_tensor_core
        core(g, state["shard_params"], state["velocity"], state["second"],
             sched["values"][0], sched["values"][1:])
        if state["world"] > 1:
            # Republish this rank's freshly updated rows; every other row arrives from
            # the rank that owns it.  `shard_params` and `params_packed[lo:lo+shard]`
            # hold the same bits afterwards, so the shard needs no copy back.
            # Async: `step` overlaps the gather with the remaining groups' updates.
            return dist.all_gather_into_tensor(state["params_packed"], state["shard_params"], async_op=True)
        return None

    @torch.no_grad()
    def step(self):
        # Muon groups first, each parameter all-gather left in flight, then the AdamW groups:
        # the gathers overlap the later Muon cores and all AdamW work (disjoint parameters,
        # so the result is unchanged). Every gather completes before `step` returns.
        pending = []
        for is_anvil, group in self._ordered:
            if is_anvil:
                handle = self._anvil_step(group)
                if handle is not None:
                    pending.append(handle)
        for is_anvil, group in self._ordered:
            if not is_anvil:
                self._adamw_step(group)
        for handle in pending:
            handle.wait()
        self._anvil_step_index = self.__dict__.get("_anvil_step_index", 0) + 1


@torch.no_grad()
def _anvil_owner_core(g, w, velocity, second, lr, rails):
    """Anvil update of this rank's owned chunk from a MUON_GRAD_DTYPE gradient; returns the chunk in COMM_DTYPE."""
    _anvil_tensor_core(g.float(), w, velocity, second, lr, rails)
    return w.reshape(-1).to(COMM_DTYPE)


def _pack_chunks(grads, pad, tail):
    """Flatten owner-ordered gradients into one MUON_GRAD_DTYPE reduce-scatter input."""
    parts = [g.reshape(-1).to(MUON_GRAD_DTYPE) for g in grads]
    if pad:
        parts.append(torch.zeros(pad, dtype=MUON_GRAD_DTYPE, device=grads[0].device))
    parts.append(torch.zeros(tail, dtype=MUON_GRAD_DTYPE, device=grads[0].device))
    return torch.cat(parts)


def _pack_tables(grads, world: int):
    """[V, D] table gradients -> rank-major [world, T, V/world, D] TABLE_GRAD_DTYPE input."""
    return torch.stack([g.reshape(world, -1, g.shape[-1]) for g in grads], dim=1).to(TABLE_GRAD_DTYPE).reshape(-1)


def _unpack_tables(gathered, world: int, count: int, rows: int, cols: int):
    """Rank-major gathered table shards -> ``count`` contiguous fp32 [rows, cols] tables."""
    view = gathered.view(world, count, rows // world, cols)
    return [view[:, i].reshape(rows, cols).float() for i in range(count)]


def _small_adamw_dev(ps, grads, exp_avgs, exp_avg_sqs, lrm, t, lr0: float, beta1: float,
                     beta2: float, eps: float, wd: float):
    """`_small_adamw_core` with lr and bias corrections derived on device from ``lrm`` and ``t``."""
    t.add_(1.0)
    lr = lrm * lr0
    bias1 = 1.0 - torch.pow(torch.full_like(t, beta1), t)
    bias2 = 1.0 - torch.pow(torch.full_like(t, beta2), t)
    for p, g, a, b in zip(ps, grads, exp_avgs, exp_avg_sqs):
        p.mul_(1.0 - lr * wd)
        a.lerp_(g, 1.0 - beta1)
        b.lerp_(g.square(), 1.0 - beta2)
        p.sub_((lr / bias1) * a / ((b / bias2).sqrt() + eps))


def _table_adamw(g, w, m, v, lrm, t, hparams):
    """AdamW on the owned table rows; bias correction is computed on device from ``t``.

    Same per-element update as the NKI AdamW kernel: m, v moments, then
    ``w * (1 - lr*wd) - (lr / bias1) * m / (sqrt(v) / sqrt(bias2) + eps)``.
    """
    t.add_(1.0)
    outs = []
    for i, (lr0, beta1, beta2, eps, wd) in enumerate(hparams):
        gi = g[i].float()
        lr = lrm * lr0
        m[i].mul_(beta1).add_(gi, alpha=1.0 - beta1)
        v[i].mul_(beta2).addcmul_(gi, gi, value=1.0 - beta2)
        bias1 = 1.0 - torch.pow(torch.full_like(t, beta1), t)
        bias2 = 1.0 - torch.pow(torch.full_like(t, beta2), t)
        denom = v[i].sqrt() * torch.rsqrt(bias2) + eps
        w[i].mul_(1.0 - lr * wd).sub_((lr / bias1) * m[i] / denom)
        outs.append(w[i].to(COMM_DTYPE))
    return torch.stack(outs).reshape(-1)


class PackedAnvilAdamW(torch.optim.Optimizer):
    """AnvilAdamW with owner-chunk Muon communication and ZeRO-1 vocab tables.

    Muon matrices (``anvil`` groups) are packed in groups of equal unit shape into
    owner chunks of ``chunk`` elements, one chunk per rank (ranks past the chunk
    count own nothing). Each owner keeps the fp32 master, rails and second moments
    of its chunk only. Gradients are reduce-scattered in MUON_GRAD_DTYPE and updated
    weights all-gathered in COMM_DTYPE; every rank's live weights are the COMM_DTYPE-rounded
    masters, which is what the bf16 forward reads anyway.

    The large AdamW tables (``adamw`` groups whose 2-D parameters have >= 1M
    elements and rows divisible by the world size) are row-sharded: rank r owns
    rows ``[r*V/W, (r+1)*V/W)``, matching LateGroupEMA's partition. Small AdamW
    parameters keep the replicated all-reduce and compiled small-AdamW path.
    """

    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        world, rank = _dp_world_rank()
        self.world, self.rank = world, rank
        self._anvil_groups = [g for g in self.param_groups if g["kind"] == "anvil"]
        self._adamw_groups = [g for g in self.param_groups if g["kind"] == "adamw"]
        self._setup_muon()
        self._setup_tables()
        self._small_groups = []
        for group in self._adamw_groups:
            small = [p for p in group["params"] if id(p) not in self._table_ids]
            if small:
                self._small_groups.append((group, small))
        self._small_state = {}
        self._step_index = 0
        self._sched_last = None
        device = next(p for g in self.param_groups for p in g["params"]).device
        self._lrm_dev = torch.ones((), dtype=torch.float32, device=device)
        self._lrm_host = torch.ones((), dtype=torch.float32)
        self._lrm_last = 1.0

    # -- Muon owner chunks -------------------------------------------------
    @torch.no_grad()
    def _setup_muon(self):
        world, rank = self.world, self.rank
        units = []        # (group, param, split, unit)
        for group in self._anvil_groups:
            unit = tuple(group["unit_shape"])
            for param, split in zip(group["params"], group["splits"]):
                units.append((group, param, split, unit))
        if not units:
            self._muon = None
            return
        largest = max(p.numel() for _, p, _, _ in units)
        by_unit: dict = {}
        for group, param, split, unit in units:
            by_unit.setdefault(unit, []).append((group, param, split))
        # Smallest whole multiple of the largest matrix whose owner chunks fit on the ranks
        # (27-depth24-fast's plan; 19 blocks x 1536 is the deepest width-1536 model that fits one per rank).
        for multiple in range(1, MUON_CHUNK_MAX_MULTIPLE + 1):
            chunk = largest * multiple
            chunks = []       # (unit, [(group, param, split)], trailing pad units)
            for unit in sorted(by_unit, key=lambda u: (-u[0] * u[1], u)):
                per = unit[0] * unit[1]
                if chunk % per:
                    raise ValueError(f"unit {unit} does not tile chunk {chunk}")
                cur, used = [], 0
                # Largest first, so whole-chunk matrices never strand a partial chunk.
                for group, param, split in sorted(by_unit[unit], key=lambda e: -e[1].numel()):
                    if used + param.numel() > chunk:
                        chunks.append((unit, cur, (chunk - used) // per))
                        cur, used = [], 0
                    cur.append((group, param, split))
                    used += param.numel()
                if cur:
                    chunks.append((unit, cur, (chunk - used) // per))
            if len(chunks) <= world:
                break
        n = len(chunks)
        if n > world:
            raise ValueError(f"{n} Muon chunks exceed {world} ranks")
        if any(pad for _, _, pad in chunks[:-1]):
            raise ValueError("only the last Muon chunk may be padded")
        p0 = units[0][1]
        # Re-point every matrix at its slot of one live buffer, in owner order.
        live = torch.zeros(n * chunk, dtype=p0.dtype, device=p0.device)
        order = []
        for index, (unit, members, pad) in enumerate(chunks):
            offset = index * chunk
            for _, param, _ in members:
                live[offset:offset + param.numel()].copy_(param.reshape(-1))
                param.data = live[offset:offset + param.numel()].view_as(param)
                order.append(param)
                offset += param.numel()
        own = chunks[rank] if rank < n else None
        # Persistent reduce-scatter input with every matrix gradient as a view at its live-buffer offset
        # (the layout `_pack_chunks` builds). Allocated once, before device memory fragments: at device
        # batch 16 a fresh 1.81 GB pack failed with 17.3 GB free in the runtime (42 capture-06). Autograd
        # accumulates into the views in place, and the sync reduce-scatters the buffer without a copy.
        grads_buf = torch.zeros(world * chunk, dtype=MUON_GRAD_DTYPE, device=p0.device)
        views = []
        for index, (unit, members, pad) in enumerate(chunks):
            offset = index * chunk
            for _, param, _ in members:
                views.append((param, grads_buf[offset:offset + param.numel()].view_as(param)))
                offset += param.numel()
        state = {"chunk": chunk, "count": n, "live": live, "order": order,
                 "grads_buf": grads_buf, "grad_views": views,
                 "tail_pad": chunks[-1][2] * chunks[-1][0][0] * chunks[-1][0][1],
                 "grad": torch.zeros(chunk, dtype=MUON_GRAD_DTYPE, device=p0.device),
                 # The weight all-gather lands in the gradient buffer, dead between the reduce-scatter
                 # and the next zero_grad (bf16 view of the fp32 storage): 0.9 GB less resident at 1536.
                 "gathered": grads_buf.view(COMM_DTYPE)[: world * chunk],
                 "idle_out": torch.zeros(chunk, dtype=COMM_DTYPE, device=p0.device),
                 "lr": torch.zeros(4, dtype=torch.float32, device=p0.device),
                 "lr_host": torch.zeros(4, dtype=torch.float32),
                 "neuron": p0.device.type == "neuron"}
        if own is not None:
            unit, members, pad = own
            k = chunk // (unit[0] * unit[1])
            master = live[rank * chunk:(rank + 1) * chunk].clone().view(k, *unit)
            state_cols = (unit[0], 1) if unit[0] >= unit[1] else (1, unit[1])
            group = members[0][0]
            state.update(own_unit=unit, own_k=k, master=master, group=group,
                         velocity=torch.zeros(2, k, *unit, dtype=p0.dtype, device=p0.device),
                         second=torch.zeros(k, *state_cols, dtype=torch.float32, device=p0.device))
        self._muon = state
        print0(f"packed muon: {len(order)} matrices in {n} chunks of {chunk} elements over {world} ranks; "
               f"units {[(c[0], len(c[1]), c[2]) for c in chunks]}")

    # -- ZeRO-1 tables -----------------------------------------------------
    @torch.no_grad()
    def _setup_tables(self):
        world, rank = self.world, self.rank
        tables, hparams = [], []
        for group in self._adamw_groups:
            for p in group["params"]:
                if p.ndim == 2 and p.numel() >= (1 << 20) and p.shape[0] % world == 0:
                    tables.append((group, p))
        self._table_ids = {id(p) for _, p in tables}
        if not tables:
            self._tables = None
            return
        shape = tuple(tables[0][1].shape)
        if any(tuple(p.shape) != shape for _, p in tables):
            raise ValueError("ZeRO tables must share one shape")
        rows = shape[0] // world
        p0 = tables[0][1]
        masters = torch.stack([p.detach()[rank * rows:(rank + 1) * rows] for _, p in tables]).clone()
        self._tables = {
            "params": [p for _, p in tables], "groups": [g for g, _ in tables],
            "shape": shape, "rows": rows, "master": masters,
            "m": torch.zeros_like(masters), "v": torch.zeros_like(masters),
            "t": torch.zeros((), dtype=torch.float32, device=p0.device),
            "grad": torch.zeros(len(tables) * rows * shape[1], dtype=TABLE_GRAD_DTYPE, device=p0.device),
            "gathered": self._table_gather_buffer(world * len(tables) * rows * shape[1], p0),
            "lrm": torch.ones((), dtype=torch.float32, device=p0.device),
            "lrm_host": torch.ones((), dtype=torch.float32), "lrm_last": 1.0,
            "neuron": p0.device.type == "neuron",
        }
        for g, _ in tables:
            hparams.append((float(g["initial_lr"]) if "initial_lr" in g else float(g["lr"]),
                            float(g["betas"][0]), float(g["betas"][1]), float(g["eps"]),
                            float(g["weight_decay"])))
        self._tables["hparams"] = tuple(hparams)
        print0(f"zero tables: {len(tables)} x {shape} -> {rows} rows per rank")

    def _table_gather_buffer(self, numel: int, p0):
        """Table all-gather output: the spare half of the Muon gradient buffer's bf16 view when it fits
        (dead between the reduce-scatter and the next zero_grad), else a buffer of its own."""
        mu = self._muon
        if mu is not None and "grads_buf" in mu and MUON_GRAD_DTYPE == torch.float32 and COMM_DTYPE == torch.bfloat16:
            spare = mu["grads_buf"].view(COMM_DTYPE)[self.world * mu["chunk"]:]
            if spare.numel() >= numel:
                return spare[:numel]
        return torch.zeros(numel, dtype=COMM_DTYPE, device=p0.device)

    def table_master(self, param):
        """fp32 master rows owned by this rank for a ZeRO table, else None."""
        if self._tables is None:
            return None
        for i, p in enumerate(self._tables["params"]):
            if p is param:
                return self._tables["master"][i]
        return None

    # -- schedule / grads ----------------------------------------------------
    def prepare_packed_grads(self) -> None:
        return None

    def zero_grad(self, set_to_none: bool = True) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                p.grad = None
        mu = self._muon
        if mu is not None:
            mu["grads_buf"].zero_()
            for param, view in mu["grad_views"]:
                param.grad = view

    def set_schedule(self, lrm: float, momentum: float) -> None:
        for group in self.param_groups:
            group["lr"] = group["initial_lr"] * lrm
        for group in self._anvil_groups:
            group["momentum"] = momentum
        self._lrm = lrm

    @torch.no_grad()
    def sync_gradients(self) -> None:
        """Pack and reduce-scatter Muon and table gradients; all-reduce the small ones."""
        world = self.world
        avg = dist.ReduceOp.AVG
        tab = self._tables
        if tab is not None:
            # A [V, D] table gradient in its natural layout is already rank-major ([world, V/world, D]),
            # so each table reduce-scatters in place into its slot of this rank's [T, V/world, D] shard:
            # the same shard as the packed [world, T, V/world, D] input, without the T x V x D fp32
            # pack (1.41 GB at width 1536). Each gradient is freed as soon as it is reduced.
            shards = tab["grad"].view(len(tab["params"]), -1)
            for i, p in enumerate(tab["params"]):
                g = p.grad if p.grad is not None else torch.zeros_like(p)
                dist.reduce_scatter_tensor(shards[i], g.reshape(-1).to(TABLE_GRAD_DTYPE), op=avg)
                p.grad = None
        mu = self._muon
        if mu is not None:
            for param, view in mu["grad_views"]:
                if param.grad is not view:
                    raise RuntimeError("Muon gradient left its packed view; zero_grad must run before backward")
            dist.reduce_scatter_tensor(mu["grad"], mu["grads_buf"], op=avg)
        owners = [p for _, small in self._small_groups for p in small if p.grad is not None]
        if owners:
            flat = torch.cat([p.grad.reshape(-1) for p in owners])
            dist.all_reduce(flat, op=avg)
            off = 0
            for p in owners:
                p.grad = flat[off:off + p.numel()].view_as(p)
                off += p.numel()

    # -- step ----------------------------------------------------------------
    @torch.no_grad()
    def _small_step(self, group, params, lrm):
        """Replicated AdamW for the small groups; no per-step host-to-device scalar copy."""
        key = id(group)
        st = self._small_state.get(key)
        p0 = params[0]
        if st is None:
            beta1, beta2 = group["betas"]
            st = self._small_state[key] = {
                "exp_avg": [torch.zeros_like(p) for p in params],
                "exp_avg_sq": [torch.zeros_like(p) for p in params],
                "t": torch.zeros((), dtype=torch.float32, device=p0.device),
                "hp": (float(group["initial_lr"]), float(beta1), float(beta2),
                       float(group["eps"]), float(group["weight_decay"])),
            }
        if any(p.grad is None for p in params):
            raise RuntimeError("small AdamW group expects every gradient each step")
        fn = (_compiled(f"small_adamw_{len(params)}_{key}", _small_adamw_dev)
              if p0.device.type == "neuron" else _small_adamw_dev)
        fn([p.detach() for p in params], [p.grad for p in params], st["exp_avg"], st["exp_avg_sq"],
           lrm, st["t"], *st["hp"])

    @torch.no_grad()
    def step(self):
        world = self.world
        pending = []
        mu = self._muon
        if mu is not None:
            step = self._step_index
            group = self._anvil_groups[0]
            fast_beta = group["momentum"] if step < ANVIL_ENGAGE_STEP else ANVIL_FAST_BETA
            fast_weight = 1.0 if step < ANVIL_ENGAGE_STEP else ANVIL_FAST_WEIGHT
            key = (group["lr"], group["momentum"], fast_beta, fast_weight)
            if self._sched_last != key:
                for i, value in enumerate(key):
                    mu["lr_host"][i] = value
                mu["lr"].copy_(mu["lr_host"])
                self._sched_last = key
            if "master" in mu:
                core = _compiled("anvil_owner", _anvil_owner_core) if mu["neuron"] else _anvil_owner_core
                out = core(mu["grad"].view(mu["own_k"], *mu["own_unit"]), mu["master"],
                           mu["velocity"], mu["second"], mu["lr"][0], mu["lr"][1:])
            else:
                out = mu["idle_out"]
            pending.append(("muon", dist.all_gather_into_tensor(mu["gathered"], out, async_op=True)))
        tab = self._tables
        lrm = getattr(self, "_lrm", 1.0)
        if lrm != self._lrm_last:
            # Changes only during warmup and at cooldown grid steps.
            self._lrm_host.fill_(lrm)
            self._lrm_dev.copy_(self._lrm_host)
            self._lrm_last = lrm
        if tab is not None:
            rows, cols = tab["rows"], tab["shape"][1]
            fn = _compiled("table_adamw", _table_adamw) if tab["neuron"] else _table_adamw
            out = fn(tab["grad"].view(len(tab["params"]), rows, cols), tab["master"], tab["m"], tab["v"],
                     self._lrm_dev, tab["t"], tab["hparams"])
            pending.append(("tables", dist.all_gather_into_tensor(tab["gathered"], out, async_op=True)))
        for group, params in self._small_groups:
            self._small_step(group, params, self._lrm_dev)
        for kind, handle in pending:
            handle.wait()
            if kind == "muon":
                mu["live"].copy_(mu["gathered"][:mu["count"] * mu["chunk"]])
            else:
                rows_all, cols = tab["shape"]
                unpack = _compiled("unpack_tables", _unpack_tables) if tab["neuron"] else _unpack_tables
                new = unpack(tab["gathered"], world, len(tab["params"]), rows_all, cols)
                for p, value in zip(tab["params"], new):
                    p.data = value
        self._step_index += 1

    @torch.no_grad()
    def publish_masters(self, skip=()):
        """All-gather exact fp32 masters into live parameters (once, before checkpointing)."""
        world = self.world
        mu = self._muon
        if mu is not None:
            src = mu["master"].reshape(-1) if "master" in mu else torch.zeros(
                mu["chunk"], dtype=mu["live"].dtype, device=mu["live"].device)
            full = torch.empty(world * mu["chunk"], dtype=mu["live"].dtype, device=mu["live"].device)
            dist.all_gather_into_tensor(full, src)
            mu["live"].copy_(full[:mu["count"] * mu["chunk"]])
        tab = self._tables
        if tab is not None:
            for i, p in enumerate(tab["params"]):
                if any(p is q for q in skip):
                    continue
                full = torch.empty(tab["shape"], dtype=p.dtype, device=p.device)
                dist.all_gather_into_tensor(full, tab["master"][i].contiguous())
                p.data = full


_COMPILED_FNS: dict = {}


def _compiled(name, fn):
    """One lazily compiled Neuron graph per helper (Dynamo specializes per static shape)."""
    if name not in _COMPILED_FNS:
        _COMPILED_FNS[name] = torch.compile(fn, backend="neuron", dynamic=False)
    return _COMPILED_FNS[name]


def _dp_world_rank() -> tuple[int, int]:
    """Data-parallel size and this rank's index, or (1, 0) outside a process group."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size(), dist.get_rank()
    return 1, 0


def make_gradient_sync(model: nn.Module, optimizer=None):
    """Bind the all-reduce list once
    the collectives themselves are unchanged."""
    if not (dist.is_available() and dist.is_initialized()):
        return lambda: None
    params = list(model.parameters())
    if isinstance(optimizer, PackedAnvilAdamW):
        return optimizer.sync_gradients
    avg = dist.ReduceOp.AVG
    all_reduce = dist.all_reduce
    if GRAD_RS and optimizer is not None and dist.get_world_size() > 1:
        optimizer.prepare_packed_grads()
        anvil_ids = {id(p) for g in optimizer._anvil_groups for p in g["params"]}
        rest = [p for p in params if id(p) not in anvil_ids]
        states = [g["_state"] for g in optimizer._anvil_groups if g["params"]]

        # Tiny parameters (block scales, VE lambdas, smear gate) share ONE all-reduce:
        # four separate launches measured 0.88 ms, almost all fixed per-collective cost.
        big = [p for p in rest if p.numel() > 65536]
        small = [p for p in rest if p.numel() <= 65536]

        def sync_gradients_rs() -> None:
            for p in big:
                if p.grad is not None:
                    all_reduce(p.grad, op=avg)
            owners = [p for p in small if p.grad is not None]
            if owners:
                flat = torch.cat([p.grad.reshape(-1) for p in owners])
                all_reduce(flat, op=avg)
                off = 0
                for p in owners:                  # views of the reduced buffer: no copy-back
                    p.grad = flat[off:off + p.numel()].view_as(p)
                    off += p.numel()
            for st in states:
                gp = st["grads_packed"]
                parts = [(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(split, *st["unit"])
                         for p, split in zip(st["params"], st["splits"])]
                n = sum(st["splits"])
                torch.cat(parts, out=gp[:n])      # pad rows gp[n:] stay zero from allocation
                dist.reduce_scatter_tensor(st["grads"], gp, op=avg)

        return sync_gradients_rs

    def sync_gradients() -> None:
        for p in params:
            if p.grad is not None:
                all_reduce(p.grad, op=avg)

    return sync_gradients


# -----------------------------------------------------------------------------
# Checkpoint / scoring hook

@torch.no_grad()
def restore_group_norms(parameters, shards, rank, world_size, lives=None):
    """Rescale owned blended shards using one global reduction of squared norms.

    Args:
        parameters: Named replicated matrices, evenly row-partitioned by rank.
        shards: Owned blended shards already cast to the stored parameter dtype.
        rank: Owner rank.
        world_size: Number of row partitions and distributed ranks.

    Returns:
        Rescaled contiguous owned shards, without mutating live parameters.
    """
    if world_size > 1 and (not dist.is_initialized()
                          or dist.get_world_size() != world_size
                          or dist.get_rank() != rank):
        raise RuntimeError('Norm restoration partition does not match process group')
    parameters = list(parameters)
    if not parameters:
        return {}
    sums = []
    for name, parameter in parameters:
        if parameter.ndim != 2 or parameter.shape[0] % world_size:
            raise ValueError(f'{name}: expected evenly row-partitioned matrix')
        rows = parameter.shape[0] // world_size
        live = parameter.narrow(0, rank * rows, rows)
        if lives is not None and lives.get(name) is not None:
            live = lives[name]
        blended = shards[name]
        if blended.shape != live.shape or blended.dtype != live.dtype:
            raise ValueError(f'{name}: blended shard shape/dtype does not match')
        sums.append(torch.stack([live.float().square().sum(),
                                 blended.float().square().sum()]))
    energies = torch.stack(sums)
    if world_size > 1:
        dist.all_reduce(energies, op=dist.ReduceOp.SUM)
    norms = energies.sqrt()
    # Match upstream's zero-current-norm rule: leave a zero blend unchanged.
    ratios = torch.where(norms[:, 1] > 0, norms[:, 0] / norms[:, 1],
                         torch.ones_like(norms[:, 1]))
    return {name: (shards[name].float() * ratios[index]).to(parameter.dtype).contiguous()
            for index, (name, parameter) in enumerate(parameters)}


class LateGroupEMA:
    """Average owned row shards and assemble a final blended checkpoint.

    Args:
        parameters: Named, replicated, contiguous two-dimensional parameters.
        rank: Owner rank for an equal row partition.
        world_size: Number of equal row partitions.
        start_fraction: Charged-budget fraction at which averaging starts.
        half_life_fraction: EMA half-life as a fraction of the charged budget.
        period: Optimizer updates between EMA samples.
        blend: Fraction of the EMA in the final checkpoint weights.
    """

    def __init__(self, parameters, rank, world_size, start_fraction=0.9,
                 half_life_fraction=0.05, period=10, blend=0.65, masters=None):   # 59: 46 used 0.02 (54 tied 33)
        if not (0 <= rank < world_size and 0 <= start_fraction < 1
                and half_life_fraction > 0 and period >= 1 and 0 <= blend <= 1):
            raise ValueError('Invalid EMA partition or schedule')
        self.rank, self.world_size = rank, world_size
        self.start_fraction, self.half_life_fraction = start_fraction, half_life_fraction
        self.period, self.blend = period, blend
        self.parameters = list(parameters)
        # Exact fp32 owned rows when the optimizer keeps ZeRO masters (live rows are rounded).
        self.masters = dict(masters or {})
        self.averages = {}
        for name, parameter in self.parameters:
            if parameter.ndim != 2 or parameter.shape[0] % world_size or not parameter.is_contiguous():
                raise ValueError(f'{name}: EMA requires contiguous2D and evenly divisible rows')
            if name in self.averages:
                raise ValueError(f'Duplicate EMA parameter {name}')
            self.averages[name] = torch.empty_like(self.shard(parameter), dtype=torch.float32)
        # A mutable scalar avoids compiling a distinct EMA graph per wall-time rate.
        self.rate_host = torch.zeros((), dtype=torch.float32)
        self.rate = self.rate_host.to(self.parameters[0][1].device) if self.parameters else self.rate_host
        self.last_progress = None
        self.last_step = None
        self.samples = 0

    def shard(self, parameter):
        """Return the live row shard owned by this rank."""
        rows = parameter.shape[0] // self.world_size
        return parameter.narrow(0, self.rank * rows, rows)

    def source(self, name, parameter):
        """Owned rows to average: the exact master when one exists, else the live shard."""
        master = self.masters.get(name)
        return master if master is not None else self.shard(parameter)

    @torch.no_grad()
    def prime(self):
        """Exercise averaging and gather shapes at the first real optimizer step.

        Live weights are reassembled from exact copies, preserving their values.
        The caller must synchronize before recording that optimizer boundary.
        This work belongs to the existing five-step startup allowance.
        """
        if self.samples:
            raise RuntimeError('Cannot prime after averaging starts')
        self.rate.zero_()
        for name, parameter in self.parameters:
            source = self.source(name, parameter).float()
            self.averages[name].copy_(source)
            self.averages[name].lerp_(source, self.rate)
        self.samples = 1
        self.finalize()
        self.samples = 0

    @torch.no_grad()
    def update(self, step, progress, force=False):
        """Sample post-update weights at agreed charged progress.

        Forced terminal sampling includes the final optimizer iterate. No averaging
        operation writes live parameters or optimizer state before finalization.
        """
        if not math.isfinite(progress) or progress < 0:
            raise ValueError('EMA progress must be finite and nonnegative')
        if self.last_progress is not None and progress < self.last_progress:
            raise ValueError('EMA progress moved backwards')
        if progress < self.start_fraction or step == self.last_step:
            return
        if self.last_step is not None and not force and step - self.last_step < self.period:
            return
        rate = None if self.last_progress is None else -math.expm1(
            -math.log(2) * (progress - self.last_progress) / self.half_life_fraction)
        if rate is not None:
            self.rate_host.fill_(rate)
            self.rate.copy_(self.rate_host)
        for name, parameter in self.parameters:
            source = self.source(name, parameter).float()
            if rate is None:
                self.averages[name].copy_(source)
            else:
                self.averages[name].lerp_(source, self.rate)
        self.last_step, self.last_progress = step, progress
        self.samples += 1

    @torch.no_grad()
    def blended_shards(self):
        """Return final blends without changing live model parameters."""
        if self.samples == 0:
            raise RuntimeError('No tail EMA samples; refuse an unaveraged result')
        return {name: torch.lerp(self.source(name, parameter).float(), self.averages[name], self.blend)
                .to(parameter.dtype).contiguous() for name, parameter in self.parameters}

    @torch.no_grad()
    def finalize(self):
        """Blend selected groups and replicate them once, inside the training clock."""
        if self.world_size > 1:
            if not dist.is_initialized() or dist.get_world_size() != self.world_size or dist.get_rank() != self.rank:
                raise RuntimeError('EMA distributed partition does not match the process group')
        shards = self.blended_shards()
        lives = {name: self.source(name, parameter) for name, parameter in self.parameters}
        shards = restore_group_norms(
            self.parameters, shards, self.rank, self.world_size, lives)
        for name, parameter in self.parameters:
            if self.world_size == 1:
                parameter.copy_(shards[name])
            else:
                dist.all_gather_into_tensor(parameter, shards[name])


def save_checkpoint(path: Path, model: GPT, meta: dict, extra_state: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if extra_state:
        # Host-memory tables (40): parameters of the scoring model that training keeps outside the GPT.
        model_state.update(extra_state)
    torch.save({
        "model_state": model_state,
        "model_config": asdict(model.config),
        "meta": meta,
    }, path)


def load_for_eval(checkpoint_path: str, device: torch.device) -> nn.Module:
    global COMPUTE_DTYPE, _HOSTMEM_BUILD_DEVICE
    COMPUTE_DTYPE = EVAL_COMPUTE_DTYPE
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    config = GPTConfig(**payload["model_config"])
    if not config.hostmem_heads:
        model = GPT(config)
        model.init_weights()
        model.load_state_dict(payload["model_state"], strict=True)
    else:
        # 68.7 GB of host-memory tables: build them on "meta" and adopt the memory-mapped checkpoint tensors,
        # so the scoring ranks share the file's page cache instead of each holding private copies. They stay on
        # the host (HostEmbedding ignores model.to(device)).
        _HOSTMEM_BUILD_DEVICE = "meta"
        try:
            model = GPT(config)
        finally:
            _HOSTMEM_BUILD_DEVICE = "cpu"
        model.init_weights()
        own = model.state_dict()
        state = {k: v.to(own[k].dtype) if k in own else v for k, v in payload["model_state"].items()}
        model.load_state_dict(state, strict=True, assign=True)
    model.to(device)
    model.eval()
    return model


# -----------------------------------------------------------------------------
# Schedules

def lr_multiplier(step: int, progress: float = 0.0) -> float:
    """Warmup, then constant, then a 1 - sqrt(t) cooldown over the budget's final tail.

    `progress` is charged training time as a fraction of the budget, agreed across ranks.
    """
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    if progress <= 1.0 - COOLDOWN_FRACTION:
        return 1.0
    t = min(1.0, (progress - (1.0 - COOLDOWN_FRACTION)) / COOLDOWN_FRACTION)
    # Quantize the anneal shape, not the product, so the grid still spans exactly
    # [COOLDOWN_FLOOR, 1.0] and the floor stays reachable.
    shape = round((1.0 - math.sqrt(t)) * COOLDOWN_LEVELS) / COOLDOWN_LEVELS
    return COOLDOWN_FLOOR + (1.0 - COOLDOWN_FLOOR) * shape


def anvil_momentum(step: int, progress: float = 0.0) -> float:
    """Upstream rail warmup, with its final-50-update tail adapted to a timed run."""
    fraction = min(step / ANVIL_BETA_WARMUP, 1.0)
    if step >= ANVIL_BETA_WARMUP and progress > 0.0:
        estimated_remaining = step * (1.0 - progress) / progress
        fraction = min(estimated_remaining / ANVIL_BETA_COOLDOWN, 1.0)
    return ANVIL_BETA_MIN + (ANVIL_BETA_MAX - ANVIL_BETA_MIN) * fraction


# -----------------------------------------------------------------------------
# Training

# 62 (the collaborator’s order, 2026-10-15): deterministic document selection on the text itself. A four-hour run reads
# ~19B of the ~300B training tokens, so selection drops nothing the run could otherwise reach. Rule, applied
# per rank to the fixed `prepare` document stream before tokenization (prepare.py, tokenizer, shards unchanged):
#   - documents under SELECT_MIN_WORDS whitespace words are skipped;
#   - documents under SELECT_HALF_BELOW words are kept when the first BLAKE2b byte of their UTF-8 text is < 128
#     (a fixed half, independent of order, rank and run);
#   - textbook-style documents (first line starts like a chapter/lesson/course unit/introduction) are emitted a
#     second time SELECT_EDU_DELAY tokenizer batches later.
# On 4,096 sampled documents the length rule keeps 76.5 % of documents and 94.2 % of tokens; textbook-style
# documents are 1.3 % of documents (1.8 % of tokens) before the repeat.
SELECT_MIN_WORDS = 100
SELECT_HALF_BELOW = 250
SELECT_EDU_REPEAT = True
SELECT_EDU_DELAY = 50
_EDU_START = re.compile(r"^(chapter\s+\d|lesson\s+\d|unit\s+\d|course unit|module\s+\d|introduction\s*:)", re.I)


def _select_documents(docs):
    """(kept documents, textbook-style documents among them) under the fixed text rule above."""
    kept, edu = [], []
    for doc in docs:
        words = len(doc.split())
        if words < SELECT_MIN_WORDS:
            continue
        if words < SELECT_HALF_BELOW and hashlib.blake2b(doc.encode("utf-8"), digest_size=1).digest()[0] >= 128:
            continue
        kept.append(doc)
        if SELECT_EDU_REPEAT and _EDU_START.match(doc.lstrip()):
            edu.append(doc)
    return kept, edu


def _stream_rows(tokenizer, batch_size, seq_len, tokenizer_threads, tokenizer_batch_size):
    """CPU side of the contiguous-stream packer: yields (inputs, targets, epoch) int32 CPU batches.

    Documents, their per-rank row-group sharding, their order, the tokenizer and the BOS
    prepending all come from the fixed `prepare` reader; only the packing of the resulting
    token stream is done here. Tokens are concatenated end to end and sliced into rows of
    `seq_len + 1`, advancing by `seq_len` so that consecutive rows overlap by the one token
    that keeps input/target alignment contiguous. Nothing is truncated or discarded,
    including across an epoch boundary.
    """
    _ddp, rank, _local_rank, world_size = get_dist_info()
    batches = _document_batches("train", rank, world_size, tokenizer_batch_size)
    bos = tokenizer.get_bos_token_id()
    row_capacity = seq_len + 1
    epoch = 0
    stream: list[int] = []
    repeats: deque = deque()   # (release batch index, textbook-style documents) for the delayed second pass
    batch_index = 0
    while True:
        row_buffer = torch.empty((batch_size, row_capacity), dtype=torch.long)
        for row_idx in range(batch_size):
            while len(stream) < row_capacity:
                docs, epoch = next(batches)
                docs, edu = _select_documents(docs)
                batch_index += 1
                if edu:
                    repeats.append((batch_index + SELECT_EDU_DELAY, edu))
                while repeats and repeats[0][0] <= batch_index:
                    docs = docs + repeats.popleft()[1]
                if not docs:
                    continue
                for tokens in tokenizer.encode(docs, prepend=bos, num_threads=tokenizer_threads):
                    stream.extend(tokens)
            row_buffer[row_idx] = torch.tensor(stream[:row_capacity], dtype=torch.long)
            del stream[:seq_len]
        inputs = row_buffer[:, :-1].to(dtype=torch.int32).contiguous()
        yield (inputs, row_buffer[:, 1:].to(dtype=torch.int32).contiguous(), epoch,
               (_compact_ids(inputs), _ngram_compact_ids(inputs)))


def _compact_ids(inputs: torch.Tensor):
    """(inverse int32 [N], ids int32 [EMB_COMPACT_VOCAB]) mapping tokens onto a compact vocabulary.

    ids lists the batch's unique token ids, padded with ids that do not occur (their compact
    rows stay zero), so scattering the compact rows back writes every occurring row exactly
    once. None when compaction is off or the batch has more unique ids than compact rows.
    """
    if EMB_COMPACT_VOCAB <= 0:
        return None
    uniq, inv = torch.unique(inputs.reshape(-1), return_inverse=True)
    if uniq.numel() > EMB_COMPACT_VOCAB:
        return None
    free = torch.ones(TOKENIZER_VOCAB_SIZE, dtype=torch.bool)
    free[uniq.long()] = False
    pad = free.nonzero().reshape(-1)[:EMB_COMPACT_VOCAB - uniq.numel()].to(torch.int32)
    return inv.to(torch.int32).contiguous(), torch.cat((uniq.to(torch.int32), pad)).contiguous()


def _ngram_compact_ids(inputs: torch.Tensor):
    """Per hashed n-gram table: (inverse int32 [N], ids int32 [N]) onto a compact vocabulary of N = B*T rows.

    Same construction as `_compact_ids`: the batch's unique hashed ids (computed with the forward's
    `ngram_ids`), padded with ids that do not occur. N rows always suffice, so this never falls back.
    """
    if not (NGRAM_COMPACT and NGRAM_TABLES):
        return None
    n = inputs.numel()
    out = []
    for table in range(NGRAM_TABLES):
        full = ngram_ids(inputs, table, TOKENIZER_VOCAB_SIZE)
        hashed = full.reshape(-1)
        uniq, inv = torch.unique(hashed, return_inverse=True)
        free = torch.ones(TOKENIZER_VOCAB_SIZE, dtype=torch.bool)
        free[uniq.long()] = False
        pad = free.nonzero().reshape(-1)[:n - uniq.numel()].to(torch.int32)
        # The hashed ids themselves ride along, so the training forward skips the ~8 eager device
        # ops of `ngram_ids` (same int32 values; scoring still hashes on the device).
        out.append((inv.to(torch.int32).contiguous(), torch.cat((uniq.to(torch.int32), pad)).contiguous(),
                    full.to(torch.int32).contiguous()))
    return out


def make_stream_dataloader(tokenizer, batch_size, seq_len, device, tokenizer_threads=4,
                           tokenizer_batch_size=128, prefetch=LOADER_PREFETCH, hostmem=None):
    """Contiguous-stream packed training batches, produced ahead by a background thread.

    The fixed best-fit packer in `prepare.make_dataloader` drops the tail of any document
    that does not fit the remaining slot (30.1% of tokenized text at this shape), so the
    stream packer in `_stream_rows` is used instead. Parquet row-group reads, `to_pylist`
    and tokenization happen in a daemon thread `prefetch` batches ahead, so a rank that
    has to read a new row group no longer delays every rank's next collective. Batch
    order and contents are unchanged; only the host-to-device copy stays in this thread.
    """
    assert batch_size > 0 and seq_len > 1
    dev = torch.device(device)
    # Two alternating sets of device buffers. Copying the next batch into the buffers that the
    # still-queued forward/backward reads makes the copy wait for that work to finish (41's
    # profile: the host blocked ~240 ms per micro-step and the device idled while it caught up).
    # Batch i fills set i % 2, whose previous reader (batch i - 2) has completed.
    # int32 targets: the NKI cross-entropy consumes int32, and an int64 -> int32 cast on
    # device is a per-step host sync point (-0.5% of the step, bit-identical loss).
    n = batch_size * seq_len
    sets = [(torch.empty((batch_size, seq_len), dtype=torch.int32, device=dev),
             torch.empty((batch_size, seq_len), dtype=torch.int32, device=dev),
             (torch.empty(n, dtype=torch.int32, device=dev),
              torch.empty(EMB_COMPACT_VOCAB or 1, dtype=torch.int32, device=dev)),
             [(torch.empty(n, dtype=torch.int32, device=dev), torch.empty(n, dtype=torch.int32, device=dev),
               torch.empty((batch_size, seq_len), dtype=torch.int32, device=dev))
              for _ in range(NGRAM_TABLES if NGRAM_COMPACT else 0)])
            for _ in range(2)]
    rows = _stream_rows(tokenizer, batch_size, seq_len, tokenizer_threads, tokenizer_batch_size)
    published = [0]

    def publish(item):
        global _EMB_COMPACT, _NGRAM_COMPACT
        cpu_inputs, cpu_targets, epoch, (ids, ngram) = item
        inputs, targets, compact, ngram_bufs = sets[published[0] % 2]
        published[0] += 1
        # Host-memory rows of this batch (44), gathered on the CPU into its parity's leaf before the copies below
        # drain the device.
        mem = hostmem.gather(cpu_inputs) if hostmem is not None else None
        inputs.copy_(cpu_inputs)
        targets.copy_(cpu_targets)
        if ids is not None:
            compact[0].copy_(ids[0])
            compact[1].copy_(ids[1])
        if ngram is not None:
            for dev_bufs, cpu_bufs in zip(ngram_bufs, ngram):
                for d, c in zip(dev_bufs, cpu_bufs):
                    d.copy_(c)
        # Read by the next training forward (the batch these buffers now hold). The training loop
        # prefetches a whole update's batches, so it re-selects each batch's ids with `use_batch`.
        _EMB_COMPACT = compact if ids is not None else None
        _NGRAM_COMPACT = ngram_bufs if ngram is not None else None
        return inputs, targets, {"epoch": epoch, "compact": _EMB_COMPACT, "ngram": _NGRAM_COMPACT, "mem": mem}

    if prefetch <= 0:
        for item in rows:
            yield publish(item)
    ready: queue.Queue = queue.Queue(maxsize=prefetch)

    def produce():
        try:
            for item in rows:
                ready.put(item)
        except BaseException as exc:  # surfaced to the training thread below
            ready.put(exc)

    threading.Thread(target=produce, name="stream-loader", daemon=True).start()
    while True:
        item = ready.get()
        if isinstance(item, BaseException):
            raise RuntimeError("background data loader failed") from item
        yield publish(item)


_EMB_COMPACT = None
_NGRAM_COMPACT = None


def use_batch(state: dict) -> None:
    """Point the compact-embedding paths at this batch's ids before its forward."""
    global _EMB_COMPACT, _NGRAM_COMPACT
    _EMB_COMPACT = state["compact"]
    _NGRAM_COMPACT = state["ngram"]


def resolve_batch(world_size: int, device_batch_size: int, global_batch_tokens: int) -> tuple[int, int]:
    """Validate uniform rank batches and return micro tokens and accumulation steps."""
    if min(world_size, device_batch_size, global_batch_tokens) <= 0:
        raise ValueError("World size, device batch and global token batch must be positive")
    micro_tokens = device_batch_size * SEQ_LEN * world_size
    if global_batch_tokens % micro_tokens:
        raise ValueError(f"Global batch {global_batch_tokens} must be a positive multiple of micro tokens {micro_tokens}")
    return micro_tokens, global_batch_tokens // micro_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 baseline")
    parser.add_argument("--device-batch-size", type=int, default=DEVICE_BATCH_SIZE)
    parser.add_argument("--global-batch-tokens", type=int, default=TOTAL_BATCH_SIZE)
    parser.add_argument("--expected-world-size", type=int, default=TARGET_WORLD_SIZE)
    parser.add_argument("--device-type", type=str, default="")
    parser.add_argument("--num-steps", type=int, default=int(os.environ.get("NEURON_COMPETITION_R2_NUM_STEPS", NUM_STEPS)))
    parser.add_argument("--max-train-seconds", type=int, default=int(os.environ.get("NEURON_COMPETITION_R2_MAX_TRAIN_SECONDS", MAX_TRAIN_SECONDS)))
    parser.add_argument("--out-dir", type=str, default=os.environ.get("NEURON_COMPETITION_R2_OUT_DIR", "out"))
    parser.add_argument("--eval-public", action=argparse.BooleanOptionalAction, default=os.environ.get("NEURON_COMPETITION_R2_EVAL_PUBLIC", "0") != "0")
    parser.add_argument("--eval-tokens", type=int, default=int(os.environ.get("NEURON_COMPETITION_R2_EVAL_TOKENS", str(4 * 524288))))
    parser.add_argument("--compile", action="store_true", default=os.environ.get("NEURON_COMPETITION_R2_COMPILE", "0") != "0",
                        help="torch.compile the whole model (Neuron backend)")
    parser.add_argument("--compile-only", action="store_true",
                        help="run one synthetic training step without reading training shards")
    args = parser.parse_args()

    # Reject an accidental partial-allocation launch before creating device state.
    _, _, _, configured_world = get_dist_info()
    if configured_world != args.expected_world_size or args.expected_world_size <= 0:
        raise ValueError(f"Expected {args.expected_world_size} ranks, configured {configured_world}")
    world_tokens_per_micro, grad_accum_steps = resolve_batch(
        configured_world, args.device_batch_size, args.global_batch_tokens)
    device_type = detect_device_type(args.device_type)
    _ddp, rank, _local_rank, world_size, device = init_runtime(device_type)
    global COMPUTE_DTYPE
    COMPUTE_DTYPE = compute_dtype_for(device)

    print0(f"device={device} dtype={COMPUTE_DTYPE} world_size={world_size}")
    print0(f"training target={args.num_steps} steps max_seconds={args.max_train_seconds} official_budget={TRAIN_TIME_BUDGET_SECONDS}s")

    tokenizer = ensure_tokenizer(build_if_missing=False)
    config = build_config()
    print0(f"model_config={asdict(config)}")
    global HOSTMEM_EXTERNAL
    HOSTMEM_EXTERNAL = config.hostmem_heads > 0   # the training GPT holds no host-memory tables
    model = GPT(config)
    model.init_weights()
    model.to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print0(f"num_params={num_params:,}")

    train_model = model
    if args.compile:
        train_model = torch.compile(model, backend="neuron" if device.type == "neuron" else "inductor",
                                    dynamic=False)
        print0("torch.compile enabled on the model")
    elif device.type == "neuron":
        install_compiled_islands(model)
        print0("compiled islands enabled: per-block attention, per-block MLP, loss tail")

    print0(f"micro_tokens={world_tokens_per_micro:,} grad_accum_steps={grad_accum_steps}")

    if args.compile_only:
        # Match the real loader's input/target dtypes and local optimizer-step
        # shape while avoiding any data-shard reads. This is the Phase 2
        # compile warmup entry point; it does not produce a submission checkpoint.
        local_step_batch_size = args.device_batch_size * grad_accum_steps
        synthetic_x = torch.zeros((local_step_batch_size, SEQ_LEN), dtype=torch.int32, device=device)
        synthetic_y = torch.zeros((local_step_batch_size, SEQ_LEN), dtype=torch.int32, device=device)
        optimizer = model.setup_optimizer()
        optimizer.zero_grad(set_to_none=True)
        for micro_step in range(grad_accum_steps):
            start = micro_step * args.device_batch_size
            end = start + args.device_batch_size
            mem = {} if not config.hostmem_heads else {"mem": torch.zeros(
                (end - start, SEQ_LEN, config.hostmem_heads * config.hostmem_dim), dtype=torch.bfloat16,
                device=device, requires_grad=True)}
            loss = train_model(synthetic_x[start:end], synthetic_y[start:end], **mem)
            (loss / grad_accum_steps).backward()
        sync_gradients = make_gradient_sync(model, optimizer)
        _FP8_PREP_CACHE.clear()      # as in the training loop, so the compile-only memory peak matches it
        model.fp8_stale = True
        sync_gradients()
        optimizer.step()
        synchronize(device)
        # Report only after the synthetic optimizer step and its device work have
        # completed; an empty/uninitialized compile probe must never look like a
        # completed step to the Phase 2 runner.
        record_step_boundary(0)
        print0("compile-only synthetic training step completed")
        cleanup_runtime()
        return

    hostmem = None
    if config.hostmem_heads:
        if grad_accum_steps != 1:
            raise ValueError("host memory needs one micro-batch per optimizer update")
        if args.eval_public:
            raise ValueError("score a host-memory checkpoint with prepare.py eval-public, not --eval-public")
        group = (dist.new_group(backend="gloo", timeout=timedelta(seconds=HOSTMEM_TIMEOUT_SECONDS))
                 if dist.is_available() and dist.is_initialized() else None)
        hostmem = HostMemory(config, args.device_batch_size, SEQ_LEN, device, group)
    reserve_seconds = CHECKPOINT_RESERVE_SECONDS + (HOSTMEM_RESERVE_SECONDS if hostmem is not None else 0.0)
    train_loader = make_stream_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, device, hostmem=hostmem)
    optimizer = model.setup_optimizer()
    sync_gradients = make_gradient_sync(model, optimizer)
    distributed = dist.is_available() and dist.is_initialized()
    ema_params = [
        ("transformer.wte.weight", model.transformer.wte.weight),
        ("lm_head.weight", model.lm_head.weight),
    ]
    packed = isinstance(optimizer, PackedAnvilAdamW)
    late_ema = LateGroupEMA(ema_params, rank, world_size, masters=(
        {name: optimizer.table_master(param) for name, param in ema_params} if packed else None))

    # Control channel: NaN flag, stop flag and charged progress, reduced with MAX so
    # every rank agrees. Host and device buffers are allocated once and read back in
    # a single device->host transfer per step instead of one per field.
    control_host = torch.zeros(3, dtype=torch.int32)
    control = control_host.to(device)

    loop_started = time.monotonic()
    budget_started = loop_started
    max_train_seconds = float(args.max_train_seconds)
    num_steps = args.num_steps

    smooth_loss = 0.0
    total_train_tokens = 0
    step = 0
    recent_step_times: deque[float] = deque(maxlen=20)
    synced_progress = 0.0
    startup_allowance_est = 0.0

    synchronize(device)
    while step < num_steps:
        t0 = time.monotonic()
        if step == 0:
            batches = [next(train_loader) for _ in range(grad_accum_steps)]
        optimizer.zero_grad(set_to_none=True)
        last_loss = None
        for x, y, loader_state in batches:
            use_batch(loader_state)
            loss = train_model(x, y) if hostmem is None else train_model(x, y, mem=loader_state["mem"])
            last_loss = loss.detach()
            (loss if grad_accum_steps == 1 else loss / grad_accum_steps).backward()

        # The FP8 weight copies are only read by the forward/backward: free them (~0.9 GB at width
        # 1536) before the gradient-sync buffers are allocated. The next forward rebuilds them.
        _FP8_PREP_CACHE.clear()
        model.fp8_stale = True
        sync_gradients()
        lrm = lr_multiplier(step, synced_progress)
        optimizer.set_schedule(lrm, anvil_momentum(step, synced_progress))
        optimizer.step()
        if step == 0:
            late_ema.prime()
        late_ema.update(step, synced_progress)
        model.fp8_stale = True
        # Next update's batches. A host-to-device copy drains the device queue, so it is issued here,
        # where the step synchronizes anyway, instead of inside the micro-step loop (41's profile: the
        # host stalled ~240 ms per micro-step and the device idled while it caught up). The copies
        # target the buffer sets this update has finished with. Same batches in the same order.
        batches = [next(train_loader) for _ in range(grad_accum_steps)]
        synchronize(device)
        record_step_boundary(step)
        if hostmem is not None:
            hostmem.push(step, lrm)
        dt = time.monotonic() - t0
        recent_step_times.append(dt)
        train_loss = float(last_loss.item())
        if step + 1 == TRAIN_STARTUP_STEPS_EXCLUDED:
            # The runner excludes launch through this boundary (capped), so restart
            # the budget clock here to use the full charged budget. If startup
            # exceeded the cap the excess is already charged: back-date the clock by
            # that excess, with a margin for the launch -> import gap this process
            # cannot observe.
            now = time.monotonic()
            observed_startup = now - _PROCESS_STARTED
            startup_allowance_est = min(observed_startup, TRAIN_STARTUP_ALLOWANCE_CAP_SECONDS)
            excess = max(0.0, observed_startup + STARTUP_LAUNCH_MARGIN_SECONDS - TRAIN_STARTUP_ALLOWANCE_CAP_SECONDS)
            budget_started = now - excess
        elapsed_after_step = time.monotonic() - budget_started
        # The budget clock is only meaningful once it has been reset at the
        # excluded-startup boundary; gating the time-based stop behind that count
        # keeps a slow first-step compile from breaking before five steps complete
        # and leaving the run unscorable.
        stop_after_step = (
            step + 1 >= num_steps
            or (
                step + 1 >= TRAIN_STARTUP_STEPS_EXCLUDED
                and (
                    elapsed_after_step >= max_train_seconds
                    or elapsed_after_step + max(recent_step_times) + reserve_seconds >= max_train_seconds
                )
            )
        )
        # Fold the deadline decision into the health collective: a local wall-clock
        # check can otherwise make one rank begin another optimizer step while its
        # peers head for the checkpoint barrier.
        control_host[0] = 1 if (math.isnan(train_loss) or train_loss > 100) else 0
        control_host[1] = 1 if stop_after_step else 0
        control_host[2] = int(min(1.0, max(0.0, elapsed_after_step / max(1.0, max_train_seconds))) * 1_000_000)
        control.copy_(control_host)
        if distributed:
            dist.all_reduce(control, op=dist.ReduceOp.MAX)
        bad, stop, progress = control.cpu().tolist()
        # Agreed across ranks before it is allowed to scale any learning rate: a
        # per-rank wall clock would give ranks different LRs and desynchronize them.
        synced_progress = progress / 1_000_000
        if bad:
            raise RuntimeError(f"bad loss detected: {train_loss}")

        total_train_tokens += args.global_batch_tokens
        smooth_loss = 0.9 * smooth_loss + 0.1 * train_loss
        if rank == 0 and (step < 5 or step % 10 == 0):
            print(
                f"step {step:05d} | loss {smooth_loss / (1 - 0.9 ** (step + 1)):.4f} | lrm {lrm:.3f} | "
                f"dt {dt:.2f}s | tok/s {args.global_batch_tokens / max(dt, 1e-6):,.0f} | "
                f"remaining_steps {num_steps - step - 1} | "
                f"remaining_time {max(0.0, max_train_seconds - (time.monotonic() - budget_started)):.0f}s | "
                f"epoch {loader_state['epoch']}",
                flush=True,
            )
        if hostmem is not None and rank == 0 and step % 100 == 0:
            print(f"hostmem: {hostmem.report()}", flush=True)

        if step == 0:
            # After the first step all persistent objects are allocated; freeze to
            # keep the collector out of the step path.
            gc.collect()
            gc.freeze()
            gc.disable()
        step += 1
        if stop:
            break

    if hostmem is not None:
        # The update of the final step completes on every rank before anything is checkpointed.
        hostmem.drain()
    # Final sample, blend and gathers all remain inside the charged training clock.
    late_ema.update(step - 1, synced_progress, force=True)
    late_ema.finalize()
    if packed:
        # Live weights are COMM_DTYPE-rounded; checkpoint the exact fp32 masters.
        optimizer.publish_masters(skip=[param for _, param in ema_params])
    synchronize(device)
    print0(f"late_ema: samples={late_ema.samples} start_fraction=0.9 half_life_fraction=0.02 period=10 blend=0.65")

    # Back to the fully eager forward before the model is checkpointed or scored.
    remove_compiled_islands(model)

    checkpoint_path = Path(args.out_dir) / "final.pt"
    budget_elapsed_before_save = time.monotonic() - budget_started
    if rank == 0:
        save_checkpoint(checkpoint_path, model, {
            "step": step,
            "total_train_tokens": total_train_tokens,
            "budget_elapsed_before_save": budget_elapsed_before_save,
            "world_size": world_size,
            "late_ema_samples": late_ema.samples,
            **({} if hostmem is None else {"hostmem_updates": hostmem.updates}),
        }, extra_state=None if hostmem is None else hostmem.export())
    if distributed:
        dist.barrier()
    if hostmem is not None:
        hostmem.close()
    budget_elapsed_after_save = time.monotonic() - budget_started

    public_eval = None
    causal = None
    if args.eval_public:
        causal = causality_check(model, tokenizer, args.device_batch_size, SEQ_LEN, device)
        public_eval = evaluate_bpb(
            model, tokenizer, args.device_batch_size, SEQ_LEN, device,
            split="public_val", max_tokens=args.eval_tokens,
            timeout_seconds=EVAL_TIMEOUT_SECONDS,
        )

    if rank == 0:
        print("---")
        print(f"checkpoint_path:    {checkpoint_path}")
        # The budget clock restarts at the fifth completed step to mirror the runner's
        # charged window, so post-restart elapsed time IS the charged estimate
        # (conservative: the runner also excludes pre-loop startup).
        print(f"training_seconds:  {budget_elapsed_before_save:.1f}")
        print(f"budget_seconds:    {TRAIN_TIME_BUDGET_SECONDS}")
        print(f"target_steps:      {num_steps}")
        print(f"max_train_seconds: {args.max_train_seconds}")
        print(f"startup_allowance_est: {startup_allowance_est:.1f}")
        print(f"charged_seconds_est:   {budget_elapsed_after_save:.1f}")
        print(f"over_budget:       {budget_elapsed_after_save > TRAIN_TIME_BUDGET_SECONDS}")
        print(f"total_seconds:     {time.monotonic() - loop_started:.1f}")
        print(f"num_steps:         {step}")
        print(f"total_tokens_M:    {total_train_tokens / 1e6:.1f}")
        print(f"world_size:        {world_size}")
        print(f"lnc:               {os.environ.get('NEURON_LOGICAL_NC_CONFIG', '')}")
        print(f"seq_len:           {SEQ_LEN}")
        print(f"num_params_M:      {num_params / 1e6:.6f}")
        print(f"xsa_last_n:        {XSA_LAST_N}")
        print(f"bigram_vocab_dim:  {BIGRAM_VOCAB_SIZE}x{BIGRAM_DIM}")
        print(f"ngram_tables:      {NGRAM_TABLES} hashed bigram tables on layers 0-{VALUE_EMBEDS - 1}")
        if hostmem is not None:
            print(f"hostmem:           {hostmem.heads} x {hostmem.rows}x{hostmem.dim} host tables "
                  f"({hostmem.heads * hostmem.rows * hostmem.dim / 1e6:.1f}M parameters), {hostmem.updates} updates")
        print(f"compiled:          {args.compile}")
        if causal is not None:
            print(f"causality_passed:  {causal['passed']}")
            print(f"causality_max_abs: {causal['max_abs_diff']:.6f}")
        if public_eval is not None:
            print(f"public_val_bpb:    {public_eval['val_bpb']:.6f}")
            print(f"eval_seconds:      {public_eval['eval_seconds']:.1f}")
            print(f"eval_timeout:      {public_eval['eval_timeout']}")
            print(f"eval_over_timeout: {public_eval['eval_over_timeout']}")

    cleanup_runtime()


if __name__ == "__main__":
    main()
