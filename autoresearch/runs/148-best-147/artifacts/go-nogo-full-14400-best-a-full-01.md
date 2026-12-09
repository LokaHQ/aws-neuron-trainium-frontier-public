# Go/no-go: run 148 `full-14400-best-a-full-01` (one four-hour run)

DECISION: GO


The declared scope is one fresh 14400 s run only: no queue, no push, no submission.

## Exact candidate
- **Source:** `train.py` sha256 `3f6ec9bdf3549c298ef8a73b74f29657fc1c1628a7350b981f53c65e82138b71`. It is base 83ee874d + `support/patches/patch148_dontfork.py` + `support/patches/patch_ngram2.py`.
- **Inference:** `inference.py` sha256 `8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3`.
- **Environment:** `support/best-a-full.env` sha256 `c12ec0da0afc942cc5bea7729fe60ca4d3d3d64ebde197054d46d03876be6abd`. That is probe A's `support/best-a.env` without its probe-only R119_HOSTMEM_RESERVE=100 (the runner rule gives 336.3 s) and R119_NGRAM_BUILD_AT=0.83, with no R97_PROBE_SAVE.
- **Run settings:** 64 ranks LNC2, seed 42, all 6,500 shards verified by the launcher, both pinned scorers.

## Evidence
- **Probe A** (`probe-1800-best-a-01`, same source and settings except the probe-only reserve and build time):
  - val_bpb **0.807377** vs 0.809499 for probe-1800-hm8x2ng-01 (-0.0021), passing the predeclared bar of <= 0.8075;
  - no NaN; 1,760 updates; 3 late-EMA samples;
  - final.pt 210,716,915,279 B, with 1,073,009,531 non-parameter bytes, within the allowance;
  - store v2 built in-run from 7.14 B tokens with a 0.6 s finalize wait; BPB scoring took 310 s of 1,200.
- **n-gram store v2:** a derived copy of the four-hour fp8x2ng-01 checkpoint scored val_bpb 0.706215 vs 0.711528 (-0.0053).
- **hm8 16 x 3*2^26:** a 1,500-update screen on the 14400 s schedule, at matched updates against full-14400-fp8x2ng-01, gave -0.0097 (0-500), -0.0139 (500-1000) and -0.024 (1000-1500) in training loss.
- **Expected four-hour result:** official val_bpb about 0.700-0.705 (now 0.708085) and CORE about +0.003. This is a projection, not a guarantee.

## Risks
- **Checkpoint:** about 211 GB, below the 278 GB the official runner has proven.
- **Memory:** about 1 TB host RAM free during training; /dev/shm about 345 GB.
- **CORE:** more heads cost CORE in runs 111 and 115 (-0.007 at 4 h). The CORE lanes are expected to offset part of it.
- **Training-loss comparison** against full-14400-fp8x2ng-01 is confounded by the CORE lanes' data change. Judge by val_bpb and CORE.
- date withheld: the user confirmed after probe A's CORE (0.2324): "Bro go ! Launch the run as planned and let's see !"
