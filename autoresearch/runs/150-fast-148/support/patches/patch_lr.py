#!/usr/bin/env python3
"""(151) AdamW-group LR horizon multipliers, default 1 (unset: every product is x * 1.0, bit for bit the input source).

  R151_EMBED_LR_MULT   EMBEDDING_LR (token embedding / bigram embed group)
  R151_HEAD_LR_MULT    UNEMBEDDING_LR (lm_head group)
  R151_VE_LR_MULT      the value-embedding / n-gram-embedding AdamW group only (VALUE_EMBED_LR itself is unchanged
                       because it also sets the hostmem tables' lr0, line ~13401)
  R151_AUX_LR_MULT     AUX_SCALAR_LR (smear gate, Engram mem_ctx, skip weights, OM gains)

Read after the package freeze anchor next to R119_MATRIX_LR_MULT / R119_SCALAR_LR_MULT, so a frozen package reads them
from its table. Design: 149 recipe research section 4.3 (LR* ~ D^-0.32; the two retuned groups paid at four hours:
SCALAR_LR x0.5 -0.0045, MATRIX_LR x0.75 -0.0015 official). Probes mislead on LR changes (run 51 vs 129), so these are
decided at four hours (portal), not by 1800 s probes.
Usage: patch_lr.py IN_TRAIN_PY OUT_TRAIN_PY   (prints the output sha256)
"""
import hashlib
import sys
from pathlib import Path

src_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
s = src_path.read_text()
EDITS = [
    ('SCALAR_LR = SCALAR_LR * float(os.environ.get("R119_SCALAR_LR_MULT", "1") or 1)\n',
     'SCALAR_LR = SCALAR_LR * float(os.environ.get("R119_SCALAR_LR_MULT", "1") or 1)\n'
     '# (151) AdamW-group LR horizon multipliers (patch_lr.py), default 1 = unchanged\n'
     'EMBEDDING_LR = EMBEDDING_LR * float(os.environ.get("R151_EMBED_LR_MULT", "1") or 1)\n'
     'UNEMBEDDING_LR = UNEMBEDDING_LR * float(os.environ.get("R151_HEAD_LR_MULT", "1") or 1)\n'
     'AUX_SCALAR_LR = AUX_SCALAR_LR * float(os.environ.get("R151_AUX_LR_MULT", "1") or 1)\n'
     'VE_GROUP_LR_MULT = float(os.environ.get("R151_VE_LR_MULT", "1") or 1)\n'),
    ('            *([dict(kind="adamw", params=ve_params, lr=VALUE_EMBED_LR * dmodel_lr_scale, betas=(0.8, 0.995),\n',
     '            *([dict(kind="adamw", params=ve_params, lr=VALUE_EMBED_LR * dmodel_lr_scale * VE_GROUP_LR_MULT, betas=(0.8, 0.995),\n'),
]
for old, new in EDITS:
    n = s.count(old)
    assert n == 1, (old[:80], n)
    s = s.replace(old, new)
out_path.write_text(s)
print(hashlib.sha256(s.encode()).hexdigest(), out_path)
