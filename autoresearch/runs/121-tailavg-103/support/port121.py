"""Write run 121's train.py: run 103's source (the scored four-hour entry sub-2a469d4b) with two probe switches on the
end of training. R121_EMA_MATRICES=1: the late tail EMA (LateGroupEMA: last 10% of the charged budget, samples every
10 updates, 65% blend) also averages the Muon matrices, through each rank's owned fp32 Anvil master chunk; the blend is
written into the masters in place, and publish_masters then gathers them into the live weights as it already does. Run
103 averages only the token embedding and the output head. R121_FLOOR: the cooldown floor (103: 0.02). Unset, both
reproduce run 103. Every edit is anchored and must match once.
Usage (repository root): python3 autoresearch/runs/121-tailavg-103/support/port121.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/121-tailavg-103")
PARENT = Path("autoresearch/runs/103-layouts-noom-97/train.py")
PARENT_SHA = "f10fa954"

EDITS = [
    ("""COOLDOWN_FRACTION = 0.50
COOLDOWN_FLOOR = 0.02
""", """COOLDOWN_FRACTION = 0.50
# (121, probes only) R121_FLOOR: the cooldown floor (run 103: 0.02). R121_EMA_MATRICES=1: the late tail EMA also averages
# the Muon matrices (their owned fp32 Anvil masters), not only the token embedding and the output head.
COOLDOWN_FLOOR = float(os.environ.get("R121_FLOOR", "0.02"))
EMA_MATRICES = os.environ.get("R121_EMA_MATRICES", "0") == "1"
"""),
    ("""    def __init__(self, parameters, rank, world_size, start_fraction=0.9,
                 half_life_fraction=0.05, period=10, blend=0.65, masters=None):   # 59: 46 used 0.02 (54 tied 33)
""", """    def __init__(self, parameters, rank, world_size, start_fraction=0.9,
                 half_life_fraction=0.05, period=10, blend=0.65, masters=None,   # 59: 46 used 0.02 (54 tied 33)
                 flats=None):
"""),
    ("""        # A mutable scalar avoids compiling a distinct EMA graph per wall-time rate.
        self.rate_host = torch.zeros((), dtype=torch.float32)
""", """        # (121) flats: name -> this rank's owned fp32 optimizer master (EMA_MATRICES: the Anvil chunk of the Muon
        # matrices). Averaged at the same samples; finalize() blends them in place and the optimizer's
        # publish_masters gathers them into the live weights.
        self.flats = dict(flats or {})
        self.flat_averages = {name: torch.empty_like(t, dtype=torch.float32) for name, t in self.flats.items()}
        # A mutable scalar avoids compiling a distinct EMA graph per wall-time rate.
        self.rate_host = torch.zeros((), dtype=torch.float32)
"""),
    ("""        self.rate.zero_()
        for name, parameter in self.parameters:
            source = self.source(name, parameter).float()
            self.averages[name].copy_(source)
            self.averages[name].lerp_(source, self.rate)
        self.samples = 1
""", """        self.rate.zero_()
        for name, parameter in self.parameters:
            source = self.source(name, parameter).float()
            self.averages[name].copy_(source)
            self.averages[name].lerp_(source, self.rate)
        for name, flat in self.flats.items():   # (121)
            self.flat_averages[name].copy_(flat)
            self.flat_averages[name].lerp_(flat.float(), self.rate)
        self.samples = 1
"""),
    ("""        for name, parameter in self.parameters:
            source = self.source(name, parameter).float()
            if rate is None:
                self.averages[name].copy_(source)
            else:
                self.averages[name].lerp_(source, self.rate)
        self.last_step, self.last_progress = step, progress
""", """        for name, parameter in self.parameters:
            source = self.source(name, parameter).float()
            if rate is None:
                self.averages[name].copy_(source)
            else:
                self.averages[name].lerp_(source, self.rate)
        for name, flat in self.flats.items():   # (121)
            if rate is None:
                self.flat_averages[name].copy_(flat)
            else:
                self.flat_averages[name].lerp_(flat.float(), self.rate)
        self.last_step, self.last_progress = step, progress
"""),
    ("""        for name, parameter in self.parameters:
            if self.world_size == 1:
                parameter.copy_(shards[name])
            else:
                dist.all_gather_into_tensor(parameter, shards[name])
""", """        for name, parameter in self.parameters:
            if self.world_size == 1:
                parameter.copy_(shards[name])
            else:
                dist.all_gather_into_tensor(parameter, shards[name])
        for name, flat in self.flats.items():   # (121) in place; publish_masters gathers them
            flat.copy_(torch.lerp(flat.float(), self.flat_averages[name], self.blend).to(flat.dtype))
"""),
    ("""    late_ema = LateGroupEMA(ema_params, rank, world_size, masters=(
        {name: optimizer.table_master(param) for name, param in ema_params} if packed else None))
""", """    # (121) EMA_MATRICES: the Muon matrices' owned fp32 Anvil master chunk joins the tail EMA (packed optimizer only)
    muon_state = getattr(optimizer, "_muon", None) if packed else None
    ema_flats = ({"muon_master": muon_state["master"]}
                 if EMA_MATRICES and muon_state is not None and "master" in muon_state else None)
    if EMA_MATRICES:
        print0(f"(121) tail EMA over the Muon masters: {'on' if ema_flats else 'no owned chunk on rank 0'}")
    late_ema = LateGroupEMA(ema_params, rank, world_size, masters=(
        {name: optimizer.table_master(param) for name, param in ema_params} if packed else None), flats=ema_flats)
"""),
]


def render(src: str) -> str:
    out = src
    for i, (old, new) in enumerate(EDITS):
        n = out.count(old)
        assert n == 1, f"edit {i}: anchor found {n} times: {old[:80]!r}"
        out = out.replace(old, new)
    return out


def main() -> int:
    src = PARENT.read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(PARENT_SHA), "unexpected parent source"
    out = render(src)
    (RUN / "train.py").write_text(out)
    print(f"{len(EDITS)} edits; train.py {hashlib.sha256(out.encode()).hexdigest()} ({out.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
