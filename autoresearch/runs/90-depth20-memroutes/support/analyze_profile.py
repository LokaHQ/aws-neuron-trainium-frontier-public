#!/usr/bin/env python3
"""Per-phase device timeline from a torch_neuronx system profile (CPU only, stdlib only).

Input: the JSON written by
    neuron-explorer view -d <session_dir> --ignore-device-profile \
        --output-format json --output-file sys.json --disable-ui
for one rank's profiler session (the directory holding ntrace.pb, trace_info.pb and
trace.json). neuron-explorer merges the PyTorch trace into the same file (event names
end with " [trace.json]"), so one file carries host ops, runtime events and the
hardware execution timeline.

Verified on the 24-head-bwd-fused profile-01 capture (explorer release-2.31-7):
  * nc_exec_running (trace_event_source neuron_hw): one event per NEFF execution and
    physical core (two cores per LNC2 rank), timestamp/duration in ns.
  * Join key: nc_exec_running.exec_id == privateuse1_driver.nrt_sequence_id - 2**48;
    the driver event carries neff_cache_key (NKI kernel name, collective shape/dtype,
    or a compiled-graph hash) and the PyTorch "External id".
  * Collective executions also have cc_running / cc_exec_barrier / enc_barrier events
    with the same exec_id.
Timestamps of neuron_hw events and framework events are only approximately aligned
(the driver-to-hardware offset varies by milliseconds), so phase attribution uses the
host launch thread and host markers, and all device durations use hardware clocks.

Usage:
    python3 analyze_profile31.py sys.json [--core N] [--gap-us 200] [--top 40] [--json out.json]
    python3 analyze_profile31.py rank00/sys.json rank63/sys.json   # cross-rank collective skew
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys

SEQ_OFFSET = 1 << 48
CC_NAMES = {"reduce_scatter", "allgather", "allreduce", "all_to_all", "broadcast", "reduce"}
CC_KEY = re.compile(r"^(reduce_scatter_tensor|all_gather_into_tensor|all_reduce|all_to_all|broadcast)--_\[(\d+)\]:(\w+)")
NKI_KEY = re.compile(r"^nki_\d+_([a-z0-9_]+?)_[0-9a-f]{16}")
OUT_SHAPE = re.compile(r"out_shape=IL\[i(\d+)\]")
DTYPE_BYTES = {"Float": 4, "BFloat16": 2, "Half": 2, "Int": 4, "Long": 8, "Float8_e4m3fn": 1, "Char": 1, "Byte": 1}
ORDER = ["boundary/control", "fwd:fp8-prep", "fwd:embed", "fwd:blocks", "fwd:head", "bwd:head", "bwd:blocks", "bwd:embed",
         "sync:pack", "sync:RS", "sync:AR-small", "opt:anvil-owner", "opt:AG", "opt:table-adamw",
         "opt:small-adamw", "opt:live-copy+unpack", "post-step", "other"]


def clean(value):
    return value.strip('"') if isinstance(value, str) else value


def load(path):
    try:
        with open(path) as handle:
            data = json.load(handle)
    except FileNotFoundError:
        sys.exit(f"{path}: missing; did neuron-explorer view succeed (the session needs ntrace.pb)?")
    return data["trace_event"]


def short_label(name):
    return name.replace(" [trace.json]", "").replace("autograd::engine::evaluate_function: ", "bwd:")


class Rank:
    def __init__(self, path, core=None):
        self.path = path
        ev = load(path)
        fw = [e for e in ev if e.get("trace_event_source") == "framework"]
        hw = [e for e in ev if e.get("trace_event_source") == "neuron_hw"]
        execs = [e for e in hw if e.get("name") == "nc_exec_running"]
        cores = sorted({e["device_core_idx"] for e in execs})
        if not cores:
            sys.exit(f"{path}: no nc_exec_running events (was the runtime/system profile captured?)")
        self.cores = cores
        self.core = cores[0] if core is None else core
        self.execs = sorted((e for e in execs if e["device_core_idx"] == self.core), key=lambda e: e["timestamp"])
        self.other_core = [e for e in execs if e["device_core_idx"] != self.core]
        self.cc = collections.defaultdict(lambda: collections.defaultdict(int))
        for e in ev:
            if e.get("name") in ("cc_running", "cc_exec_barrier", "enc_barrier", "exec_consume_cc_core_notifications") \
                    and "exec_id" in e:
                self.cc[e["exec_id"]][e["name"]] += e.get("duration", 0)
        self.driver_by_seq = {}
        self.enqueue = {}
        self.cpu = collections.defaultdict(list)
        self.steps, self.opt, self.bwd_threads = [], [], set()
        self.host_rt = []
        for e in fw:
            cat, name = e.get("category"), e.get("name", "")
            if cat == "privateuse1_driver" and e.get("nrt_sequence_id") and e.get("neff_cache_key"):
                # NEFF executions only (copies are TensorOps without an nc_exec_running event). The
                # high 16 bits differ per rank (1 on rank 0, 3329 on rank 13 of the 24 capture).
                self.driver_by_seq[int(e["nrt_sequence_id"]) & (SEQ_OFFSET - 1)] = e
            elif cat == "privateuse1_runtime" and "neuron_worker_tid" in e:
                self.enqueue.setdefault(e.get("External id"), e)
            if cat == "privateuse1_runtime" and name.split(" [")[0] in ("event_wait", "neuron::copy::cpu_to_neuron",
                                                                       "neuron::copy::neuron_to_cpu"):
                self.host_rt.append(e)   # host-thread runtime calls; long ones are stream waits
            elif cat == "cpu_op":
                self.cpu[e["thread_id"]].append(e)
                if name.startswith("autograd::engine::evaluate_function"):
                    self.bwd_threads.add(e["thread_id"])
            elif cat == "user_annotation":
                if name.startswith("ProfilerStep#"):
                    self.steps.append(e)
                elif name.startswith("Optimizer.step"):
                    self.opt.append(e)
        for lst in self.cpu.values():
            lst.sort(key=lambda e: e["timestamp"])
        self.steps.sort(key=lambda e: e["timestamp"])
        self.opt.sort(key=lambda e: e["timestamp"])
        self.main_thread = self.steps[0]["thread_id"] if self.steps else None
        self.offset = self.detect_offset()
        self.driver = {k - self.offset: v for k, v in self.driver_by_seq.items()}
        self.rows = [self.describe(x) for x in self.execs]

    def detect_offset(self):
        """exec_id = nrt_sequence_id - 2**48 + offset; pick the offset that maps every NEFF to one key.

        On the 24 capture the offset is -1 (362/362 joined, 0 ambiguous NEFFs, all 12 collectives
        matched to cc_running); 0 leaves 10 NEFFs mapped to several kernels."""
        by_exec = {e["exec_id"]: e for e in self.execs}
        best = None
        for off in range(-4, 5):
            models = collections.defaultdict(set)
            hits = 0
            for seq, drv in self.driver_by_seq.items():
                x = by_exec.get(seq + off)
                if x is not None:
                    hits += 1
                    models[x.get("model_name")].add(clean(drv.get("neff_cache_key", ""))[:80])
            ambiguous = sum(1 for keys in models.values() if len(keys) > 1)
            score = (ambiguous, -hits)
            if best is None or score < best[0]:
                best = (score, off, hits, ambiguous)
        (_, off, hits, ambiguous) = best
        print(f"# join: exec_id = (nrt_sequence_id mod 2**48) {off:+d}: {hits} of {len(self.execs)} execs joined, "
              f"{ambiguous} NEFFs with more than one cache key")
        return -off

    def enclosing(self, thread, ts):
        interesting = []
        for e in self.cpu.get(thread, ()):
            if e["timestamp"] > ts:
                break
            if e["timestamp"] + e.get("duration", 0) >= ts:
                n = short_label(e["name"])
                if (n.startswith("_") or n.startswith("bwd:") or n.startswith("Torch-Compiled") or n.startswith("c10d::")
                        or n.startswith("aten::")):
                    interesting.append(e)
        interesting.sort(key=lambda e: e.get("duration", 0))
        names = [short_label(e["name"]) for e in interesting]
        keep = [n for n in names if not n.startswith("aten::")][:2]
        return keep or names[:1]

    def describe(self, x):
        drv = self.driver.get(x["exec_id"], {})
        key = clean(drv.get("neff_cache_key", "")) or ""
        dname = short_label(drv.get("name", "?"))
        row = {"exec_id": x["exec_id"], "t": x["timestamp"], "dur": x.get("duration", 0),
               "model": x.get("model_name", "")[-12:], "driver": dname, "bytes": None, "elems": None}
        m = CC_KEY.match(key)
        if m or dname in CC_NAMES or x["exec_id"] in self.cc:
            row["kind"] = "collective"
            if m:
                op, n, dtype = m.group(1), int(m.group(2)), m.group(3)
                row["elems"], row["dtype"] = n, dtype
                row["bytes"] = n * DTYPE_BYTES.get(dtype, 0)
                row["name"] = f"{op}[{n}]:{dtype}"
                out = OUT_SHAPE.search(key)
                row["out_elems"] = int(out.group(1)) if out else None
            else:
                row["name"] = dname
        elif NKI_KEY.match(key):
            row["kind"], row["name"] = "nki", "nki:" + NKI_KEY.match(key).group(1)
        elif dname == "model_default":
            row["kind"], row["name"] = "compiled", "compiled-graph"
        elif dname.startswith("neuron::copy"):
            row["kind"], row["name"] = "copy", dname
        else:
            row["kind"], row["name"] = "eager", dname
        enq = self.enqueue.get(drv.get("External id"))
        row["thread"] = enq["thread_id"] if enq else None
        row["host_t"] = enq["timestamp"] if enq else None
        row["labels"] = self.enclosing(row["thread"], row["host_t"]) if enq else []
        return row

    def step_windows(self):
        """Hardware exec index ranges per ProfilerStep, via host launch times."""
        out = []
        for s in self.steps:
            lo, hi = s["timestamp"], s["timestamp"] + s["duration"]
            idx = [i for i, r in enumerate(self.rows) if r["host_t"] is not None and lo <= r["host_t"] < hi]
            if idx:
                out.append((short_label(s["name"]), lo, hi, idx))
        return out


def classify(rank, idx, lo, hi):
    """Assign a phase to each exec in one ProfilerStep window (host order is program order)."""
    rows = [rank.rows[i] for i in idx]
    opt = next((o for o in rank.opt if lo <= o["timestamp"] < hi), None)
    opt_lo = opt["timestamp"] if opt else hi
    opt_hi = opt["timestamp"] + opt["duration"] if opt else hi
    bwd = [r for r in rows if r["thread"] in rank.bwd_threads]
    first_bwd = min((r["host_t"] for r in bwd), default=hi)
    last_bwd = max((r["host_t"] for r in bwd), default=lo)
    ag_seen = 0
    phases = []
    first_fwd_seen = False
    for r in rows:
        labels = " ".join(r["labels"])
        name = r["name"]
        if r["kind"] == "collective" and r.get("elems") is not None and r["elems"] <= 16 and "all_reduce" in name:
            ph = "boundary/control"
        elif r["thread"] in rank.bwd_threads:
            if "Head" in labels or "SoftcapCE" in labels or "head" in name:
                ph = "bwd:head"
            elif "Embedding" in labels or "NormSmear" in labels or "embedding" in name or "expand_rows" in labels:
                ph = "bwd:embed"
            else:
                ph = "bwd:blocks"
        elif opt_lo <= r["host_t"] <= opt_hi:
            if r["kind"] == "collective":
                ph = "opt:AG"
                ag_seen += 1
            elif r["kind"] in ("copy",):
                ph = "opt:anvil-owner" if ag_seen == 0 else "opt:table-adamw"
            elif ag_seen == 0:
                ph = "opt:anvil-owner"
            elif ag_seen == 1:
                ph = "opt:table-adamw"
            elif r["kind"] == "eager" or "copy" in name:
                ph = "opt:live-copy+unpack"
            else:
                ph = "opt:small-adamw"
        elif r["host_t"] > opt_hi:
            ph = "post-step"
        elif r["host_t"] > last_bwd and bwd:
            if r["kind"] == "collective":
                ph = "sync:RS" if "reduce_scatter" in name else "sync:AR-small"
            else:
                ph = "sync:pack"
        elif r["host_t"] < first_bwd:
            if "Head" in labels or "SoftcapCE" in labels or "head" in name:
                ph = "fwd:head"
                first_fwd_seen = True
            elif "Embedding" in labels or "NormSmear" in labels or name in ("nki:norm_smear_fwd", "aten::embedding"):
                ph = "fwd:embed"
                first_fwd_seen = True
            elif not first_fwd_seen and r["kind"] in ("copy", "collective"):
                ph = "boundary/control"
            elif not first_fwd_seen and r["kind"] == "compiled":
                ph = "fwd:fp8-prep"     # refresh_fp8_preps (compiled _fp8_prep_all) precedes the embeddings
            else:
                ph = "fwd:blocks"
                first_fwd_seen = True
        else:
            ph = "other"
        phases.append(ph)
    # The last two optimizer-window execs after the second all-gather are the live copy and the
    # table unpack (PackedAnvilAdamW.step order); everything compiled before them is small AdamW.
    opt_tail = [i for i, p in enumerate(phases) if p in ("opt:small-adamw", "opt:live-copy+unpack")]
    for i in opt_tail[-2:]:
        phases[i] = "opt:live-copy+unpack"
    return rows, phases


def union_ms(intervals):
    total, end = 0, None
    for a, b in sorted(intervals):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total / 1e6


def analyze(rank, args):
    report = {"file": rank.path, "core": rank.core, "cores": rank.cores, "steps": []}
    print(f"# {rank.path}: core {rank.core} of {rank.cores}; {len(rank.execs)} hardware execs; "
          f"{sum(1 for r in rank.rows if r['host_t'] is None)} unjoined; backward threads {sorted(rank.bwd_threads)}")
    top = collections.defaultdict(lambda: [0, 0])
    prev_end = None
    for name, lo, hi, idx in rank.step_windows():
        rows, phases = classify(rank, idx, lo, hi)
        t0 = rows[0]["t"]
        inter = (t0 - prev_end) / 1e6 if prev_end is not None else float("nan")
        prev_end = max(r["t"] + r["dur"] for r in rows)
        t1 = max(r["t"] + r["dur"] for r in rows)
        span = (t1 - t0) / 1e6
        busy = union_ms([(r["t"], r["t"] + r["dur"]) for r in rows])
        by_phase = collections.defaultdict(lambda: [0, 0.0])
        by_kind = collections.defaultdict(float)
        for r, p in zip(rows, phases):
            by_phase[p][0] += 1
            by_phase[p][1] += r["dur"] / 1e6
            by_kind[r["kind"]] += r["dur"] / 1e6
            key = f"{r['name']:34s} [{' < '.join(r['labels'])[:70]}]"
            top[key][0] += 1
            top[key][1] += r["dur"]
        print(f"\n== {name}: host window {(hi - lo) / 1e6:.1f} ms; device span {span:.1f} ms, busy {busy:.1f} ms, "
              f"idle {span - busy:.1f} ms ({100 * (span - busy) / span:.1f}%), {len(rows)} execs")
        print("   by kind (ms): " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(by_kind.items(), key=lambda kv: -kv[1])))
        small = [rows[i + 1]["t"] - (rows[i]["t"] + rows[i]["dur"]) for i in range(len(rows) - 1)]
        small = [g for g in small if 0 <= g < args.gap_us * 1e3]
        print(f"   device idle before this window (previous window's last exec -> first exec): {inter:.2f} ms; "
              f"launch gaps < {args.gap_us:.0f} us: {len(small)} totalling {sum(small) / 1e6:.2f} ms "
              f"(median {statistics.median(small) / 1e3 if small else 0:.0f} us)")
        # Ordered segments: consecutive execs of one phase, with the idle inside and before each segment.
        print(f"   {'phase':22s} {'start':>8s} {'end':>8s} {'busy':>8s} {'idle-in':>8s} {'gap-before':>10s} execs")
        segs = []
        for r, p in zip(rows, phases):
            if segs and segs[-1]["phase"] == p:
                s = segs[-1]
            else:
                s = {"phase": p, "start": r["t"], "end": r["t"], "busy": 0, "n": 0,
                     "gap": r["t"] - (segs[-1]["end"] if segs else r["t"])}
                segs.append(s)
            s["end"] = max(s["end"], r["t"] + r["dur"])
            s["busy"] += r["dur"]
            s["n"] += 1
        for s in segs:
            idle_in = (s["end"] - s["start"] - s["busy"]) / 1e6
            print(f"   {s['phase']:22s} {(s['start'] - t0) / 1e6:8.2f} {(s['end'] - t0) / 1e6:8.2f} {s['busy'] / 1e6:8.2f} "
                  f"{idle_in:8.2f} {s['gap'] / 1e6:10.2f} {s['n']:5d}")
        print("   phase totals (exec ms, count): " + ", ".join(
            f"{p} {by_phase[p][1]:.1f}/{by_phase[p][0]}" for p in ORDER if p in by_phase))
        print("   collectives:")
        print(f"   {'op':42s} {'MB':>8s} {'dev ms':>7s} {'cc_run':>7s} {'barrier':>7s} {'enc_bar':>7s} {'gap':>6s} "
              f"{'GB/s':>6s} {'overlap':>7s} {'queued':>7s}  phase")
        others = [(r["t"], r["t"] + r["dur"]) for r in rows if r["kind"] != "collective"]
        for j, (r, p) in enumerate(zip(rows, phases)):
            if r["kind"] != "collective":
                continue
            gap_before = (r["t"] - (rows[j - 1]["t"] + rows[j - 1]["dur"])) / 1e6 if j else float("nan")
            cc = rank.cc.get(r["exec_id"], {})
            a, b = r["t"], r["t"] + r["dur"]
            overlap = sum(max(0, min(b, y) - max(a, x)) for x, y in others) / 1e6
            mb = (r["bytes"] or 0) / 1e6
            gbps = (r["bytes"] or 0) / r["dur"] if r["dur"] else 0
            drv = rank.driver.get(r["exec_id"], {})
            queued = ((r["t"] - drv["timestamp"]) / 1e6) if drv.get("timestamp") else float("nan")
            print(f"   {r['name'][:42]:42s} {mb:8.1f} {r['dur'] / 1e6:7.2f} {cc.get('cc_running', 0) / 1e6:7.2f} "
                  f"{cc.get('cc_exec_barrier', 0) / 1e6:7.2f} {cc.get('enc_barrier', 0) / 1e6:7.2f} {gap_before:6.2f} "
                  f"{gbps:6.1f} {overlap:7.2f} {queued:7.2f}  {p}")
        gaps = []
        for prev, (r, p) in zip(rows, list(zip(rows, phases))[1:]):
            g = r["t"] - (prev["t"] + prev["dur"])
            if g >= args.gap_us * 1e3:
                gaps.append((g, prev, r, p))
        if gaps:
            print(f"   idle gaps >= {args.gap_us:.0f} us ({len(gaps)}, {sum(g for g, *_ in gaps) / 1e6:.2f} ms):")
            for g, prev, r, p in sorted(gaps, key=lambda x: -x[0])[: args.max_gaps]:
                print(f"   {g / 1e3:8.0f} us at {(prev['t'] + prev['dur'] - t0) / 1e6:7.2f} ms  after {prev['name'][:28]:28s} "
                      f"before {r['name'][:28]:28s} [{' < '.join(r['labels'])[:50]}] ({p})")
        # Host calls on the training thread that blocked for >= --block-ms (an H2D copy into a buffer
        # that queued kernels still read waits for the queue to drain; .item()/.cpu() wait for results).
        blocking = []
        for e in list(rank.cpu.get(rank.main_thread, ())) + [x for x in rank.host_rt if x["thread_id"] == rank.main_thread]:
            if lo <= e["timestamp"] < hi and e.get("duration", 0) >= args.block_ms * 1e6:
                n = short_label(e["name"])
                if n in ("aten::copy_", "aten::item", "aten::_local_scalar_dense", "aten::to", "aten::_to_copy",
                         "event_wait") or n.startswith("c10d::") or n.startswith("neuron::copy"):
                    blocking.append(((e["timestamp"] - lo) / 1e6, e["duration"] / 1e6, n))
        if blocking:
            print(f"   host-blocking calls on the training thread (>= {args.block_ms} ms; host ms from window start):")
            seen = set()
            for at, du, n in sorted(blocking):
                if (round(at, 1), round(du, 1)) in seen:
                    continue          # aten::to and its aten::_to_copy child report the same interval
                seen.add((round(at, 1), round(du, 1)))
                opt_note = " (inside Optimizer.step)" if any(o["timestamp"] <= lo + at * 1e6 <= o["timestamp"] + o["duration"]
                                                             for o in rank.opt) else ""
                print(f"     at {at:8.2f} blocked {du:8.2f} ms  {n}{opt_note}")
        report["steps"].append({
            "name": name, "span_ms": span, "busy_ms": busy, "idle_ms": span - busy, "execs": len(rows),
            "idle_before_window_ms": inter, "launch_gaps_ms": sum(small) / 1e6,
            "host_blocking": [{"at_ms": a, "blocked_ms": d, "op": n} for a, d, n in blocking],
            "by_kind_ms": dict(by_kind), "by_phase_ms": {p: v[1] for p, v in by_phase.items()},
            "segments": [{"phase": s["phase"], "start_ms": (s["start"] - t0) / 1e6, "end_ms": (s["end"] - t0) / 1e6,
                          "busy_ms": s["busy"] / 1e6, "gap_before_ms": s["gap"] / 1e6, "execs": s["n"]} for s in segs],
            "collectives": [{"name": r["name"], "bytes": r["bytes"], "dev_ms": r["dur"] / 1e6,
                             "cc_running_ms": rank.cc.get(r["exec_id"], {}).get("cc_running", 0) / 1e6,
                             "barrier_ms": rank.cc.get(r["exec_id"], {}).get("cc_exec_barrier", 0) / 1e6, "phase": p}
                            for r, p in zip(rows, phases) if r["kind"] == "collective"],
        })
    nsteps = max(1, len(report["steps"]))
    print(f"\n== top {args.top} device ops over {nsteps} step(s): total ms, per-step ms, count/step, mean us")
    for key, (n, du) in sorted(top.items(), key=lambda kv: -kv[1][1])[: args.top]:
        print(f"{du / 1e6:9.2f} {du / 1e6 / nsteps:8.2f} {n / nsteps:6.1f} {du / n / 1e3:9.1f}  {key}")
    report["top"] = [{"op": k, "total_ms": v[1] / 1e6, "count": v[0]} for k, v in
                     sorted(top.items(), key=lambda kv: -kv[1][1])[: args.top]]
    if rank.other_core:
        a = sum(e.get("duration", 0) for e in rank.execs) / 1e6
        b = sum(e.get("duration", 0) for e in rank.other_core) / 1e6
        print(f"\n(other physical core(s) {[c for c in rank.cores if c != rank.core]}: {b:.1f} ms exec time vs {a:.1f} ms on core {rank.core})")
    return report


def skew(reports):
    print("\n== cross-rank collectives (device ms / barrier-wait ms per rank, same step and order)")
    by_step = collections.defaultdict(list)
    for rep in reports:
        for s in rep["steps"]:
            by_step[s["name"]].append((rep["file"], s))
    for name, items in by_step.items():
        if len(items) < 2:
            continue
        print(f"-- {name}: spans " + ", ".join(f"{s['span_ms']:.1f}" for _, s in items))
        for i, c in enumerate(items[0][1]["collectives"]):
            cells = []
            for _, s in items:
                if i < len(s["collectives"]):
                    x = s["collectives"][i]
                    cells.append(f"{x['dev_ms']:.2f}/{x['barrier_ms']:.2f}")
            print(f"   {c['name'][:40]:40s} " + "  ".join(cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sys_json", nargs="+")
    ap.add_argument("--core", type=int, default=None, help="device_core_idx to use (default: lowest present)")
    ap.add_argument("--gap-us", type=float, default=200.0)
    ap.add_argument("--max-gaps", type=int, default=25)
    ap.add_argument("--block-ms", type=float, default=0.5, help="report host calls blocking at least this long")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--json", default=None, help="write a machine-readable summary here")
    args = ap.parse_args()
    reports = [analyze(Rank(p, args.core), args) for p in args.sys_json]
    if len(reports) > 1:
        skew(reports)
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(reports, handle, indent=1)


if __name__ == "__main__":
    main()
