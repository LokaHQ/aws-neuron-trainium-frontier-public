#!/usr/bin/env bash
# Read-only launch guards inherited from run146; sourcing this file starts nothing.
workers() {
  ps -eo pid=,stat=,comm=,args= | awk '
    $3 == "torchrun" { print; next }
    $3 ~ /^python/ && $0 ~ /(torchrun|\/train[^ ]*\.py|core_eval\.score|core_traces\.py|prepare\.py eval-public|profile_wrapper\.py|devtest)/ { print; next }
    $3 ~ /^python/ && $2 ~ /[DZ]/ { print }'
}
neuron_owners() {   # processes holding a Neuron device file, or listed by the driver (besides neuron-ls); fails closed
  fuser -v /dev/neuron* 2>&1 | grep -v -E '^ *(USER|$)' | grep -v '/dev/neuron[0-9]*:$' || true
  local listing
  listing=$(neuron-ls -a -j 2>&1 | python3 -c '
import json, sys
for d in json.load(sys.stdin):
    for p in d.get("neuron_processes") or []:
        if "neuron-ls" not in p.get("command", ""):
            print("device", d["neuron_device"], p)
print("owners-check-ok")' 2>&1) || true
  case $listing in *owners-check-ok) printf '%s' "${listing%owners-check-ok}" ;; *) printf 'neuron-ls check failed: %s\n' "$listing" ;; esac
}
core_residue() {    # loaded models, or model-sized resident device memory, on any physical core (a dead owner can leave these)
  # device_mem counters are not a reliable ownership signal: a clean exit leaves 4,096 B per physical core, and the
  # exception exit of probe-1800-xolt3r-02 left 2 MiB under "tensors" on one physical core of each LNC2 pair, with no owner
  # process, nothing in neuron-ls and 0 models loaded (2026-11-01). Ownership is checked by workers/neuron_owners; this
  # check fails on any loaded model or > 64 MiB present on a core, and the counters are logged at every guard pass.
  local f v s=0 m=0 n=0 big=0
  for f in /sys/class/neuron_device/neuron*/neuron_core*/stats/memory_usage/device_mem/present; do
    v=$(cat "$f"); s=$((s + v)); n=$((n + 1)); [ "$v" -le 67108864 ] || big=$((big + 1)); done
  for f in /sys/class/neuron_device/neuron*/neuron_core*/stats/other_info/model_load_count/present; do m=$((m + $(cat "$f"))); done
  [ "$n" -eq 128 ] || { echo "found $n physical core counters, expected 128"; return 0; }
  [ "$big" -eq 0 ] && [ "$m" -eq 0 ] || echo "device_mem present $s B ($big cores above 64 MiB), models loaded $m"
}
topology() {        # 16 devices x 4 logical cores at LNC2 = 64 ranks; fails closed
  local out
  out=$(neuron-ls -j 2>&1 | python3 -c '
import json, sys
d = json.load(sys.stdin)
lnc = sorted({x.get("logical_neuroncore_config") for x in d})
ok = len(d) == 16 and lnc == [2] and sum(x["nc_count"] for x in d) == 64
print("topology-ok" if ok else "topology %d devices lnc %s" % (len(d), lnc))' 2>&1) || true
  [ "$out" = topology-ok ] || printf 'topology check: %s\n' "$out"
}
device_free() {     # prints the reasons the device is not free; empty when free
  local w o r t
  w=$(workers); o=$(neuron_owners); r=$(core_residue); t=$(topology)
  [ -z "$w" ] || printf 'workers:\n%s\n' "$w"
  [ -z "$o" ] || printf 'neuron owners:\n%s\n' "$o"
  [ -z "$r" ] || printf 'core residue: %s\n' "$r"
  [ -z "$t" ] || printf '%s\n' "$t"
}
