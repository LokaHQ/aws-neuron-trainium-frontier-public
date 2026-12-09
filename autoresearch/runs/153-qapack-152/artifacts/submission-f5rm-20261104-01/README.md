# F5rm : f5r + end-of-run fixes after the official "No tail EMA samples" crash

Source: `../submission-f5r-20261103-01/train.py` with four edits (`train.py` here, sha256 in SHA256SUMS). Training is
unchanged: the CPU main of 12 updates gives identical per-step losses and host-table hash.
1. `F5RM_END_MARGIN` = 400 s is added to the stop reserve after the save probe (AWS: "allow 400 seconds at the end").
2. Rank 0's reserve (save probe + margin) is broadcast to every rank over the gloo control group.
3. The late EMA start = min(0.9, max(0.5, planned stop − 0.08)), the n-gram store build = min(0.95, max(0.5, planned stop − 600 s)) and the n-gram fit start = min(0.80, max(0.5, planned stop − 0.08)), so all happen before the stop at any realistic disk speed;
   floors 0.5 keep the EMA out of the startup steps (which run on the pre-restart clock).
4. With no tail EMA samples the live weights are used (printed "(f5rm) EMA FALLBACK"), not a RuntimeError. CPU check: /mnt/frontier-data/frontier-tmp/154-agents/f5rm/ (cpu.done, cpu-f5r.log, cpu-f5rm.log).
