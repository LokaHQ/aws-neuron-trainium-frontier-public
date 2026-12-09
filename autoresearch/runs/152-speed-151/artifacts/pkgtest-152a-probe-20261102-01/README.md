Device-test copy of `submission-152a-20261102-01/train.py` (NOT a submission): identical except two entries added to
the frozen switch table, `R119_HOSTMEM_RESERVE='100'` and `R119_NGRAM_BUILD_AT='0.83'` (the 30-minute probe settings of
run 151's support/151p.env), so an 1800 s run reaches the late-EMA window and exercises the package's own end-of-run path
(drain, fp8 encode, late EMA, publish, n-gram store build, export, torch.save) on the device, as run 151's
pkgtest-151-final-probe-date withheld-01 did. Launched by support/run_pkgcheck.sh with BUDGET=1800.
