"""(154) section 29, R154_GENTLE_STOP (default off): a gentler stream fail-safe. Section 26's force_stop stops the backbone
as soon as the measured stream rate projects the stream end + tail past the budget (10 updates in a row). Training slows
the writer (locally 0.81-1.1 GB/s while training vs 1.4-1.6 GB/s idle), so stopping speeds the stream up; but stopping at
the first projection gives up more backbone time than needed. With R154_GENTLE_STOP=1 the late count only starts once
the elapsed time reaches the LATEST stop T at which the rest of the stream still finishes at the idle rate:
    rem - rate*(T - t) <= r_idle*(deadline - T)  ->  T = (r_idle*deadline - rem - rate*t) / (r_idle - rate)
with r_idle = 0.8 x the startup probe speed (never above the probe), deadline = budget - end margin - tail. If r_idle is
not above the busy rate (stopping would not help) or anything fails, the section-26 rule applies unchanged."""
import hashlib, sys
p = sys.argv[1]; s = open(p).read()
assert "R154_GENTLE_STOP" not in s, "section 29 already applied"
def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90]); s = s.replace(old, new)
rep('''R154_STREAM_SAVE = os.environ.get("R154_STREAM_SAVE", "0") == "1"
''', '''R154_STREAM_SAVE = os.environ.get("R154_STREAM_SAVE", "0") == "1"
R154_GENTLE_STOP = os.environ.get("R154_GENTLE_STOP", "0") == "1"   # (154) section 29: stop the backbone as late as possible
''')
rep('''        self._late = self._late + 1 if end + tail >= self.budget - R154_END_MARGIN else 0   # (154) s27 margin
''', '''        late = end + tail >= self.budget - R154_END_MARGIN   # (154) s27 margin
        if late and R154_GENTLE_STOP:   # (154) section 29: keep training until the latest stop that still finishes
            try:
                rem = max(0, self.table_bytes - done)
                r_idle = 0.8 * float(self.speed) * 1e9 if self.speed else 0.0
                deadline = self.budget - R154_END_MARGIN - tail
                if r_idle > rate * 1.05:
                    t_stop = (r_idle * deadline - rem - rate * elapsed) / (r_idle - rate)
                    late = elapsed >= t_stop
                    if not late and not getattr(self, "_g154", False):
                        print(f"(154) gentle stop: stream behind at {rate / 1e9:.3f} GB/s; idle {r_idle / 1e9:.3f} GB/s; "
                              f"backbone keeps training until ~{t_stop:.0f} s (instead of {elapsed:.0f} s)", flush=True)
                        self._g154 = True
            except Exception as exc:   # never weaker than section 26
                print(f"(154) gentle stop FALLBACK: {type(exc).__name__}: {exc}", flush=True)
                late = True
        self._late = self._late + 1 if late else 0
''')
open(p, "w").write(s); print(hashlib.sha256(s.encode()).hexdigest())
