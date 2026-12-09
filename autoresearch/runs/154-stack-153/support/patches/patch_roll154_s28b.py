"""(154) section 28b: the rolling-freeze degrade check judges the writer only after its first full table.
Run 156's four-hour (full-14400-156safe-20261104-01-01, 2026-11-04 21:58Z) degraded 16 s after the first freeze: the
check read 2.4 GB written in ~12 s of busy time (0.195 GB/s; the writer's start) and projected a stream end of 13,873 s
past the 13,857 s backbone stop, so tables 2..16 froze at once at progress 0.817; the writer then measured
1.07-1.22 GB/s per table. With this patch rank 0 judges only once table 1 is written (self.table_s non-empty), so the
measured rate covers at least one whole table. A slow writer loses nothing by the wait: while it is behind schedule it
never idles, so freezing earlier would not end the stream sooner; the section-26/27/29 force_stop rule is unchanged."""
import hashlib, sys
p = sys.argv[1]; s = open(p).read()
assert "section 28b" not in s, "section 28b already applied"
def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90]); s = s.replace(old, new)
rep('''        busy = self._busy154()
        if busy < R154_ROLL_JUDGE:
            return 0
''', '''        busy = self._busy154()
        if busy < R154_ROLL_JUDGE or not self.table_s:   # (154) section 28b: only after the first full table
            return 0
''')
open(p, "w").write(s); print(hashlib.sha256(s.encode()).hexdigest())
