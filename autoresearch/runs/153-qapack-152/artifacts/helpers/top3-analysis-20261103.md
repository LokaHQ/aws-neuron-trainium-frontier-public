# Top-three analysis (, CPU only)

Goal set by the user: composite < 0.025 under the board fit composite = 0.97425·BPB − 1.36722·CORE − 0.12146
(maximum residual 2.5e-9 over the 10 entries of the time withheld snapshot). For example BPB 0.683 with CORE 0.381 gives
0.0230, BPB 0.685 with CORE 0.380 gives 0.0264, and BPB 0.685 needs CORE >= 0.3812 to get below 0.025.

## The board's histories (every snapshot in our artifacts)

| Team | Step | BPB | CORE | params | ckpt |
|---|---|---|---|---|---|
| shiv | 10-15 sub-92ef1d1b | 0.6820 | 0.3629 | 117.0 B | 119.7 GB |
| shiv | 10-22 sub-0391ed0b | 0.6734 | 0.3666 | 117.0 B | 120.8 GB |
| shiv | **10-30 sub-0b3faebd (1st)** | **0.6829 (+0.0095)** | **0.3870 (+0.0204)** | 117.0 B | 120.8 GB |
| Bagers | 10-27 sub-429f0f77 | 0.7022 | 0.3364 | 104.0 B | 210.8 GB (bf16) |
| Bagers | 10-29 sub-a00e2e21 | **0.6886 (−0.0136)** | **0.3710 (+0.0346)** | 104.1 B | 211.3 GB (+0.5 GB non-param) |
| Bagers | 10-29 sub-d7ad6232 | 0.6841 | 0.3739 | 213.7 B | 217.8 GB (fp8) |
| Bagers | **11-02 sub-302b1d4d (2nd)** | 0.6790 | 0.3789 | 213.7 B | 217.8 GB |
| Next Token | 10-28 sub-0e561fd9 | 0.6948 | 0.3203 | 11.5 B | 13.3 GB |
| Next Token | **11-02 sub-b5954ad5 (3rd)** | **0.6825 (−0.0123)** | **0.3785 (+0.0582)** | 78.4 B | 80.4 GB |
| Them Bones | 11-01 sub-52a8822e (4th) | 0.6694 | 0.3469 | 146.5 B | 156.9 GB |
| us | f2 local four-hour | 0.6959 | 0.3586 | 207 B | 210.7 GB |

## Readings

1. **Tables are not what separates us.** Ours are the second largest (206 B fp8). Next Token is 0.013 better with 78 B,
   and table slopes on the board are flat: about −0.0045 BPB per doubling for Next Token and Bagers, and −0.0015 for us.
2. **Backbones look similar in size.** Checkpoint bytes minus parameter count, i.e. 3 extra bytes per fp32 backbone
   parameter plus stored data: Them Bones ~0.7 B backbone, Next Token ~0.65 B, shiv and Bagers ~1 B plus ~1 GiB stored
   (our design class), and us 0.87 B plus 1 GiB. Their BPB edge with smaller tables therefore comes from training or
   architecture on the backbone side: tokens/s, optimizer, schedule, block design. The API does not expose it.
3. **The big CORE moves happened at constant model size, i.e. from recipe:**
   - shiv's last submission paid +0.0095 BPB for +0.020 CORE. That is the signature of a data-mix or format change:
     more benchmark-format or high-quality text helps CORE and costs held-out web BPB.
   - Bagers gained −0.0136 BPB and +0.035 CORE in one step, with +0.5 GB of non-parameter bytes. That is consistent
     with adding an n-gram/output store like ours (−0.005 BPB in our hands) together with format work.
   - Next Token's +0.058 CORE came together with 7x more parameters.
4. **CORE vs BPB:** at the leaders' BPB (0.679-0.683), our own lane-era trend predicts CORE ~0.366-0.372. They are
   at 0.379-0.387, so ~0.01-0.015 of their CORE edge is recipe on top of BPB.

## Implications for "composite < 0.025"

From f2 (0.6959 / 0.3586, composite ~0.066 local), < 0.025 needs about −0.011 BPB **and** +0.020 CORE together
(or −0.020 BPB with +0.013 CORE). No measured lever in our record is that large. The four that came close in the past
were step changes in the model (host tables −0.033, store v2 −0.005, 16 heads −0.008) or in the format lanes (+0.04
CORE in run 119). The traces of the f2b four-hour checkpoint (all 22 tasks, paired with r148 and r119) are the next
input. They show which tasks still fail on format, i.e. fixable by recipe, and which fail on knowledge, i.e. BPB-bound.
