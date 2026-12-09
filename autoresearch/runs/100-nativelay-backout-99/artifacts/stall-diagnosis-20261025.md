# Stall diagnosis

Symptom: probes probe-1800-02 (width 1536) and probe-1800-03 (width 1024) stalled on ~20% / ~17% of sampled updates (about 2 s each) from
update ~580 on, at the same update numbers in both widths (10 of 14 stalls shared; chance 2.4), with zero device-allocation
failures at 1024. Run 99 had 2 stalls in 1,763 samples.

Cause: the first version of the run 100 packer (support/profile_loader100.py, before/after below). Waiting re-laid bundles were
retried on every loader iteration with a fresh tokenizer encode each time (prepare.Tokenizer.encode starts a thread pool per
call: 589k encodes and 1.46M thread starts in 1,500 updates, 637 s of 739 s) and every item was offered one placement point per
iteration. Once the waiting set was large each iteration cost 3-4.7 s, longer than the ~4.3 s the device needs for the five
updates one iteration feeds, so the training waited. Native blocks barely reached the stream.

Fix: every item is encoded once in one batched call per iteration, waits with its token count in a ready queue, and is placed after
every document at the current row position if it fits (integer comparison). Measured on the same four ranks:

| Loader, 1,500 updates, simulated ranks 5/11/23/40 | before | after |
| --- | ---: | ---: |
| total time | 739-838 s | about 84 s |
| mean per update | 0.49-0.56 s | 0.056 s |
| updates over 0.5 s | 295-300 | 1 (the first) |
| time per 250 updates | 36 -> 190 s (growing) | 13-14 s (flat) |
| weighted tokens lost at row edges | not measured | 0 |

Quotas now fill: cloze 0.376%, ctxqa 0.375%, mc 0.39%, yn 0.40%, ctx_ext 0.30%, worked 0.20%, ctx_later 0.2% (supply), qa 0.18%.

Raw output (cProfile top functions, per-250-update sums, placed items):

```
Success	BEFORE rank 5
rank 5: 1500 updates, total 739.3s, mean 0.493s, median 0.0096s, max 4.00s; updates > 0.5s: 296 (total 720.8s) at [0, 65, 75, 80, 84, 89, 94, 101, 106, 110, 116, 121, 126, 130, 139, 145, 150, 154, 159, 164, 169, 174, 178, 183, 188, 193, 198, 201, 206, 211, 218
  updates 0-249: sum 35.2s, max 2.20s, >0.5s: 37
  updates 250-499: sum 71.7s, max 1.73s, >0.5s: 51
  updates 500-749: sum 110.1s, max 2.50s, >0.5s: 51
  updates 750-999: sum 154.1s, max 3.32s, >0.5s: 52
  updates 1000-1249: sum 177.4s, max 3.69s, >0.5s: 52
  updates 1250-1499: sum 190.8s, max 4.00s, >0.5s: 53
         374718870 function calls (361663492 primitive calls) in 739.350 seconds
AFTER rank 5
rank 5: 1500 updates, total 83.6s, mean 0.056s, median 0.0144s, max 2.18s; updates > 0.5s: 1 (total 2.2s) at [0]
  updates 0-249: sum 15.8s, max 2.18s, >0.5s: 1
  updates 250-499: sum 13.0s, max 0.27s, >0.5s: 0
  updates 500-749: sum 13.8s, max 0.29s, >0.5s: 0
  updates 750-999: sum 13.9s, max 0.27s, >0.5s: 0
  updates 1000-1249: sum 13.6s, max 0.37s, >0.5s: 0
  updates 1250-1499: sum 13.5s, max 0.26s, >0.5s: 0
         20164872 function calls (19700387 primitive calls) in 83.582 seconds
placed items / share of all tokens: {'brackets': (337, 0.081), 'cloze': (364, 0.376), 'ctx_ext': (313, 0.3), 'ctx_later': (92, 0.214), 'ctxqa': (360, 0.375), 'langid': (5, 0.001), 'mc': (1052, 0.395), 'qa': (350, 0.178), 'repeat': (108, 0.127), 'science_mc': (29, 0.021), 'worked': (936, 0.2), 'yn': (182, 0.402)}
weighted tokens zeroed at row edges: 0
BEFORE rank 11
rank 11: 1500 updates, total 838.5s, mean 0.559s, median 0.0095s, max 4.46s; updates > 0.5s: 300 (total 820.7s) at [0, 64, 71, 76, 87, 92, 97, 102, 107, 111, 115, 121, 126, 130, 135, 140, 144, 149, 154, 158, 162, 167, 172, 176, 181, 185, 189, 194, 199, 203, 20
  updates 0-249: sum 40.5s, max 1.96s, >0.5s: 40
  updates 250-499: sum 81.9s, max 2.01s, >0.5s: 53
  updates 500-749: sum 117.3s, max 2.91s, >0.5s: 49
  updates 750-999: sum 171.2s, max 3.72s, >0.5s: 52
  updates 1000-1249: sum 210.2s, max 4.09s, >0.5s: 54
  updates 1250-1499: sum 217.4s, max 4.46s, >0.5s: 52
         367091961 function calls (355009940 primitive calls) in 838.543 seconds
AFTER rank 11
rank 11: 1500 updates, total 84.8s, mean 0.057s, median 0.0125s, max 2.20s; updates > 0.5s: 1 (total 2.2s) at [0]
  updates 0-249: sum 16.7s, max 2.20s, >0.5s: 1
  updates 250-499: sum 13.0s, max 0.25s, >0.5s: 0
  updates 500-749: sum 14.1s, max 0.33s, >0.5s: 0
  updates 750-999: sum 13.4s, max 0.31s, >0.5s: 0
  updates 1000-1249: sum 14.1s, max 0.35s, >0.5s: 0
  updates 1250-1499: sum 13.4s, max 0.29s, >0.5s: 0
         20213850 function calls (19749366 primitive calls) in 84.832 seconds
placed items / share of all tokens: {'brackets': (338, 0.081), 'cloze': (377, 0.376), 'ctx_ext': (306, 0.301), 'ctx_later': (79, 0.179), 'ctxqa': (354, 0.375), 'langid': (1, 0.0), 'mc': (1243, 0.387), 'qa': (335, 0.183), 'repeat': (111, 0.126), 'science_mc': (41, 0.035), 'worked': (1022, 0.2), 'yn': (185, 0.401)}
weighted tokens zeroed at row edges: 0
BEFORE rank 23
rank 23: 1500 updates, total 770.6s, mean 0.514s, median 0.0097s, max 4.56s; updates > 0.5s: 297 (total 751.6s) at [0, 76, 84, 88, 97, 101, 105, 111, 116, 120, 125, 129, 134, 139, 143, 148, 153, 158, 164, 170, 174, 179, 184, 189, 193, 199, 205, 209, 214, 219, 
  updates 0-249: sum 38.2s, max 2.21s, >0.5s: 36
  updates 250-499: sum 86.2s, max 2.12s, >0.5s: 55
  updates 500-749: sum 113.0s, max 2.70s, >0.5s: 49
  updates 750-999: sum 155.5s, max 3.50s, >0.5s: 52
  updates 1000-1249: sum 185.9s, max 3.67s, >0.5s: 54
  updates 1250-1499: sum 191.7s, max 4.56s, >0.5s: 51
         387321493 function calls (373767681 primitive calls) in 770.669 seconds
AFTER rank 23
rank 23: 1500 updates, total 84.1s, mean 0.056s, median 0.0135s, max 2.22s; updates > 0.5s: 1 (total 2.2s) at [0]
  updates 0-249: sum 16.2s, max 2.22s, >0.5s: 1
  updates 250-499: sum 13.3s, max 0.25s, >0.5s: 0
  updates 500-749: sum 14.5s, max 0.29s, >0.5s: 0
  updates 750-999: sum 13.4s, max 0.38s, >0.5s: 0
  updates 1000-1249: sum 13.6s, max 0.26s, >0.5s: 0
  updates 1250-1499: sum 13.1s, max 0.24s, >0.5s: 0
         20435928 function calls (19965045 primitive calls) in 84.165 seconds
placed items / share of all tokens: {'brackets': (343, 0.082), 'cloze': (363, 0.376), 'ctx_ext': (312, 0.301), 'ctx_later': (79, 0.178), 'ctxqa': (351, 0.372), 'langid': (4, 0.001), 'mc': (1253, 0.372), 'qa': (358, 0.18), 'repeat': (104, 0.126), 'science_mc': (45, 0.041), 'worked': (970, 0.2), 'yn': (187, 0.4)}
weighted tokens zeroed at row edges: 0
BEFORE rank 40
rank 40: 1500 updates, total 780.3s, mean 0.520s, median 0.0095s, max 4.73s; updates > 0.5s: 295 (total 761.3s) at [0, 85, 89, 94, 99, 103, 109, 114, 119, 124, 127, 132, 137, 141, 145, 149, 154, 158, 163, 167, 171, 175, 181, 187, 191, 195, 200, 203, 207, 213, 
  updates 0-249: sum 36.2s, max 2.14s, >0.5s: 37
  updates 250-499: sum 76.1s, max 2.01s, >0.5s: 52
  updates 500-749: sum 106.4s, max 2.67s, >0.5s: 46
  updates 750-999: sum 167.3s, max 3.57s, >0.5s: 55
  updates 1000-1249: sum 190.7s, max 3.81s, >0.5s: 53
  updates 1250-1499: sum 203.6s, max 4.73s, >0.5s: 52
         395444722 function calls (381442580 primitive calls) in 780.329 seconds
AFTER rank 40
rank 40: 1500 updates, total 82.1s, mean 0.055s, median 0.0133s, max 2.09s; updates > 0.5s: 1 (total 2.1s) at [0]
  updates 0-249: sum 16.2s, max 2.09s, >0.5s: 1
  updates 250-499: sum 12.9s, max 0.25s, >0.5s: 0
  updates 500-749: sum 13.1s, max 0.40s, >0.5s: 0
  updates 750-999: sum 13.9s, max 0.40s, >0.5s: 0
  updates 1000-1249: sum 13.1s, max 0.25s, >0.5s: 0
  updates 1250-1499: sum 13.0s, max 0.26s, >0.5s: 0
         20654108 function calls (20181975 primitive calls) in 82.133 seconds
placed items / share of all tokens: {'brackets': (468, 0.107), 'cloze': (357, 0.375), 'ctx_ext': (312, 0.3), 'ctx_later': (78, 0.174), 'ctxqa': (359, 0.373), 'langid': (7, 0.002), 'mc': (1208, 0.399), 'qa': (329, 0.166), 'repeat': (106, 0.126), 'science_mc': (31, 0.024), 'worked': (936, 0.2), 'yn': (182, 0.402)}
weighted tokens zeroed at row edges: 0
TOPBEFORE
   Ordered by: cumulative time
   List reduced from 523 to 28 due to restriction <28>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
19730861/14665001  135.394    0.000  755.560    0.000 {method 'acquire' of '_thread.lock' objects}
110834/1500    0.027    0.000  739.314    0.493 {built-in method builtins.next}
     1500    0.006    0.000  739.311    0.493 /home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/100-nativelay-backout-99/train.py:13648(_stream_rows)
     1500    8.588    0.006  738.778    0.493 /home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/100-nativelay-backout-99/train.py:13369(_weighted_rows)
  1460665    5.337    0.000  736.898    0.001 /usr/lib/python3.12/threading.py:1115(join)
  1460665    5.131    0.000  710.414    0.000 /usr/lib/python3.12/threading.py:1153(_wait_for_tstate_lock)
   589467    5.782    0.000  644.879    0.001 /home/ubuntu/aws-neuron-trainium-frontier/prepare.py:396(encode)
   584402    2.352    0.000  637.173    0.001 /home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/100-nativelay-backout-99/train.py:13442(add_bundle)
   589467    2.158    0.000  636.475    0.001 /home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/00-baseline/out/probe/server-arrival-20261021-01/runtime-deps/tiktoken/core.py:164(e
   589467    1.198    0.000  629.444    0.001 /usr/lib/python3.12/concurrent/futures/_base.py:646(__exit__)
   589467    2.666    0.000  628.246    0.001 /usr/lib/python3.12/concurrent/futures/thread.py:219(shutdown)
	

```
