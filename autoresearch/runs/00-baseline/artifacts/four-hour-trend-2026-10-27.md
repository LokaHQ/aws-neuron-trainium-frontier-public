# Four-hour trend

The collaborator asked on date withheld for a close look at the trend in our results. This note covers the line's four-hour runs since run 87, all scored locally with both pinned scorers, plus the official scores we know. The numbers come from [support/four_hour_trend_2026_10_27.py](../support/four_hour_trend_2026_10_27.py) and are stored in [four-hour-trend-2026-10-27.json](four-hour-trend-2026-10-27.json). The composite uses the board fit of date withheld (0.981418·BPB − 1.447862·CORE − 0.128201).

## Local four-hour results

| Run | Updates | BPB | CORE | 19-task share | Composite | Train loss − 103, updates 16k–18k |
|---|---|---|---|---|---|---|
| 87 hostmem-out | 19,059 | 0.714920 | 0.2919 | 0.2850 | 0.1509 | +0.0189 |
| 90 depth 20 | 16,119 | 0.721094 | 0.2866 | 0.2737 | 0.1645 | −0.0131 |
| 92 engram-unet | 18,220 | 0.715222 | 0.2998 | 0.2908 | 0.1396 | +0.0039 |
| 94 count memory | 18,203 | 0.713720 | 0.2972 | 0.2901 | 0.1419 | −0.0213 |
| 95 count gate | 17,922 | 0.713951 | 0.2916 | 0.2863 | 0.1503 | −0.0075 |
| 96 output memory | 17,551 | 0.716845 | 0.2915 | 0.2813 | 0.1533 | +0.0021 |
| 97 OM scale + layouts | 17,808 | 0.716414 | 0.3006 | 0.2796 | 0.1397 | −0.0149 |
| 99 Q&A layouts | 17,721 | 0.717588 | 0.3028 | 0.2868 | 0.1376 | −0.0225 |
| 100 width 1024 | 26,806 | 0.740458 | 0.2483 | 0.2462 | 0.2389 | (other shape) |
| 101 2048 × 10 | 17,377 | 0.735963 | 0.2859 | 0.2607 | 0.1801 | (other shape) |
| 103 layouts, no OM | 18,721 | 0.715926 | 0.3023 | 0.2881 | 0.1368 | 0 |
| 106 count + canon on 103 | 18,206 | 0.715815 | 0.2932 | 0.2851 | 0.1498 | −0.0379 |

## What the trend shows

1. **A five-day plateau.** Since run 87 (date withheld), nine runs on the 19×1536 line all land between 0.7137 and 0.7176 BPB. Their composites span 0.137–0.153. One run's CORE SD is about 0.004 (about 0.006 in composite), so none of these runs is clearly better than the others. The two other shapes (100 and 101) were worse.
2. **The stable CORE tasks have not moved.** Across those nine runs:

   | Task | Centered result |
   |---|---|
   | hellaswag | 0.448–0.455 |
   | lambada_openai | 0.463–0.489 |
   | arc_easy | 0.599–0.636 |
   | jeopardy | 0.201–0.217 |
   | squad | 0.433–0.484 |

   The CORE differences live in boolq, commonsense_qa, dyck, winograd and agi_eval_lsat_ar, the tasks that also carry the run-to-run noise ([date withheld spread](core-task-spread-2026-10-25.json)).
3. **Training loss has stopped predicting held-out BPB on this line.** At matched updates, the nine runs' training-loss gaps against run 103 range from −0.038 to +0.019, while their BPB gaps stay between −0.0022 and +0.0017.
   - Runs 97–106 train on re-laid text, so the clean comparisons are pairs trained on the same text.
   - Run 106 against run 103 is the clearest case. Its lead grew steadily, from −0.0035 (updates 0–2k) through −0.023 (8k–10k, before the cooldown that starts near update 9,000) to −0.040 at the end. Its BPB still came out −0.0001.
   - This is not a schedule artifact. The schedule's `lrm` is equal at matched updates (for example 0.173 at update 16,000 in both runs).
   - Within run 92's text, the leads and the BPB changes were:

     | Run | Training-loss lead over 92 | BPB change |
     |---|---|---|
     | 94 | −0.025 | −0.0015 |
     | 95 | −0.010 | −0.0013 |
     | 96 | −0.0065 | +0.0016 |

   - Memory mechanisms exploit repeats inside the training stream, which the held-out text lacks.
4. **Local scores transfer, with a CORE offset.**

   | Run | Local BPB / CORE | Official BPB / CORE |
   |---|---|---|
   | 92 | 0.715222 / 0.2998 | 0.7151 / — |
   | 99 | 0.717588 / 0.3028 | 0.718168 / 0.2924 |
   | 103 | 0.715926 / 0.3023 | 0.715791 / 0.2997 |

   Official BPB matches local within 0.0006. Official CORE runs 0.0026–0.0104 below local.
5. **Officially we moved little.**

   | Date | Entry | Composite |
   |---|---|---|
   | date withheld | 75 | 0.1490 |
   | date withheld | 99 | 0.1533 |
   | date withheld | 103 | 0.1403 |

   The board moved more over the same days. Bagers gained +0.018 CORE at the same size. Fourth place (Eldrun, 0.1119) is 0.028 ahead of us, about five composite noise SDs.

## Implications

- Decide memory and data changes on held-out BPB at matched updates (a live-weight checkpoint with both scorers against a matched control), never on training loss. Four-hour runs are for candidates that show a held-out gain.
- More of the same line is unlikely to close a five-SD gap. The open question on the memory side is capacity in the form the leaders use (87–147B stored parameters against our 35B): [run 111](../../111-heads24-109/report.md)'s 24 heads, whose held-out control `onebyte-s01` is still to run. On the backbone side, what is left is speed and conditional capacity:
  - the profile `prof109-01`;
  - the MoE, now run 113 (`113-moe-fast-104`, the collaborating session's directory).
