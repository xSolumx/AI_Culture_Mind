# Selective retrieval improves prediction, with mixed evidence on dialogue

19 December 2026 · [Run the trained mode](README.md) · [Plan and literature](PLAN.md) · [Choice before test](DECISION.md) · [Previous study](../RESULTS.md)

**The main prediction criterion passed. The dialogue criterion failed.** The selected gate reduced the cost of overconfident copying on Tiny Shakespeare and three independently sourced plays. Whole-text scores improved on all twelve seed and dataset combinations. A single temperature fit explains much of the improvement in speech. The new gate provides little additional evidence that the model understands which reply belongs in an exchange.

## Research log

- The [prior audit](../artifacts/audit.json) showed that when all six suffix candidates missed, the pointer with signed correction lost 753 net correct top-byte predictions against exact suffixes. [Adaptive retrieval](https://arxiv.org/abs/2109.04212) and [similarity-dependent interpolation](https://arxiv.org/abs/2210.15859) suggested using model uncertainty and the actual change in predictions. [Temperature scaling](https://arxiv.org/abs/1706.04599) supplied a control that cannot change the most likely byte.
- We kept seeds 3109, 3119 and 3137 and froze all parent weights. A 19-parameter readout separately scales the backbone, copy contribution and signed correction. [All fits](artifacts/fit.json) use 32,768 targets per seed. The train-only control saw the first eight training windows. Other fits used the first eight validation windows, an additional calibration budget. We skipped one validation window and selected on the last four complete windows, 16,384 targets. Tiny Shakespeare test is a reused split. The outside plays were used exclusively for evaluation.
- The [selection](study.py) chose `cautious40`, with 1.4 times the fitting weight on non-header suffix misses. The last validation windows showed lower miss loss but 20 fewer correct top predictions than the previous corrected model. We kept that choice and added [matched training controls](artifacts/controls.json) before testing. The sampler's `trust` mode always uses the selected setting. The other settings remain benchmarks.
- The [independent evaluation](evaluate.py) used the [MIT plays](https://github.com/TheMITTech/shakespeare/tree/6b82db852c7322dd33e95db347f0ddfc812c6409) at a fixed revision. [Parsing](plays.py) combined joint speakers, dropped scene headings and unspoken directions, and checked all speech and numbered line anchors. Across 72,197 normalized 12-word windows of dialogue, none occurred in Tiny Shakespeare. Shorter expressions can recur.

## Language results

[Scores by seed, intervention and target subset](artifacts/evaluation.json). All losses are bits per byte. Lower is better. A miss is a non-header position where none of the six original suffixes supplies the correct byte. A miss can still be predictable from grammar or the learned memory. This grouping requires the answer and is used only for scoring and training weights. Outside-play means give each play equal weight. The 4,096-byte windows cover 53,248 Tiny Shakespeare targets and 409,600 across the other plays per seed.

| Readout | Tiny all | Tiny outside headers | Tiny misses | Plays all | Plays outside headers | Plays misses |
|---|---:|---:|---:|---:|---:|---:|
| Bare network | 2.14694 | 1.98571 | 2.63298 | 2.24857 | 2.02470 | 2.66434 |
| Exact suffixes | 1.99599 | 1.95988 | 2.67994 | 2.07105 | 1.99065 | 2.70941 |
| Pointer | 1.88875 | 1.94165 | 2.70578 | 1.95753 | 1.97231 | 2.73522 |
| Pointer with errors | 1.88094 | 1.93744 | 2.70643 | 1.94877 | 1.96799 | 2.73582 |
| Gate fitted on training text | 1.91731 | 1.93886 | 2.65722 | 1.99922 | 1.97363 | 2.68722 |
| Temperature only | 1.86563 | 1.92255 | 2.64713 | 1.92814 | 1.94983 | 2.67258 |
| Static coefficients | 1.85559 | 1.92400 | 2.66272 | 1.91517 | 1.95052 | 2.68788 |
| Base confidence only | 1.85410 | 1.92382 | 2.66274 | 1.91364 | 1.95035 | 2.68779 |
| All features, ordinary loss | 1.85325 | 1.92267 | 2.66205 | 1.91426 | 1.95028 | 2.68728 |
| All features, 1.15× misses | 1.85377 | 1.92218 | 2.65059 | 1.91524 | 1.94982 | 2.67564 |
| Static, 1.4× | 1.86247 | 1.92340 | 2.64113 | 1.92285 | 1.94962 | 2.66552 |
| Base confidence, 1.4× | 1.85932 | 1.92324 | 2.64047 | 1.91932 | 1.94952 | 2.66489 |
| **Selected gate, 1.4×** | **1.85627** | **1.92282** | **2.63552** | **1.91880** | **1.95064** | **2.66042** |
| Static, 2× | 1.88056 | 1.92636 | 2.62172 | 1.94324 | 1.95269 | 2.64556 |
| All features, 2× | 1.86677 | 1.92781 | 2.61155 | 1.93280 | 1.95633 | 2.63629 |

The selected gate traded some accuracy on familiar continuations for better predictions on misses. On Tiny Shakespeare it gave copy evidence a mean coefficient of 0.801 on misses, 0.873 on hits and 0.979 on headers. The average coefficient for signed correction on misses was 1.162. These are continuous weights. The gate can alter confidence while retaining both contributions.

- **Miss predictions.** Against the previous error model the selected gate fixed 330 top-byte errors and introduced 261 on Tiny Shakespeare, recovering 69 of the 753 net losses relative to exact retrieval. Across the three other plays it fixed 2,277 and introduced 2,162. The net changes by play were +99, +8 and +8 for Hamlet, Macbeth and Othello. For comparison, matched static coefficients lost 71 on Tiny Shakespeare and 702 on the plays. Doubling the miss weight recovered more misses but worsened average non-header loss.
- **All predictions.** Across the plays, aggregate non-header top accuracy was nearly flat with 4,782 gains and 4,797 losses. Improvements on headers accounted for all of the net increase in top accuracy. Mean loss outside headers improved over the prior model on all nine external runs, but temperature alone did slightly better. At 256-byte resets on Tiny Shakespeare, overall loss moved from 2.10787 to 2.06355 and non-header loss from 1.98270 to 1.96717.
- **Budget matters.** The gate fitted on in-sample training predictions failed to generalize as well. The selected score should not be used as a train-only record. Fitting a calibration layer to a historical validation slice is a different experiment.

## Can it tell which answer fits?

The original single-reply comparison increased from 920 to 940 genuine preferences out of 1,395 evaluations of 465 Tiny Shakespeare replies. The mean wrong-minus-real margin fell from 0.04810 to 0.04466. Genuine reply loss fell from 1.97591 to 1.95461.

The outside test pairs two 512-byte histories ending in the same ordered pair of speakers and assigns two real continuations either correctly or swapped. All 12–64 scored bytes of each reply come from one scene with its history. Histories are at least 640 bytes apart. The strict version requires that each word occurring in either reply be present in **both histories or neither**. Word order, counts, shorter fragments, punctuation and other cues can still differ. We sum the two mean per-byte losses. The margin is the swapped sum minus the genuine sum. Positive favors the authentic assignment.

| Strict comparison | Distinct pairs | Old wins / trials | Gate wins / trials | Old margin | Gate margin |
|---|---:|---:|---:|---:|---:|
| Hamlet | 53 | 83/159 | 84/159 | 0.03022 | 0.02836 |
| Macbeth | 15 | 30/45 | 32/45 | 0.02420 | 0.02119 |
| Othello | 63 | 118/189 | 121/189 | 0.07120 | 0.06317 |
| Equal play means | 131 total | 60.43% | 62.65% | 0.04187 | 0.03757 |

Each pair is reused across seeds. Pooled counts were 231 versus 237 wins in 393 trials, with 12 newly correct and 6 newly wrong. The [exploratory bootstrap](verify.py) resamples pairs within each play, keeping all three seeds together. Across 10,000 draws the central 95% range was −0.13 to +4.80 percentage points in win rate and −0.01009 to +0.00126 in margin. Pairs can share surrounding text, so this understates some dependencies. The margin fell on every play. The predefined discrimination criterion failed.

Matching only speakers produced 988 pairs with equal-play win rates of 68.25% and 68.07%. Restricting lexical overlap changes which replies qualify. Average reply length drops from 46.1 to 31.9 bytes, so the rate difference between the two tests cannot be attributed solely to words in common.

## Generation and speed

[Original paired prompt generations and latency](artifacts/bench.json) · [Outside play generations](artifacts/scenes.json). All generations used 384 bytes, temperature 0.85 and paired draws. The original 24 unguided samples per arm had 27 repeated four-word sequences with error memory, four with temperature scaling and four with the adaptive gate. A single loop drove much of the initial count.

After the primary evaluation, an [exploratory comparison](scenes.py) used six evenly spaced strict-pair prompts per play × three seeds, giving 54 generations per setting. No weights changed. The optional [turn policy](../turns.py) supplies names explicitly and blocks some repeated continuations.

| Setting | Emitted labels seen in prompt | Repeated four-word sequences | Repeated lines |
|---|---:|---:|---:|
| Error | 12/167 | 137/3,823 | 30 |
| Temperature | 7/155 | 34/3,734 | 4 |
| Gate | 31/132 | 41/3,689 | 8 |
| Error guided | 120/136 | 2/3,831 | 3 |
| Temperature guided | 123/140 | 0/3,751 | 2 |
| Gate guided | 118/127 | 0/3,733 | 0 |

In the last row the turn policy selected 120 names at 132 boundaries. Generated labels can be truncated or malformed. Novel speakers are sometimes legitimate. One guided Hamlet continuation still says “Stay, sir, if you heard you heard a man”. A four-word repetition counter misses short loops, and speaker continuity cannot certify coherent dialogue.

On the RTX 2070 SUPER, [one additional Triton kernel](stream.py) took greedy batch-one decoding from 0.10887 to 0.11189 ms/byte at a 512-byte prefix, and from 0.11062 to 0.11488 at 4,032 bytes. These are medians over three seed medians, nine timed runs of 128 steps each, excluding graph capture and prefill. Streaming state stayed at 5,362,980 bytes. Eager forward prefill at 4,032 bytes was 93.33 versus 93.54 ms. Across 18 traces including cache wrap, the top prediction always matched full evaluation and maximum log-probability drift stayed below 0.0001.

## Decision

Keep the gate optional. It makes a useful correction to overconfident retrieval. The main unresolved defect is poor sentence construction and response selection even when the cast is correct. The next training experiment should compare a turn-level objective against ordinary next-byte training with a matched calibration control. Reserve different plays for confirmation because the three here have now been examined.
