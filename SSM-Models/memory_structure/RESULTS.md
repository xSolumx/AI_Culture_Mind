# What the learner discovered about memory

**Research author and maintainer** — Hayden Austin · 18 December 2026 · WSL · RTX 2070 SUPER · PyTorch 2.10.0+cu126

[How to run the model](README.md) · [Path-following results](PATH_RESULTS.md) · [Original endpoint compiler](../experiments/ENDPOINT_MANIFOLD_COMPILER_RESULTS.md) · [Earlier fixed-cardinality experiment](../experiments/SPIN8_STATE_ONLY_COMPILER_RESULTS.md)

## What worked

A model trained only on answers to retrieval questions learned that different operation strings could refer to the same address. It received the record boundaries and a compositional model of the operations. The compiler supplied algebraic checks. It discovered six or eight states without receiving that count. Each training run used a single hidden system, and each new system required retraining.

The [first protocol](PROTOCOL.md) used the quaternion group Q8, the eight symmetries of a square D4 and the six permutations of three objects S3. Each was presented via four anonymous operation symbols with a new permutation per seed. Both models used 113 trainable parameters. Each trained on 102,400 examples with five writes, repeated values, an option to answer missing and keys of one to four operations. No target address, inverse pair, number of states or matching record index entered the training loss. The three-view model computes three times as many matrix entries. Equal parameter count is not equal work.

## Which rule made the difference?

Suppose the learned comparator calls A and B equal, B and C equal, but A and C different. No exact address table can satisfy all three. The first method compares the set of strings A matches with the set B matches. Their overlap score is twice the number shared, divided by the sum of the two list sizes. The compiler calls them equal only above 50%. It checks the whole proposed relation again and rejects contradictions. We chose this rule after the development runs. The weights do not change during compilation.

One [real example](artifacts/retrieval_sm75.json) is D4 seed 3251. Pure Spin judged `012` and `2121` different. They matched 41 and 39 short strings respectively, with 38 shared. The score was 76/80 or **95%**. They received the same compiled address, which the hidden table independently confirmed. The comparison changed seven unordered pairs on that seed.

| Exact recovery, first three seeds in each world | Three views | One view |
|---|---:|---:|
| Untrained with overlap | 0/9 | 0/9 |
| Learned pairwise choices alone | 8/9 | 1/9 |
| Overlap plus consistency checks | **9/9** | **9/9** |
| Of which Q8, D4, S3 | 3, 3, 3 | 3, 3, 3 |

[All weights and tables](artifacts/addresses_sm75.json) were saved before [checking learned state graphs](audit.py). Every labeled transition had to agree with the hidden graph under a single bijection starting at the empty string. A matching state count alone was insufficient. The [post-hoc margin analysis](artifacts/margins_sm75.json) found a maximum overlap of 0.19048 for different addresses and a minimum of 0.71698 for identical ones across the first cohort. The reference table was used to diagnose the gap after the decision.

## New words and changed histories

The first audit used eight writes, competing names with shared endings and fresh operation strings. Swapping the last two operations of one write changed its address. That exposed an earlier value or made the correct response missing. The [updated record replay](artifacts/retrieval_framed_sm75.json) reproduced every original score. Each row pools 864 questions across nine systems per architecture.

| Operations per key | Three views before compiling | One view before compiling | Each compiled model |
|---|---:|---:|---:|
| 7 | 836 | 789 | 864 |
| 16 | 528 | 545 | 864 |
| 63 | 202 | 310 | 864 |
| 256 | 144 | 164 | 864 |
| 1,024 | 144 | 145 | 864 |
| 4,096 | 144 | 144 | 864 |
| 16,384 | Unmeasured | Unmeasured | 864 |

The 144 correct uncompiled Spin answers at 4,096 were all absences. Each compiled model scored **6,048/6,048**, including 3,024/3,024 complete intervention pairs. Each covered 2,016 genuine overwrites and 1,008 absent answers. Literal matching got 1,009 answers and name-only lookup 369. Neither solved a full intervention pair.

Reversing every operation string scored 4,616/6,048. It preserved all Q8 answers because reversal in that presentation induces a consistent relabeling. D4 also scored perfectly on this particular paired test despite failing the full reversed graph check. S3 scored 584/2,016. A high score on this particular intervention can conceal an incorrect general relation.

The long strings are **instructions to compute an address**. A 16,384-operation string does not represent 16,384 stored facts. Execution uses a finite integer table plus an explicit store. The neural model never had reliable raw long-range recall on this task.

## Remove the hand-chosen overlap rule

The [follow-up](FOLLOWUP.md) enumerated every consistent nontrivial partition attainable with a single threshold on the learned action similarity. It ignored the learned cutoff at compilation. The [search](infer.py) accepts only one possible table. The [record](artifacts/partitions_sm75.json) separates retrospective and fresh seeds. A later [answer replay](artifacts/replay_sm75.json) rejected candidates contradicted by even one original training answer. It never requested a new answer.

| Exact system recovered | First Spin | First vector | Fresh Spin | Fresh vector |
|---|---:|---:|---:|---:|
| Trained cutoff | 8/9 | 1/9 | 7/9 | 5/9 |
| Unique direct partition | 9/9 | 3/9 | 8/9 | 4/9 |
| Direct candidates after answer replay | 9/9 | 3/9 | 9/9 | 6/9 |
| Original overlap method | 9/9 | 9/9 | 9/9 | 9/9 |

On the fresh seeds, the direct search found both a six-state S3 system and a two-state quotient in three cases. For Spin seed 3413, the two-state interpretation contradicted the second observed answer and 58,655 of 102,400 overall. The six-state interpretation contradicted none. Two single-view ambiguities resolved within four examples. Replay cannot create a candidate when no consistent table exists.

This is evidence that the learned Spin similarity sometimes separates addresses more cleanly. The strongest overlap method removes the difference in final accuracy. The small number of distinct tasks and the extra work per Spin operation limit the conclusion.

## Learning which value to retrieve

In the [order experiment](ORDER_PROTOCOL.md) a query bit meant either oldest or newest, with the assignment varied across runs. Two possible read directions were built in. The model learned the bit meanings and address equivalence jointly from the returned value. The direction changes reads from stored history. The model does not learn to physically erase a record.

All nine models recovered the graph and both symbol meanings. The [initial execution](artifacts/order_sm75.json) scored 3,454/3,456 and passed 8/9 complete runs. Both misses on D4 seed 3527 came from one absent query asked in both directions. In the old format a query beginning with the delimiter, name 7 and address 7 could hit a longer name beginning with 7,7. The following address byte was returned as the value. Any repeated byte, including 1, could trigger that bug. Six was the old maximum comparison width and seven happened to be the colliding data byte.

The fix requires a complete seven-byte key with a unique start marker and an explicit name length. The [regression tests](test_memory.py) include all 3,600 ordered pairs formed from binary names of lengths one to four and binary addresses. The [corrected replay](artifacts/order_framed_sm75.json) got **3,456/3,456** and all 576 direction-sensitive pairs. Always selecting either end scored 2,880/3,456. The replay used the same weights and the same evaluation examples. Keep the original 8/9 as the prospective result.

An [additional test](artifacts/stress_sm75.json) moved the matching records to random positions, varied the number of writes over 1, 7, 31, 127 and 511, and used strings of length 5 to 31. The same saved systems answered 8,640/8,640 queries, including 2,880 absences and 2,304 pairs requiring different answers. The explicit memory stores up to 511 eight-byte records plus a seven-byte query. The test supplies name boundaries and uses a reserved last byte for deliberately absent names.

## What to take from Shakespeare

The separate [Shakespeare-only test](SHAKESPEARE_PROTOCOL.md) left the existing Duet backbone and original selector frozen. We compared four ways of adjusting its decision to copy a byte after a repeated suffix. At each occurrence, the model could look at the four bytes immediately before the suffix. Three original seeds, identical batches and reused validation passages. No synthetic checkpoint or example entered the language experiment. No test data was used for this study.

| Mean validation bits per byte, lower is better | 256-byte windows | 4,096-byte windows |
|---|---:|---:|
| Original selector | 1.967243 | 1.920716 |
| Adjust copy bias alone | 1.966793 | 1.919985 |
| Count exact preceding byte matches | 1.966554 | 1.919737 |
| One learned rotation view | **1.966172** | **1.919243** |
| Three Spin views | 1.966229 | 1.919271 |

The [saved measurements](artifacts/context_sm75.json) show very small differences. Spin lost to the one-view control on two seeds at both lengths and worsened the original 4K score on seed 3137. It failed the stated advantage criterion. Keep the [existing Duet evidence](../pure_f4_delta_ssm_v1_3/TREFOIL_RESULTS.md) separate. This was a copy diagnostic. There is no support here for choosing Spin as the main architecture for prose, factual knowledge or general reasoning. No production decoder or default model changed.

## Evidence trail

The first plan is at `5044cd4`, its training implementation at `9172a12`, the direct partition plan at `58474da`, the order plan at `8a52f07`, the original order execution at `198f90a`, the corrected replay at `42a5313` and the Shakespeare plan at `6f120f2`. Artifacts include source digests normalized to LF and relevant parent digests. The path-following experiment has its [own ledger](PATH_RESULTS.md).
