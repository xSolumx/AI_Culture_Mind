# Does learned retrieval improve Shakespeare dialogue?

19 December 2026 · [Run the models](README.md) · [Parent study](../EXTENDED.md) · [Evaluation code](score.py) · [Evidence checks](verify.py)

**The model predicts real replies better on all three seeds.** Most of the improvement in whole-text loss comes from recalling speaker labels. Removing those labels still leaves a smaller, consistent gain. Allowing retrieval across different final bytes accounts for only a fraction of that gain. The stronger predictor can get trapped in a word loop during generation.

## Research log

1. The [literature review and protocol](PLAN.md) preceded implementation. [Continuous caches](https://arxiv.org/abs/1612.04426) and [Pointer Sentinel](https://arxiv.org/abs/1609.07843) provide the precedent for hidden-state retrieval and an explicit option to abstain. [Character-level copying](https://aclanthology.org/P17-1137/) made proper names an important confound. The prior [context test](../artifacts/context.json) gave a strong exact-suffix baseline.
2. After the [first validation](artifacts/validation.json), the pointer had trouble when no suffix candidate was correct. [Lexical overlap in kNN language models](https://arxiv.org/abs/2210.15859) suggested caution about interpreting gains as semantic. The [amendment](ERROR_PLAN.md) added a second read based on earlier prediction errors, motivated by [dynamic evaluation](https://arxiv.org/abs/1709.07432). Here model weights stay fixed at evaluation.
3. On [validation](artifacts/validation_errors.json), signed correction improved both non-header and real-reply loss over the learned pointer. The [decision](DECISION.md) retained both, the fixed control and interventions before scoring test. This is the same chronological Tiny Shakespeare split used in earlier work. It cannot serve as a fresh replication.
4. After examining [free continuations](artifacts/generation.json), we added a [separate validation experiment](TURNS_PLAN.md) on turn-taking and repetition. A further [audit](audit.py) checks both speaker identities and where top-byte changes helped. Both follow-ups are exploratory. No speaker policy enters the registered comparison.

Training used Shakespeare alone. Starting with the same three 6,000-step networks and suffix selectors, we froze both and fitted readouts on 224 sampled 2,048-byte training histories per seed. Each fit used 900 updates with four histories and 128 queries each, or 460,800 query draws with reuse. The fixed orthogonal projection still learns 391 controls. Learning the projection brings the pointer to 6,535 trainable weights. The full model adds 6,147 more and a second training pass through the same schedule. This comparison does not equalize additional training or decoding cost. Seeds were 3109, 3119 and 3137.

## What changed on the page

[Per-seed test results and paired replies](artifacts/test_errors.json). Loss is bits per byte, lower is better. Each seed saw the same 53,248 targets in complete 4,096-byte windows. Mean loss outside detected names and colons covers 49,184 targets, including punctuation and formatting. The header pattern can miss unconventional labels.

| Memory | All | Outside headers | Headers | Real reply | Margin | Real preferred / 1,395 |
|---|---:|---:|---:|---:|---:|---:|
| Bare network | 2.14694 | 1.98571 | 4.09819 | 2.03886 | 0.00150 | 732 |
| Exact suffixes | 1.99599 | 1.95988 | 2.43303 | 2.00443 | 0.02421 | 858 |
| Fixed projection | 1.89912 | 1.94540 | 1.33908 | 1.98455 | 0.04021 | 910 |
| Learned pointer, same last byte only | 1.88900 | 1.94195 | 1.24818 | 1.98041 | 0.04358 | 912 |
| Learned pointer | 1.88875 | 1.94165 | 1.24857 | 1.98020 | 0.04358 | 916 |
| Both reads restricted to same last byte | 1.88286 | 1.93952 | 1.19712 | 1.97775 | 0.04759 | 927 |
| Only correction restricted | 1.88259 | 1.93921 | 1.19736 | 1.97754 | 0.04759 | 923 |
| Pointer plus correction | **1.88094** | **1.93744** | 1.19717 | **1.97591** | **0.04810** | 920 |

**Reply test.** For each of 465 replies, compare the loss of the same first 12–64 bytes after the real 512-byte history and after another history ending with the same speaker label at least 640 bytes away. Prefer an earlier distractor if available. A positive margin means the real history makes the reply more likely. The 1,395 scores reuse the same 465 replies across seeds. They are dependent observations.

- The full model preferred the real history 307, 306 and 307 times versus 289, 281 and 288 with exact retrieval. Across seeds, 112 preferences changed in its favor and 50 against. Mean margin almost doubled. Both registered language and reply criteria passed.
- The [post hoc subset](artifacts/audit.json) holds the preceding speaker fixed too. Preference rose from 336/540 to 372/540 on 180 replies across three seeds. Topic words and other local cues can still distinguish the passages. This test does not establish an understanding of motives or plot.
- On 256-byte windows the exact, learned and corrected models scored 2.13242, 2.10926 and 2.10787 overall. Outside headers they scored 1.99034, 1.98351 and 1.98270.

## How much did the keys discover?

**Header reuse explains about 82% of the aggregate loss reduction** from exact to corrected. The 4,064 header targets improved by 1.23587 bits each, while the other 49,184 improved by 0.02244. The fixed projection already captures much of the gain. Fitting the projection improved non-header loss over fixed on every seed.

The learned pointer assigned 10.56% of probability mass to past successors on average. Only 0.186 percentage points went to sources with a different final byte. Forbidding those sources increased non-header loss by 0.00030 for the pointer alone and by 0.00208 for the full system. The latter accounts for about 9% of the non-header gain over exact. Restricting both reads actually won seven more paired replies. The evidence supports a small predictive benefit from cross-ending access. It does not establish that this access drove the dialogue preference gain.

[Selected extremes, seed 3109](artifacts/audit.json) show both outcomes. After “make merry withal?” the pointer used a previous “spoken withal.” to anticipate a newline, gaining 0.480 bits over the restricted pointer. After “Prithee, p” it retrieved the uppercase P in “Prithee” and promoted r when the next byte was e, losing 0.683 bits. These examples were selected by effect size.

**Failure on novel continuations.** At the 28,322 non-header positions per seed where none of the original six candidates contained the answer, exact retrieval scored 2.67994 and the corrected model 2.70643, both worse than the bare network's 2.63298. The corrected model fixed 663 top-byte mistakes and introduced 1,416 relative to exact across seeds. The answer defines this subset retrospectively. An online abstention policy cannot use that label at inference.

## Free dialogue

[All test samples](artifacts/generation.json) use eight evenly spaced 512-byte prompts ending at real speaker headers, three seeds, paired random draws, temperature 0.85 and 384 generated bytes per sample. Exact, pointer and corrected emitted 58/60, 49/64 and 41/51 speaker labels absent from the prompt. Repeated four-word sequences rose from 0/1,728 to 8/1,694 and 27/1,715. One corrected continuation repeated “cold” over twenty times. A good likelihood score can coexist with a bad scene.

The separate [speaker scorer](turns.py) fits 12 shared coefficients on 6,189 training transitions with a choice among distinct labels from the last eight turns plus an open class. On [427 validation transitions](artifacts/turns.json), it predicted 269 correctly against 265 for the alternation heuristic and 5 for recency. Mean negative log likelihood in nats was 0.955, 1.051 and 1.601 respectively. The open class means that the next label is outside the list. It does not identify the new speaker.

[Validation generations](artifacts/directed.json) use the same sampling design on different prompts. Guidance combines explicit speaker selection and a repetition guard. At a blank line the scorer may supply a label, feeding each byte through the decoder. At word boundaries the guard suppresses initials that would repeat a prior continuation of the last two words. It can suppress legitimate words sharing that initial. We did not separate the effects of the two interventions.

| Decoder | Labels seen in prompt | Explicit label choices / opportunities | Repeated four-word sequences | Median seconds / 384 bytes |
|---|---:|---:|---:|---:|
| Exact | 1/64 | — | 0/1,734 | 0.0835 |
| Exact guided | 44/65 | 52/69 | 0/1,730 | 0.1060 |
| Corrected | 33/60 | — | 58/1,749 | 0.0939 |
| Corrected guided | 57/64 | 49/67 | 0/1,725 | 0.1289 |

Choices can be truncated at the generation limit. Legitimate entrances count as outside the prompt. The guided model still produces lines such as “And therefore I must be loss your lordship”. More consistent casting and fewer loops leave grammar and narrative coherence unresolved.

## Cost on the RTX 2070 SUPER

[Raw timings and parity](artifacts/timing.json) · [Triton cache](stream.py) · [Benchmark](timing.py). WSL, PyTorch 2.9.0+cu128, SM75, FP32, batch one. Median of three seed medians, nine trials of 128 steps after warmup. The 4,032-byte prefix crosses the 4,096-entry ring boundary during decoding. Greedy times exclude prefill and graph capture. State counts the tracked streaming tensors, excluding weights and allocator overhead.

| Memory | Greedy ms/byte at 512 | Greedy ms/byte at 4,032 | Fixed input ms/byte at 4,032 | Eager forward ms at 4,032 | State bytes |
|---|---:|---:|---:|---:|---:|
| Exact | 0.08525 | 0.08531 | 0.07682 | 76.53 | 85,020 |
| Learned | 0.09896 | 0.09629 | 0.09175 | 85.35 | 644,260 |
| Corrected | 0.10899 | 0.11090 | 0.09992 | 93.28 | 5,362,980 |

The full and incremental predictions agreed on the top byte at all 129 positions in each of 18 traces. Maximum absolute log-probability difference was under 0.0001. The pointer adds about 13% greedy latency at the long prefix, correction about 30% over exact. For interactive use the pointer alone is the better cost tradeoff. The next experiment should learn when to abstain using only visible context, and test replies with matched lexical overlap on fresh material before claiming deeper coherence.
