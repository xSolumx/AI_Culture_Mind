# Tiny Shakespeare recurrent hybrid

19 December 2026 · Before the first training run · RTX 2070 SUPER

The [copy-context test](../memory_structure/RESULTS.md#what-to-take-from-shakespeare) found no practical reason to compute Spin actions on local prose. The [previous student](../pure_f4_delta_ssm_v1_3/TREFOIL_RESULTS.md) and teacher-matched Mamba-3 are the references. Their test slice is already public within this project. This study is a replication on that split, with validation-only development. No generated examples or external text.

## Evidence considered before implementation

[Merity, Table 1](https://arxiv.org/pdf/1911.11423) reports 1.330, 1.076 and 1.068 enwik8 test bits per character with zero, one and four attention heads across a four-layer SHA-LSTM. Its single head was placed before the final recurrent layer. The runs were large, used different batch sizes and were not tuned separately. [AWD-LSTM](https://arxiv.org/pdf/1708.02182) supports dropout masks held fixed across time. [Griffin](https://arxiv.org/abs/2402.19427) and [Samba](https://arxiv.org/abs/2406.07522) also combine recurrence and bounded attention. These precedents do not establish an advantage on a million training bytes.

Test two cuDNN LSTM layers, then one 128-byte [grouped-query attention](https://arxiv.org/abs/2305.13245) layer and a gated feed-forward block. Share [input and output weights](https://arxiv.org/abs/1608.05859). The two LSTM states can encode ordered spelling and context before any retrieval. Train with dropout shared across time, AdamW and the [soft targets](https://arxiv.org/abs/1503.02531) already computed by the same kind of teacher as in the reference. This is a new combination for this repo. It is a nonlinear recurrent LM, distinct from a linear selective SSM.

## Decision

- Keep the historical 90/5/5 split, 256-byte resets, 3,000 steps of 8 × 256 targets, seeds 3109, 3119, 3137 and each seed's independent Shakespeare teacher. Check all input target and teacher digests. Aim for within 2% of Duet's 858,816 parameters. Architecture, optimization and objective differ. No FLOP match.
- Develop first on validation seed 3109. Keep all attempted runs. For the chosen configuration report all three final checkpoints, no per-seed picking. Evaluate a direct hard-target control and an attention ablation on the development seed. No test feedback for design.
- Primary success requires lower **mean test 256 bits per byte** than both reference students and a win on at least two seeds against each. Score every contiguous full window exactly once. Test 128 is secondary. State a speed win separately only if the median of seed medians for batch-one greedy decoding beats that reference on this GPU. Repeat the reference timings. Require cached versus full forward parity on real text. Report prefill and state cost.
- Compare any optional retrieval policy separately with the same policy available to competitors. No language score can establish reasoning or knowledge acquisition.
