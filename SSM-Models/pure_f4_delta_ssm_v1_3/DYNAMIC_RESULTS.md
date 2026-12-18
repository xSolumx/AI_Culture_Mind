# Dynamic key discovery and compact Delta on SM75

**18 December 2026 · RTX 2070 SUPER · WSL Ubuntu · PyTorch 2.9.0+cu128 · mamba_ssm 2.3.2.post1**

The [Trefoil follow-up](TREFOIL_RESULTS.md) tests the selector on two
distilled architectures with Shakespeare-only calibration. It also adds
a [Triton copy step](trefoil_copy.py) and a [generation demo](trefoil_demo.py).

The four-layer Delta with learned suffix selection reached **2.40937 bits per
byte** on held-out Tiny Shakespeare. Official fused Mamba-2 with the same
selector averaged **2.45142**. Delta won all three paired seeds and used
12,741 bytes of streaming state. Mamba-2 trained and decoded faster.

The two-layer [compact model](PROTECTED_RESULTS.md) also improved with the
selector, from 2.73497 to 2.69895 on this test. It solved all 2,304 standard
4K queries with new keys and values. A [harder same-alphabet
probe](#where-retrieval-fails) exposed serious failures. Both models are
experiments. This result is specific to the data, optimizer, model sizes and
token budget below. The exceptional transport and v1.4 defaults are unchanged.

## Text results

The [initial protocol](DYNAMIC_PROTOCOL.md) used fresh training seeds 2903,
2917 and 2927. The [paired runner](dynamic_train.py) alternated order and
matched initial seeds, targets, AdamW schedule, clipping and validation
windows. The first quality gate **failed**. A follow-up applied the same
[G12 optimizer](../hybrid_memory_v1_4/optimizers.py) to both backbones.
See the [prior optimizer experiment](../hybrid_memory_v1_4/RESULTS.md)
for the motivation. Follow-up selection used validation. The
[confirmation plan](DYNAMIC_CONFIRMATION.md) was frozen before scoring the
chronological test split.

| Mean validation bits/byte, lower wins | Four-layer Delta | Official Mamba-2 |
|---|---:|---:|
| [AdamW](artifacts/dynamic_pair_sm75_2026-12-18.json) | 2.56178 | **2.40897** |
| [HarmonicMuonAdamW](artifacts/dynamic_harmonic_sm75_2026-12-18.json) | **2.32377** | 2.34437 |
| Same optimizer plus [selector](artifacts/dynamic_deep_sm75_2026-12-18.json) on [both](artifacts/dynamic_confirmation_sm75_2026-12-18.json) | **2.31010** | 2.33201 |

[Held-out scores and hashes](artifacts/dynamic_confirmation_sm75_2026-12-18.json)
cover 55,680 identical next-byte targets per model and seed. The
[evaluator](dynamic_confirm.py) resets state every 128 targets, scores
nonoverlapping segments and drops the last incomplete segment. These are
short-context language scores. The 4K retrieval experiments are separate.

| Test seed | Delta | Mamba-2 | Delta + selector | Mamba-2 + selector |
|---|---:|---:|---:|---:|
| 2903 | 2.41111 | 2.46040 | 2.39006 | 2.43621 |
| 2917 | 2.43558 | 2.47840 | 2.41579 | 2.45846 |
| 2927 | 2.44096 | 2.47207 | 2.42224 | 2.45958 |
| Mean | **2.42922** | 2.47029 | **2.40937** | 2.45142 |

The mean paired leads are 0.04107 and 0.04205 bpb. Both exceed the 0.01
criterion and all three paired differences favor Delta. The selector helps
both architectures by about 0.02 bpb. The lead already exists in the bare
models. Changing optimizer shifted validation much more than adding the
selector. Three training seeds on one corpus do not establish broad
superiority. Keep this test split closed for further tuning.

### What was matched

- Base training used 1,000 updates of 4 × 128 tokens, 512,000 targets,
  warmup to 0.003 over 40 steps and cosine decay to 0.0003. G12 uses
  PyTorch Muon on hidden matrices and AdamW variants elsewhere. Each model
  uses the same partition rule. Input, parameter and activation tensors
  use FP32. Optimizer and fused kernel internals use their native arithmetic.
- The [four-row Delta](model.py) has four layers at width 144, one update
  per step and 807,040 parameters. The [official fused baseline](../pure_spin_ssm_v1_2/mamba2_baseline.py)
  has two layers at width 224 and 808,176 parameters. The six-order selector
  adds 2,886 parameters to either. Delta uses the SM75 primitive with its
  right action disabled. No exceptional action is needed for these results.
- Both selectors were calibrated separately using the same training data
  and architecture. The [calibration routine](dynamic_eval.py) freezes
  each trained backbone and samples 98,304 training text targets plus
  768 length-64 synthetic examples. It trains on cached predictions for
  500 AdamW updates, sampling 768 eligible text positions and 48 synthetic
  queries per update. The selector uses only the next-byte loss. The bare
  scores exclude this additional training.
- G12 backbone runs averaged **53.60 seconds** for Delta versus **22.26**
  for Mamba-2 on the same GPU. Timing excludes warmup, validation and
  selector fitting. The experiment matches token count and closely matches
  parameter count. It does not match compute or elapsed time.

## Research log

The [previous pointer](PROTECTED_RESULTS.md#what-the-model-learned-to-retrieve)
gave each byte a trained slot. A key unseen in a record had no reliable
address. The new [dynamic memory](dynamic_keys.py) searches the stream itself.
For every suffix of length one through six, it retrieves the byte after the
latest earlier match within 4,096 positions. Raw byte history is capped at
4,101 bytes per stream, including the overlap required for a six-byte key.
Stable sorting of losslessly packed keys groups occurrences in causal order.
A one-token decode checks the current suffix against the rolling history.

The search is explicit. The model learns which length to use and how much
probability to assign to copying. It sees candidate scores, capped counts,
ages and neural confidence, without a learned address table or a task flag.
It can decline to copy. All weights and the forward rule are shared across
text and retrieval for a given checkpoint.

| Original compact seeds 2731, 2741, 2749 | Mean validation bpb | Correct 4K queries |
|---|---:|---:|
| Frozen text backbone alone | 2.59821 | 0 / 2,304 |
| [Longest suffix plus copy gate](artifacts/dynamic_compact_sm75_2026-12-18.json) | 2.57682 | 2,268 / 2,304 |
| [Learned choice of length](artifacts/dynamic_selector_sm75_2026-12-18.json) | **2.57058** | **2,304 / 2,304** |

A longer match can include incidental filler next to an old value. In the
first run all 36 misses at 4K were on overwritten keys. Offering all six
lengths fixed those failures on this development set. Validation improved
on every compact seed. The three new four-layer seeds got **2,303/2,304**
at 4K and **5,183/5,184** across 128, 256, 512, 1024, 2048 and 4096.
The compact selector got 5,184/5,184 across those lengths.

The [episode generator](dynamic_eval.py) draws two, four or eight live keys
per sequence. Each key is followed by its value, one key is overwritten,
and the last token completes the query. Two-byte keys share their final
byte. A one-byte lookup retrieves the latest changed key but misses every
untouched two-byte query. Standard episodes use disjoint key, value and
filler ranges, with key and value IDs held out from synthetic training.
The final policy sees only predictions and matching statistics. This is
address selection over exact byte strings. It does not demonstrate general
semantic retrieval or autonomous discovery of a record grammar.

## Where retrieval fails

[The stress test](dynamic_confirm.py) draws new 4K sequences with eight keys
and overlapping byte alphabets. Keys share a final byte. Every exact repeat,
including a later accidental match in filler, changes the correct answer.
Labels come from an independent brute-force search. No fitting followed
this probe. Counts are pooled across three seeds with 192 examples per row.

| Alphabet | Key bytes | Compact selector | Four-layer selector | Four-layer longest lookup |
|---|---:|---:|---:|---:|
| 64–127 | 2 | 76 | 55 | 185 |
| 64–127 | 3 | 57 | 22 | 190 |
| 64–127 | 4 | 49 | 14 | 189 |
| 160–223 | 2 | 192 | 153 | 189 |
| 160–223 | 3 | 78 | 53 | 191 |
| 160–223 | 4 | 37 | 26 | 191 |

The known-width lookup recovered all answers. The chosen mixture often
suppressed a useful candidate. New experiments should vary key length,
alphabet overlap and distractor density in training and reserve fresh
corpora and episode generators. The present results leave this open.

## SM75 runtime

[Batch-one eager measurements](artifacts/dynamic_runtime_sm75_2026-12-18.json)
use one checkpoint per model, a 4,096-byte prefill, 16 warmup and 64 timed
decode steps. [Graph replay](artifacts/dynamic_graph_sm75_2026-12-18.json)
uses a filled history, verifies 256 successive predictions against full
evaluation, then times five blocks of 256 one-byte updates. Medians exclude
sampling, graph setup and compilation. No top prediction changed. Maximum
absolute log-probability error was below 0.000012. All rows include the same
selector architecture. These are local measurements with timing variation.

| Model | Retained stream state | Eager prefill | Eager decode | CUDA graph decode |
|---|---:|---:|---:|---:|
| Compact two-layer | 9,861 B | 24.31 ms | 4.83 ms | 0.461 ms |
| Four-layer | 12,741 B | 30.81 ms | 8.56 ms | 0.607 ms |
| Mamba-2 | 485,381 B | 17.61 ms | 3.78 ms | 0.379 ms |

The four-layer stream state is about 38 times smaller. [Graph capture](dynamic_decode.py)
also retains working allocations. The measured increase in allocated device
memory was 9.59 MB for four-layer Delta and 10.06 MB for Mamba-2, including
the state. Stream state alone is not total inference memory. The [graph
decoder](dynamic_decode.py) requires a filled history and returns borrowed
logits. Clone them if they must survive the next step.

## Checkpoints and reproduction

Six verified local exports are in
`C:/Users/HaydenLocal/Downloads/dynamic-delta-sm75-2026-12-18`.
Use the [demo](delta_demo.py) from the repository root with the
[SM75 WSL environment](../hybrid_memory_v1_4/SM75_NATIVE_RUNTIME.md).
Seeds 2731, 2741 and 2749 are compact. Seeds 2903, 2917 and 2927 are
four-layer. These small models generate rough byte samples.

```bash
export PYTHONPATH=SSM-Models
models=/mnt/c/Users/HaydenLocal/Downloads/dynamic-delta-sm75-2026-12-18
pkg=pure_f4_delta_ssm_v1_3
python -m "$pkg.delta_demo" "$models/dynamic_2903.pt" --prompt "KING RICHARD:"
python -m "$pkg.delta_demo" "$models/dynamic_2903.pt" --recall
python -m pytest -q SSM-Models/pure_f4_delta_ssm_v1_3
```

Run the research scripts from a clean checkout with the pinned offline
corpus and a new external output directory. The original WSL run directory
is `/home/local/dynamic-delta.Nf8NGFC4`. Git tracks the protocols, scores,
source revisions and hashes. The original compact branch requires the
[previous exports](PROTECTED_RESULTS.md#local-checkpoints) under `old`.

```bash
old=/home/local/protected-delta.ugok9v2q/compact
out=$(mktemp -d)
python -m "$pkg.dynamic_train" "$out/paired"
python -m "$pkg.dynamic_eval" "$old" "$out/compact"
python -m "$pkg.dynamic_eval" "$old" "$out/selector" --select-length
python -m "$pkg.dynamic_train" "$out/harmonic" --harmonic
python -m "$pkg.dynamic_eval" "$out/harmonic" "$out/deep" --deep --select-length
python -m "$pkg.dynamic_confirm" "$out" "$out/final"
python -m "$pkg.dynamic_runtime" "$out" "$out/runtime.json"
python -m "$pkg.dynamic_decode" "$out" "$out/graph.json"
```

The [tests](test_dynamic_keys.py) check causal search against sequential
labels, candidate counts, unseen identifiers, window boundaries, padding
of partial suffixes, prefix/decode parity and normalized probabilities.
The final package run passed 126 tests with one cuBLAS initialization warning.
