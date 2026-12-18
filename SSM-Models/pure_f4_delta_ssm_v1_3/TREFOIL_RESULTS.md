# Trefoil on Tiny Shakespeare

**18 December 2026.** The best local Tiny Shakespeare design in this
study is **Duet**, a two-stage attention model distilled from three
independent stages. It averages **2.22762 test bits per byte** at a
256-byte reset interval. The same architecture trained directly gets
2.29899. Upstream Mamba-3 SISO gets 2.27550, or **2.22539** when given
the same teacher. That last gap is small and changes sign by seed.
The main advantage is inference speed on this particular SM75 card.

[Run the exported model](#run-a-trained-student) ·
[Quality and hashes](artifacts/trefoil_evaluate_sm75_2026-12-18.json) ·
[Speed and replay checks](artifacts/trefoil_timing_sm75_2026-12-18.json) ·
[Protocol](TREFOIL_PROTOCOL.md) · [Earlier dynamic keys](DYNAMIC_RESULTS.md)

## Held-out quality

The [evaluator](trefoil_benchmark.py) scores nonoverlapping windows, resets
state at every window and drops the incomplete tail. Test 256 covers
55,552 next-byte targets. Test 128 covers 55,680, with the exact target
digest from the [earlier comparison](artifacts/dynamic_confirmation_sm75_2026-12-18.json).
All primary scores use full causal forward passes. The test slice was
previously used in this research program. We fixed the candidates before
this evaluation and report all results.

| Mean bits per byte, lower is better | Validation 256 | Test 256 | Test 128 |
|---|---:|---:|---:|
| Three independent stages | 2.04580 | 2.29214 | 2.31536 |
| Duet without teacher | 2.05018 | 2.29899 | 2.31887 |
| Mamba-3 SISO without teacher | 2.04581 | 2.27550 | 2.29801 |
| **Duet student** | 1.99255 | **2.22762** | 2.24823 |
| Mamba-3 SISO with identical teacher access | **1.98965** | **2.22539** | **2.24728** |

| Test 256 | Duet student | Mamba-3 SISO | Distilled SISO | Student minus distilled SISO |
|---|---:|---:|---:|---:|
| 3109 | 2.20880 | 2.27114 | 2.21657 | −0.00778 |
| 3119 | 2.22640 | 2.28813 | 2.23173 | −0.00534 |
| 3137 | 2.24766 | 2.26722 | 2.22787 | +0.01978 |

Duet gains 0.07138 test bits per byte from distillation, SISO gains
0.05010. The student wins against plain SISO on all seeds and against
distilled SISO on two. Distilled SISO has the lower mean by 0.00222.
Three seeds and one play collection cannot establish equivalence or a
general quality advantage. The validation-to-test gap is substantial
for every design. Samples show speaker labels and dialogue rhythm but
also invented words and inconsistent syntax. There is no evidence here
of coherent long-form drama or a public benchmark record.

At seed 3109, the shared three-pass teacher produces a student at 1.98409
validation and 2.23843 test, compared with 1.98260 and 2.20880 for the
independent teacher. The extended 6,000-step SISO run deteriorates to
2.12322 and 2.43672 despite falling training loss. The single-pass,
shared and shared-predictive models score 2.40158, 2.34278 and 2.30310
on test 256 respectively.

The earlier four-layer Delta with suffix retrieval averaged 2.40937 on
test 128. The student scores 2.24823 there without a selector. It received
12 times as many base training targets plus its teacher. The old selector
also used synthetic calibration. This historical difference cannot be
attributed to architecture alone. The [v1.4.5 TinyStories scores](../hybrid_memory_v1_4/README.md)
measure a different corpus.

## Batch-one inference on SM75

The [decoder](trefoil_decode.py) records a CUDA graph for each model.
The [fused kernels](trefoil_fast.py) precompute two embedding tables from
the trained projection and combine normalization, residual addition,
rotary attention, ring-buffer updates and the SwiGLU activation into
fewer launches. A 128-byte window per stage bounds work. Both models
use FP32 weights and activations with native kernel arithmetic.

| Median of three seed medians | Cached ms/byte | Greedy ms/byte | Prefill ms | Stream state |
|---|---:|---:|---:|---:|
| Duet student, fused | 0.05491 | 0.07031 | 2.321 | 131,088 B |
| Mamba-3 SISO | 0.12365 | 0.13018 | 5.527 | 311,040 B |
| Distilled SISO | 0.12412 | 0.12743 | 5.157 | 311,040 B |
| Duet student with dynamic keys | 0.09068 | 0.09753 | 14.892 | 147,492 B |
| Distilled SISO with dynamic keys | 0.16977 | 0.17641 | 16.595 | 327,444 B |

The [primary timing record](artifacts/trefoil_timing_sm75_2026-12-18.json)
and [optional copy timing](artifacts/trefoil_copy_time_sm75_2026-12-18.json)
include all samples. Each seed uses nine synchronized repeats of 128
device-resident bytes after a 128-byte validation prefix. The fixed trace
uses identical inputs. Greedy decoding feeds back each model's own argmax
on the GPU. Prefill averages 20 eager calls per repeat with cache creation.
The benchmark excludes compilation, graph setup, precomputed tables,
CPU text handling and stochastic sampling. Stream state excludes model
weights, graph allocations and 396,288 extra shared table bytes for fused
Duet. Copy adds 16,404 bytes of int32 history per model and 2,886 policy
parameters. These are warm timings on one GPU with one prefix length.

The student runs **2.26× faster per fixed byte** and **1.81× faster
for greedy generation** than teacher-matched SISO. Its unfused graph on
seed 3109 takes 0.14644 ms/byte versus 0.05491 fused and 0.12414 for
distilled SISO. This speedup depends on optimization. With the same
[copy kernels](trefoil_copy.py) on both sides the advantage is 1.87×
and 1.81× respectively. Copy substantially increases prefill time.

**SISO qualification.** Calling the upstream incremental wrapper with
a sequence dimension produced an einops shape error. Calling its 2D
step directly reached CuTe and failed with `KeyError: 'sm_75'`. We
therefore use the installed [upstream Triton SISO step](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/mamba3/mamba3_siso_step.py)
with the official preprocessing and state layout. It internally casts
the state-query dot product to bfloat16. For distilled SISO the largest
absolute cached logit deviation was 0.09217. Two of 384 top-byte choices
changed across the three traces, with a maximum loss change of 0.00051
bits/byte per trace. Plain SISO changed zero choices and had maximum
logit error 0.12902. Fused Duet changed zero choices with maximum absolute
logit error below 0.000011. The [tests](test_trefoil.py) also check
several ring wraps with an unaligned prefix. All 138 package tests passed
on the native device, with a cuBLAS context-initialization warning.

## How much do dynamic keys add?

The [secondary validation experiment](artifacts/trefoil_copy_sm75_2026-12-18.json)
freezes both distilled backbones. [Calibration](trefoil_keys.py) uses
98,304 Shakespeare training targets per seed, 500 AdamW steps and no
synthetic examples. The [six-order search](dynamic_keys.py) finds exact
previous byte suffixes. A small network decides whether to copy a successor
and which length to trust. No learning takes place on the validation text.

| Validation mean | Duet | Duet + keys | Distilled SISO | Distilled SISO + keys |
|---|---:|---:|---:|---:|
| 256 bytes, 55,552 targets | 1.99255 | 1.96724 | 1.98965 | 1.96462 |
| 4,096 bytes, 53,248 targets | 1.97665 | 1.92072 | 1.97234 | 1.91867 |

Compare within rows. Longer windows change the resets and which targets
are scored. Both models improve on every seed. This supports the selector
as a reusable component. It has no primary test score in this experiment.
A [prior overlapping-alphabet test](DYNAMIC_RESULTS.md#where-retrieval-fails)
exposed a failure to identify which matches matter. [Pointer mixtures](https://arxiv.org/abs/1609.07843),
[variable-length n-grams](https://arxiv.org/abs/2401.17377) and
[conditional lookup](https://arxiv.org/abs/2601.07372) also provide
substantial prior art. We have evidence for a practical improvement,
with no claim to general semantic discovery or a new class of memory.

**Most promising untested idea.** Distill *when to trust a match*.
Use the three-stage teacher plus exact retrieval on training passages.
Train the two-stage student to predict how much each candidate changes
next-byte loss, including a decline-to-copy option. Compare always-on
retrieval, retrieval only on predicted useful positions and a student
with no index. A fast path must skip the search itself to save work.
Score repeated names, unseen speakers, ordinary prose and overlapping
keys separately on a new locked split. Report both false copies and
measured end-to-end latency. The last pass can supply supervision even
if it is too expensive to run at every inference step.

## Research log

**18 December 2026, RTX 2070 SUPER.** The experiment starts from the
[three-pass proposal and run sequence](TREFOIL_PROTOCOL.md).
The working hypothesis was that one block might learn a reusable
refinement operation if every pass could see the original byte context
and predict an answer. We also wanted a predictable amount of work per
decoded byte.

- **Local evidence.** [Pure Spin](../pure_spin_ssm_v1_2/FRONTIER_TRAINING_RESULTS.md)
  and [exceptional transport](LEAN_E6_RESULTS.md) lost prior short-budget
  text gates. [G15A](../hybrid_memory_v1_4/G15_SPIN_DIRAC_RESULTS.md)
  separated mechanisms under supplied symmetry. The [four-row study](PROTECTED_RESULTS.md)
  and [dynamic keys](DYNAMIC_RESULTS.md) pointed toward preserving a direct
  path from recent bytes and learning when to retrieve. We kept the
  [G12 optimizer](../hybrid_memory_v1_4/optimizers.py) and the causal
  byte task. This branch is a local-attention LM. It has no Lie-group
  state, exceptional action, or literal knot constraint. The v1.4.5
  defaults and earlier negative results stand.
- **What the three loops mean.** The input is a byte embedding plus a
  linear map of the current and previous embeddings. Pass one receives
  this anchor. Each later pass adds the same anchor back into the current
  hidden state. Each pass has its own normalization gains and KV cache.
  A shared readout scores each exit. This makes it possible to measure
  how much each turn adds. [Recurrent depth](https://arxiv.org/abs/2502.05171)
  and [tiny recursive networks](https://arxiv.org/abs/2510.04871) motivated
  the experiment. Puzzle accuracy gives no estimate of Shakespeare loss.
- **Useful parts of modern models.** The [core](trefoil.py) uses six
  query heads, two KV heads, rotary positions, a 128-byte sliding window
  and a SwiGLU feed-forward layer. [Mistral](https://arxiv.org/abs/2310.06825)
  motivates the grouped heads and window. The predictive variant adds
  a cosine loss to a detached next-position latent and cross entropy for
  the second future byte. These borrow ideas from
  [LLM-JEPA](https://arxiv.org/abs/2509.14252) and
  [DeepSeek-V3](https://arxiv.org/abs/2412.19437). The target comes from
  the same causal model one position later and is used only in the loss.
  We tested these two losses together. We cannot isolate either effect.
- **Training depth versus deployment depth.** [Ministral 3](https://arxiv.org/abs/2601.08584)
  and [DeepSeek-R1](https://arxiv.org/abs/2501.12948) motivated transferring
  predictions from a stronger teacher. We trained both models locally,
  from random initialization. The teacher supplies probabilities on the
  exact Shakespeare training windows seen by the student. No generated
  training sequences, external weights, synthetic retrieval episodes or
  validation labels enter this loss. Each student has a different teacher
  with the same seed. The two-block model without a teacher uses the same
  initialization, updates, targets and auxiliary objectives. This is the
  cleanest comparison in this study.

### First screen

Final validation bits per byte at length 256, seed 3109. Lower is better.
Each row saw 6,144,000 supervised targets. The student additionally requires
the trained three-stage teacher. The [training script](trefoil_train.py)
uses 3,000 updates of 8 × 256, 120 warmup steps, cosine decay from 0.003
to 0.0003 and gradient clipping at 1. All data comes from the pinned
[Tiny Shakespeare bytes](data.py), split chronologically 90/5/5.

| Model | Exit 1 | Exit 2 | Exit 3 |
|---|---:|---:|---:|
| Single pass | 2.13840 | | |
| One shared block, three passes | 2.17192 | 2.07582 | 2.07555 |
| Shared with both future losses | 2.20407 | 2.06188 | 2.05361 |
| Three independent stages with future losses | 2.29587 | 2.06483 | 2.03947 |
| Duet, two independent stages | 2.36626 | 2.04999 | |
| Duet student | 2.35546 | **1.98260** | |
| Mamba-3 SISO, three layers, final exit | | | 2.04849 |

The second shared pass accounts for nearly all the baseline gain.
The extra losses improve the third exit by 0.02193. Making the three
blocks independent also changes width from 192 to 144 and hidden size
from 960 to 416. Duet uses width 192, hidden size 392 and exit weights
0.10/0.90. Three-pass runs use 0.20/0.25/0.55. The experiment cannot
attribute every difference to weight sharing or depth. The eventual
teacher uses three separate stages. The original shared loop remains
available as `trefoil` and `future`.

### What a fair comparison covers

The [Mamba-3 paper](https://arxiv.org/abs/2603.15569) describes a family.
Our comparison uses three actual [upstream SISO layers](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/modules/mamba3.py)
with a small local byte embedding, residual connections, pre-normalization
and tied readout. The local model uses an untied output and a two-byte
input projection. Mamba-3 has 822,216 parameters versus 821,952 active
student parameters and 36,864 training-only predictor weights. Neither
wrapper is a pretrained checkpoint. No MIMO results are inferred from
SISO. See the [native runtime ledger](../hybrid_memory_v1_4/SM75_NATIVE_RUNTIME.md).

The student and its teacher each train on the same 6.144M targets per
seed. Together they use twice the supervised target count of the ordinary
Mamba-3 arm, plus 6.144M frozen teacher forward predictions. An extended
Mamba-3 run uses a single 6,000-step schedule and more distinct windows.
The distilled SISO runs receive the same frozen teacher, temperature and
mixture coefficient as the student. SISO retains standard next-byte loss
for the hard targets. No row is FLOP-matched. Some training overlapped compilation or other
runs. Treat recorded training seconds only as run metadata. The inference
comparison is run separately after training.

## Reproduce

The [WSL runtime](../hybrid_memory_v1_4/SM75_NATIVE_RUNTIME.md) has
PyTorch 2.9.0+cu128, Triton, mamba_ssm 2.3.2.post1 and the pinned data
cache. Start at a clean repository root. Use a new output directory.
The [protocol](TREFOIL_PROTOCOL.md) records which comparisons followed
the first validation screen.

```bash
export PYTHONPATH=SSM-Models
pkg=pure_f4_delta_ssm_v1_3
out=$(mktemp -d)
python -m "$pkg.trefoil_train" "$out/cohort" --seed 3109
python -m "$pkg.trefoil_train" "$out/cohort" --seed 3119 --arms mamba3 independent duet student
python -m "$pkg.trefoil_train" "$out/cohort" --seed 3137 --arms duet independent mamba3 student
python -m "$pkg.trefoil_train" "$out/extended" --arms mamba3 --steps 6000
for seed in 3109 3119 3137
do
    python -m "$pkg.trefoil_train" "$out/distilled" --arms mamba3 --seed "$seed" --teacher-root "$out/cohort"
done
python -m "$pkg.trefoil_train" "$out/shared" --arms student --teacher-root "$out/cohort" --teacher-arm future
python -m "$pkg.trefoil_benchmark" "$out" evaluate
python -m "$pkg.trefoil_keys" "$out"
python -m "$pkg.trefoil_benchmark" "$out" timing
python -m "$pkg.trefoil_keys" "$out" --timing
python -m pytest -q SSM-Models/pure_f4_delta_ssm_v1_3
```

### Run a trained student

The Windows export is in
`C:/Users/HaydenLocal/Downloads/trefoil-sm75-2026-12-18`.
Keep the JSON and PT files together. The [demo](trefoil_demo.py) checks the
checkpoint digest, accepts a short prompt and switches to graph replay
when the first 128 bytes are available. Seeds 3109, 3119 and 3137 select
the student. Temperature and sampling seed are independent of training.

For the local Windows machine, run the [PowerShell launcher](trefoil_demo.ps1)
from the repository root. Omit `-Copy` for the fastest path.

```powershell
.\SSM-Models\pure_f4_delta_ssm_v1_3\trefoil_demo.ps1 -Prompt "ROMEO:" -Length 384 -Copy
```

To run directly in WSL, activate the native environment and use the Python module.

```bash
export PYTHONPATH=SSM-Models
models=/mnt/c/Users/HaydenLocal/Downloads/trefoil-sm75-2026-12-18
python -m pure_f4_delta_ssm_v1_3.trefoil_demo "$models/cohort" --prompt "ROMEO:" --seed 3109
python -m pure_f4_delta_ssm_v1_3.trefoil_demo "$models/cohort" --prompt "JULIET:" --seed 3109 --copy
```
