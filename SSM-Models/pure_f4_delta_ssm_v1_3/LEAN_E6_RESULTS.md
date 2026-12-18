# Does sparse E6 value transport help the two-layer model?

**2026-12-18 · RTX 2070 SUPER · SM75 · WSL · FP32**

Follow the [architecture repair and recall results](PROTECTED_RESULTS.md)
for the subsequent controlled no-edit test and new compact text reference.

**Decision.** Keep the compact cache. Use the scalar decay control for
future comparisons. Full E6 failed both the [local and external quality
criteria](LEAN_E6_PROTOCOL.md). The extra history barely affected this
model's predictions. The controlled [exceptional composition
results](QUALITY_LEARNING_RESULTS.md#hidden-coordinate-exceptional-learning)
still stand.

## Fresh training

The [trainer](lean_quality.py) ran four models on each seed. Two layers,
807,652 parameters per local model versus 808,176 for official fused Mamba-2
2.3.2.post1. Each saw 512,000 Tiny Shakespeare byte targets over 1,000
AdamW steps at length 128. All three local models started with identical
parameter hashes. Validation used 32 batches of 4 by 128 per seed. Lower
bits per byte is better.

| Model | 2731 | 2741 | 2749 | Mean |
|---|---:|---:|---:|---:|
| Both event effects disabled | 2.81164 | 2.74142 | 2.75596 | 2.76967 |
| Scalar decay alone | 2.77152 | 2.70952 | 2.73746 | 2.73950 |
| Decay and E6 value action | 2.79472 | 2.71034 | 2.76932 | 2.75813 |
| Official fused Mamba-2 | 2.50927 | 2.46401 | 2.51655 | **2.49661** |

The original two-way comparison would have credited the combined event
with a 0.01155 bpb improvement over disabled events in two of three seeds.
The new control keeps the same 78-coordinate head and the scalar contraction
from its 26 noncompact coordinates. It trains through the contraction while
the value action stays at identity. This improves on disabled events by
0.03017 bpb and on full E6 by 0.01863 bpb, winning all three comparisons
against each. Mamba-2 still leads the strongest local model by 0.24289 bpb.

The [raw cells, hashes and replays](artifacts/lean_e6_quality_sm75_2026-12-18.json)
bind training revision `8e7faf9` and analysis `c4f7419`. All twelve new
checkpoints and three earlier active checkpoints passed SHA-256 checks,
target reconstruction and validation replay. Timing is descriptive. The
matched budget covers trainable parameter count and data exposure. The
arms differ in active directions and compute. No test split was used.

## Which effects did trained weights use?

The [replay](analyze_lean_quality.py) saves each layer's coordinates from
the intact model, then supplies those coordinates to each intervention.
This holds the explicit compensation multiplier fixed even if the first
layer changes the second layer's inputs. Other learned fields can still
respond. Every pre-event logit agreed exactly.

| Checkpoints | Full minus scalar-only bpb | Full minus both disabled bpb |
|---|---:|---:|
| August Jordan/invariants, three active seeds | −0.0000124 | −0.0000907 |
| December SwiGLU/vector, three active seeds | −0.0001196 | +0.0000478 |

An additional exploratory replay of the three models trained with decay
alone found **+0.000400 bpb** with decay enabled versus disabled. The
training differences are much larger than the fixed-weight effects. These
experiments leave optimization trajectory and seed variation plausible.
They do not isolate a causal training mechanism or show a useful dependence
on exceptional geometry during inference.

## Longer history

The [history sweep](lean_history.py) used the same 100 disjoint validation
suffixes of 128 targets at each length. Histories overlap. Every run had
the same target digest. The models were trained at length 128. This
exploratory check measures ordinary prediction, without a factual recall
task. The sampled suffixes differ from the primary validation batches.

| Total input bytes | Both disabled | Scalar only | Full E6 | Mamba-2 |
|---:|---:|---:|---:|---:|
| 128 | 2.784285 | 2.758232 | 2.770183 | 2.503073 |
| 256 | 2.767208 | 2.740178 | 2.754249 | 2.480581 |
| 512 | 2.767223 | 2.740178 | 2.754249 | 2.481398 |
| 1024 | 2.767229 | 2.740178 | 2.754249 | 2.481888 |
| 2048 | 2.767229 | 2.740178 | 2.754249 | 2.482258 |
| 4096 | 2.767229 | 2.740178 | 2.754249 | 2.482478 |

Across 38,400 paired predictions (12,800 positions times three seeds),
extending the input from 256 to 4,096 bytes changed the most likely byte
zero times for full E6 and scalar decay, 36 times with both disabled and
522 times for Mamba-2. Mean total variation distances were 7.71e−7,
6.12e−7, 4.85e−4 and 0.01063 respectively. Sensitivity alone does not
indicate improvement. Mamba-2's mean loss increased slightly with the
extra history. See the [history scores](artifacts/lean_history_sm75_2026-12-18.json)
and [prediction distances](artifacts/lean_survival_sm75_2026-12-18.json).

## Research log

I traced the part of the state that carries prior information across
the 128 bytes before each scored suffix in the 4K windows. With the local
controllers fixed, a perturbation evolves as `L @ delta @ R.T`. Its maximum
amplification under the Frobenius norm is the product of the spectral norms
of L and R. The [probe](lean_survival.py) uses learned FP32 factors and
FP64 products. Each number is the mean of the per-window maximum gains
over 100 windows and three seeds. The columns successively enable the
rank-two erase and the four scheduled compensated events per window.

| Full E6 layer | Retention alone | Retention and erase | Including events |
|---|---:|---:|---:|
| 1 | 0.29590 | 1.88e−7 | 4.84e−8 |
| 2 | 0.98465 | 0.55239 | 0.09248 |

The first layer effectively clears its incoming memory through repeated
erase operations. In the second layer, the event mechanism reduces the
remaining gain substantially. This is a local measurement with incoming
features fixed. It excludes fresh writes, controller responses and residual
paths. It cannot bound the entire network's memory or prove why a trained
model chose a particular prediction.

For the next memory experiment I would give a small subset of addresses
a true no-edit transition between writes. First test replacement and
filler invariance on identical write/query sequences. Compare retrieval
and the measured gain after 128 unrelated tokens with the current Delta
rule. A context-length increase by itself gave no detectable advantage
to the trained E6 model here.

## Cache storage

The [August benchmark](SM75_PRIMITIVE_TRANSPORT_RESULTS.md#true-cached-inference)
counted tensor elements. A convolution suffix and the final chunk view
retained the storage of their parents. A [one-cycle audit](artifacts/lean_cache_storage_before_sm75_2026-12-18.json)
on `c4f7419` found 6,910,752 bytes of tensor storage after the 4K prefix
and 8,256 after decode, despite the 6,624-byte payload.

[The model](model.py) now copies the live inference state out of the
prefix and skips coordinate prediction on empty event steps. The
[benchmark](benchmark_sparse_inference_cost.py) deduplicates backing
storage and drops prefix logits before measuring decode. This measures
retained tensor storage, excluding allocator overhead, Python objects,
weights and temporary workspaces.

[Three fresh processes per arm](artifacts/lean_cache_storage_fixed_sm75_2026-12-18.json)
on `4afbdb7` used batch 1, a 4,096-token prefix, 32 warmup and 64 timed
decode steps. All runs retained exactly the logical payload after both
prefill and decode. The original quality scores also replayed after the
fix. On each trained E6 checkpoint, a 4K prefix and 32 one-token steps
matched a 4,128-token full pass within 7.63e−6 maximum absolute logit error.

| Metric | Full E6 | Official Mamba-2 |
|---|---:|---:|
| Retained cache bytes | 6,624 | 481,280 |
| Bulk prefill median | 10.808 ms | 13.910 ms |
| Cache-building prefill median | 10.901 ms | 28.189 ms |
| One-token decode median | 2.504 ms | 1.497 ms |

Both prefill tests pass. Decode at 1.673x exceeds the 1.25x limit. The
disabled-event model has the same cache size. The storage advantage belongs
to the compact architecture, with no evidence that E6 is needed to obtain it.

## Reproduction

Use WSL, the canonical [SM75 environment](../hybrid_memory_v1_4/SM75_NATIVE_RUNTIME.md),
the pinned offline byte cache and `PYTHONPATH=SSM-Models` from the repository
root. Use an external output directory. Run training from clean `8e7faf9`
and analysis from `c4f7419` to match the archived sources. The analysis
also reads the three August checkpoints named by the original reports.
The original local WSL cohort is in `/home/local/lean-e6.c8Vx6d0X/cohort`.
Git tracks the metrics and hashes. Checkpoints stay on the training machine.

```bash
python -m pure_f4_delta_ssm_v1_3.lean_quality /path/to/cohort
python -m pure_f4_delta_ssm_v1_3.analyze_lean_quality /path/to/cohort /path/to/scores.json
python -m pure_f4_delta_ssm_v1_3.benchmark_sparse_inference_cost --require-sm75 --output /path/to/cache.json
python -m pure_f4_delta_ssm_v1_3.lean_history /path/to/history.json
python -m pure_f4_delta_ssm_v1_3.lean_survival /path/to/survival.json
```

The last two probes use the checkpoint paths in the archived score report
by default. On the current branch pass `--report /path/to/scores.json`
to either probe for a newly trained cohort.
History ran on `56af2d4`, prediction distances and operator norms on
`18e7718`. The cache comparison ran on `c4f7419` with `--cycles 1` before
repair and on `4afbdb7` with three cycles after repair.
