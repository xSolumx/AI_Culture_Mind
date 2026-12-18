# Sparse E6 on the two-layer model, 2026-12-18

## Question

The [August comparison](SM75_PRIMITIVE_TRANSPORT_RESULTS.md) used two
interventions together. At an event, E6 transforms the retained value and
also multiplies retention by exp(-sum_i |coordinate_i| * norm_i) over its
noncompact generators. The dead control disables both. Does the value
transformation help beyond that scalar forgetting rule?

## Frozen comparisons

Use [the cached inference architecture](SM75_PRIMITIVE_TRANSPORT_PREREGISTRATION.md)
at width 204, two layers, memory width 8, update rank 2, SwiGLU, normalized
vector read, stride 32. Match official fused Mamba-2 at width 224, two layers,
state 128, head dimension 8. Train four arms:

- Dead preserves controller and optimizer allocation but disables both effects.
- Decay trains the same controller through scalar contraction alone.
- Full uses contraction and the ordered E6 action.
- Mamba-2 is the external quality reference.

All three local arms start with identical parameters. The decay arm has
fewer functionally active directions. Its contraction can adapt independently
during training. No claim of equal effective capacity or equal wall time.

Three new seeds 2731, 2741, 2749. Use the pinned 90/5/5 Tiny Shakespeare
byte split offline, 1,000 AdamW steps (0.003, weight decay 0.01, global clip
1), B4 L128, 512,000 targets per model. Use the existing random batch sampler,
train seed and 32 fixed validation batches seeded with seed + 10,000.
Rotate execution order across seeds. Require clean WSL Linux SM75, eager
FP32, matching train target hashes, finite losses and gradients, same source,
and verified checkpoint hashes. Archive individual cells before aggregation.
No stopping or model selection on validation. Leave the test split untouched.

- Report paired full minus decay and full minus dead validation bits per byte.
  Require at least two wins and mean improvement >= 0.005 against **each**
  for positive local evidence. Report decay minus dead independently.
- Require full to win all three against Mamba-2 by >= 0.01 on average with
  parameter residual <= 1% for a language-quality win. No speed or overall
  model promotion from this run. Timing is descriptive.
- Diagnostic only: replay all three August active checkpoints and the new
  full checkpoints with every layer's event coordinates held at their
  full-run values. Disable the group action with and without compensation.
  Verify the original scores within 0.00001 bpb and equality before the
  first event. Compare full, contraction alone and neither on the same
  batches. These interventions measure dependence of fixed weights on a
  mechanism. They cannot substitute for the trained controls.

No inference here about other corpora, scaling, long-range recall, whether
E6 beats other value transformations, or autonomous event selection.
