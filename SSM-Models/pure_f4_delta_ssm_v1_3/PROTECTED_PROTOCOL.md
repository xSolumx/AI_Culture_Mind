# Protected Delta development protocol

Frozen before training on 2026-12-18. The [earlier study](LEAN_E6_RESULTS.md)
motivates a split within the same 8 × 27 matrix. Test the [controller](protected.py)
inside the existing [model and scan dispatch](model.py). Preserve all prior arms.

## Primary text comparison

Use [the runner](protected_text.py) to train protected_delta and working_delta
from identical initial parameters on each of 2731, 2741 and 2749. Both keep the
new local projection and four working rows. The latter zeros slot writes and
reads. It retains the slot controller in the optimizer budget with zero task
gradients. Also replay the trained protected weights with bindings disabled.
Use the same length 128, two layers, width 204, SwiGLU, vector read, AdamW,
1,000 steps, 512,000 train targets and 16,384 validation targets as the
[previous cohort](LEAN_E6_PROTOCOL.md). Check training target digests and
compare against the saved scalar, full and official fused Mamba-2 scores.
Require the same cache size as lean E6 and within 1% of Mamba-2 parameters.
Record timing without a compute-match claim.

Lower validation bits/byte wins. Prefer the split for text only if it beats
the working control and scalar decay on all three seeds and removing the
slots hurts mean validation. Report Mamba-2 separately. Reused validation
and seeds make these development results. No test split or general claim.

## Mechanism check

Train from random initialization on two distinct keys and eight possible
values. Write both, overwrite one, ask for either key after random filler.
Only final next-token cross-entropy provides supervision. Measure both
overwritten and untouched key accuracy and remove the protected rows just
before the query. Evaluate lengths 128 through 4,096 after training at 64.
Use fresh seeds 2819, 2833, 2843. Require at least 90% on **both** key
types at 4,096 on every seed and at least a 25 percentage point drop after
slot removal for a positive mechanism result. This small task cannot
establish unrestricted associative retrieval on language.
