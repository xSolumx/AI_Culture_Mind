# Dynamic key discovery on SM75

Frozen before training. Keep the [compact and pointer results](PROTECTED_RESULTS.md)
as historical evidence. Use WSL, RTX 2070 SUPER, FP32 and pinned Tiny Shakespeare.

1. Integrate a learned copy policy with the three unchanged four-row compact
   checkpoints. Report paired validation bits per byte, copy disabled, raw
   retrieval and mixed output. A strict preservation pass requires no
   increase in mean validation bpb and at most 0.005 increase on any seed.
2. Compare a deeper four-row Local Delta (4 × 144, local width 54) against
   official fused Mamba-2 (2 × 224) on fresh seeds 2903, 2917 and 2927.
   Use 1,000 updates × 4 × 128 identical targets, AdamW, clipping at 1,
   40-step warmup to 0.003 then cosine to 0.0003, 32 validation batches.
   Compare the base models first. Charge any extra policy calibration
   separately. Report training time, parameter count and peak allocated
   memory. A text win requires lower mean bpb by at least 0.01 and all
   three paired wins. This is a quality gate at matched token counts.
   There is no speed or equal-compute claim.
3. For the integrated model use one checkpoint and one forward rule for
   all tasks. Draw different keys for every episode. Use one-byte keys and
   two-byte keys that share a final byte, two to eight live associations,
   a later overwrite and balanced changed/untouched queries. Hold out
   key and value IDs from synthetic training. Score lengths 128 to 4096
   after length-64 synthetic calibration. Require both categories at least
   90% at 4K per seed, plus a drop of 25 percentage points or more on
   removal of the lookup. Report both the raw exact candidate and final
   model. Identify any later design changes as exploratory.
4. Reserve the chronological test split for a final check after selection.
   Archive summary metrics, source revision and SHA-256 digests. Retain
   checkpoints outside Git.
