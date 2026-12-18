# Final evaluation plan

This is an exploratory follow-up to the [frozen AdamW comparison](DYNAMIC_PROTOCOL.md).
The initial paired gate failed. The selected follow-up uses the repository's
[HarmonicMuonAdamW](../hybrid_memory_v1_4/optimizers.py) on both fresh-seed
models and the six-order selector on both. Keep all three seeds, same steps,
same learning rate schedule and same target stream. Selection used validation.
Freeze all weights before evaluating the chronological test split.

- Score the entire usable test stream as disjoint 128-target segments starting
  at byte zero. Reset state at every segment as in validation. Drop only the
  final partial segment. Include hashes and counts. Also score the original
  two-layer compact exports with and without the selector.
- Compare the bare models, then both calibrated models. Use the same
  calibration generator, feature count, step count, optimizer and selector
  architecture. Each learns its own weights from its backbone's predictions.
  Report all signs and mean differences. Require a 0.01 bpb mean lead and
  all three paired wins to call either a text quality win. The result is
  specific to this corpus and token budget. Report timings separately.
- Probe new 4K examples with eight simultaneous three-byte and four-byte keys
  drawn from the same 64-byte alphabet as filler and values. Force all keys to
  share their last byte. Label with the byte following the latest exact
  occurrence of the full query, including accidental later occurrences.
  Also score two-byte keys to expose frequent collisions. Test both a
  non-ASCII alphabet and the common range 64–127. Report unmodified outcomes,
  including failures. No retuning on this probe or test scores.
- Verify storage and streaming agreement for the final SM75 models.
