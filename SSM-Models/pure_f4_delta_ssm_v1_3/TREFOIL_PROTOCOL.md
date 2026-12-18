# Trefoil Shakespeare experiment

Use only the original Tiny Shakespeare training bytes. Keep the chronological
90/5/5 split, fixed vocabulary of 256 raw bytes and fresh random initialization.
Use no synthetic calibration, pretrained checkpoints, extra text or test-time
updates. The test split already appeared in earlier research. Lock model
selection on validation, and treat test scores as a reused benchmark.

Run a paired first screen on seed 3109 using 3,000 updates of 8 × 256 bytes.
Use the same G12 optimizer, 120-step warmup, cosine decay and clipping for all.
Compare a single pass, three recurrent passes of the same block and three
passes with a training-only future representation and second-byte loss.
The first two share an architecture and parameter budget apart from phase
conditioning. Report all exits. Extra compute is real. The official comparison
uses three upstream Mamba-3 SISO layers at width 192 and state size 64,
without pretrained language data. Measure only native execution. Report an
unavailable incremental kernel explicitly if it fails on Turing.

Select the lowest final-pass validation bpb for quality. Compare early exits
against a separately trained single pass. Score the same disjoint validation
and test windows with the same reset convention. Also score at length 128
for historical context. Never present a larger training budget as a matched
win over the prior model. Report prefill and cached single-byte inference
separately. Verify graph replay against a full causal forward pass. Use the
same device, precision, prefix, batch size and warmup for both sides.

## Follow-up before test

The predictive arm reached 2.0536 validation bits per byte. Its second
exit reached 2.0619. Train two alternatives at the same token budget and
seed. Independent uses three separate narrower blocks with the same loss.
Duet uses two separate blocks with 10% and 90% exit weights. Both retain
the future losses. Adjust hidden sizes to keep inference weights close to
the shared model. Width, compute and exit weighting confound conclusions
about sharing alone. Keep the original screen visible.

## Distillation and repeat

The independent model won validation at 2.03947 versus 2.04999 for Duet.
Train a student with Duet's initialization and batches. Mix 65% original
loss and 35% soft cross entropy from the frozen independent model at
temperature 1.5 with the usual squared temperature multiplier. This costs
an extra teacher run and an extra forward pass per update. Compare the
independent model and Mamba-3 on fresh seeds 3119 and 3137 as well as
3109. Retain Duet as a faster alternative. Report all three arms on all
three seeds, regardless of the student outcome. No test-driven tuning.
