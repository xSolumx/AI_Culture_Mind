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

## Student confirmation

Student 3109 reached 1.98260 on validation. Freeze this as the deployment
candidate. Repeat the identical recipe for 3119 and 3137 with the respective
teachers. Report all arms. Add a separate seed 3109 Mamba-3 run using 6,000
steps and a single extended schedule to match the total number of supervised
targets in teacher plus student training. This still excludes the extra
teacher forward passes. Report the single run separately.

Time cached prediction on 128 consecutive validation bytes after a 128-byte
prefix. Compare both plain and fused local graphs to the upstream Triton
SISO step. Record top-1 disagreements, logit differences and traced loss
against full forwards. The upstream SISO step internally casts the final
state-query product to bfloat16. Report its drift explicitly. Measure
prefill separately with cache creation and no graph capture. All training
and primary text scores use full sequence forwards.

## Dynamic keys

After freezing the student, calibrate the existing six-order selector on
98,304 training targets per seed. Exclude synthetic examples. Evaluate
the change on validation at 256 and 4096 bytes, with no adaptation. Leave
the selector out of the primary test and the fast decoder. This checks
whether the earlier lookup gains transfer to a stronger language model.

## Teacher-matched control

The extended Mamba-3 run reached 2.12322 validation bits per byte. Before
test scoring, train SISO on the same three teachers and target sequences
as the student with the same temperature and mixture coefficient. Keep
SISO's original hard next-byte objective for the other 65%. Compare both
plain and distilled SISO to the student and report every result. This
matches teacher access and exposure. The auxiliary losses, compute, model
and implementation are different.

## Shared teacher check

On seed 3109 only, repeat student training with the three-pass shared
`future` checkpoint replacing the independent teacher. The deployment
candidate stays fixed. This isolates the teacher substitution as a
development comparison. Score the additional checkpoint alongside all
others, with no post-test training or model selection.

## Optional copy comparison

The student selector helped on all three validation seeds at 256 and
4096. Keep it outside the primary test. Repeat the Shakespeare calibration
on both distilled architectures and export each policy. Use the identical
Triton lookup and copy code on both graphs for secondary timing. Include
greedy decoding and the per-byte model step. Report all results separately.
