# Working memory, exact replacement and copying

**18 December 2026 · WSL · RTX 2070 SUPER · SM75 · FP32**

The [dynamic-key follow-up](DYNAMIC_RESULTS.md) integrates the selector with
these compact exports and reports a separate paired four-layer comparison.

Use the **compact four-row Delta** as the local text reference. The **pointer**
model is useful for a separate two-key retrieval experiment. Keep both
experimental. The [earlier E6 cohort](LEAN_E6_RESULTS.md) remains the record
for exceptional transport. No G15 gate or v1.4 default changed.

## Text development results

[The text runner](protected_text.py) reused the lean cohort's training streams,
validation batches and optimizer. Training used 1,000 AdamW steps of four
128-byte sequences per seed, 512,000 targets. Validation used 16,384 targets
per seed. The old scores below come from the [archived cohort](artifacts/lean_e6_quality_sm75_2026-12-18.json).
New runs check the training target digests, dataset and runtime against that
archive and replay the saved checkpoints. These are reused validation seeds.
Compute and active parameter counts differ. No test split was used.

Lower validation bits per byte is better.

| Model and evidence | 2731 | 2741 | 2749 | Mean |
|---|---:|---:|---:|---:|
| Earlier full E6 | 2.79472 | 2.71034 | 2.76932 | 2.75813 |
| Earlier scalar decay | 2.77152 | 2.70952 | 2.73746 | 2.73950 |
| [Four working and four protected rows](artifacts/protected_text_sm75_2026-12-18.json) | 2.67842 | 2.67061 | 2.64361 | 2.66421 |
| [Four working rows, bindings disabled](artifacts/protected_text_sm75_2026-12-18.json) | 2.63189 | 2.56212 | 2.60061 | **2.59821** |
| [Eight working rows](artifacts/local_delta_sm75_2026-12-18.json) | 2.65983 | 2.59445 | 2.60476 | 2.61968 |
| [Eight rows plus additive copying](artifacts/copy_delta_text_sm75_2026-12-18.json) | 2.65054 | 2.58026 | 2.63525 | 2.62202 |
| [Eight rows plus pointer mixture](artifacts/pointer_delta_text_sm75_2026-12-18.json) | 2.65797 | 2.59905 | 2.64129 | 2.63277 |
| Earlier official fused Mamba-2 | 2.50927 | 2.46401 | 2.51655 | **2.49661** |

The [frozen comparison](PROTECTED_PROTOCOL.md) failed. The protected model
lost all three seeds to its working-only control. Removing bindings after
training cost just 0.00187 bpb on average. The control improved on scalar
decay by 0.14129 bpb, leaving 0.10160 bpb to Mamba-2. The control and active
arm started with identical parameters. Relative to scalar decay, several
things changed together, including the direct local path, the working update
and the absence of periodic contraction. The comparison cannot attribute
the gain to one of those changes.

The two later copy variants were exploratory. Evaluating their trained
backbones alone gave 2.61099 and 2.61426 bpb respectively. Removing the copy
contribution helped each seed in both cases. These text checkpoints and
the synthetic retrieval checkpoints below were trained separately.

## Architecture and research log

The [old-state probe](LEAN_E6_RESULTS.md#research-log) found first-layer
128-step gain fell from 0.296 to 1.88e−7 when erase was enabled. A small write
could still erase old associations. The [revised block](model.py) gives
convolved local features a direct output projection alongside the 27D
memory read. Its working rows use one normalized key, tied erase direction,
independent sigmoid erase and write strengths, and a gated normalized query.
There is no learned value transport or scheduled contraction in these arms.
The same SM75 primitive runs the recurrent Delta law with transport disabled.

The [protected controller](protected.py) assigns a second update to disjoint
rows. A learned address of the previous valid token selects a slot. The
current token supplies the value, and the same address map reads the current
key. For each slot the update is `s' = (1 − a)s + a v` with binary admission
and at most one selected slot. A zero gate preserves both the state and its
gradient. A replacement cancels the old value. Colliding keys still compete.
The [tests](test_protected.py) check overwrite, padding, chunk boundaries,
gradient isolation, reference versus native CUDA, and a bit-exact 4K hold
when the gate is forced closed.

The working-only training control kept 807,480 parameters including unused
binding weights. The [exporter](compact_delta.py) drops the four unused rows,
the second rank and those weights. [All three exports](artifacts/compact_delta_sm75_2026-12-18.json)
retain **793,604 parameters and 5,760 bytes** per stream (two layers of four
27D rows plus three cached 204D features, FP32). All 49,152 validation
positions had identical logits. The largest logit deviation on 4,128 bytes
was 4.77e−6 versus the uncompressed control. A 4,096-byte prefix plus 32
individual decode steps matched full compact evaluation within 6.68e−6.
The separate eight-row arm uses a 64-wide local projection versus 54 for
the compact model, so this comparison also changes local width. Training
counts were 806,704 for eight rows, 815,408 with additive copy and 815,152
with the pointer, versus 808,176 for Mamba-2. No new latency claim follows.

## What the model learned to retrieve

The [generator](protected_recall.py) puts three key-value records at random
positions in the first 24 tokens. It writes two keys, overwrites one with a
third distinct value, then queries either key after random filler. Training
used 600 batches of 32 sequences of length 64 with final-token loss alone.
There are no write labels. Keys, eight possible values and filler use disjoint
byte sets. Each of seeds 2819, 2833 and 2843 gets 128 overwritten and 128
untouched queries per length at 128, 256, 512, 1024, 2048 and 4096 tokens.

- [Protected and working control](artifacts/protected_recall_sm75_2026-12-18.json)
  both failed. At 4K the protected model averaged 12.24% on changed keys
  and 9.90% on untouched keys. Wiping slots immediately before the query
  left those accuracies unchanged. Five layers out of six admitted more
  than 90% of filler and one admitted none.
- [A soft-to-hard schedule](artifacts/protected_continuation_sm75_2026-12-18.json)
  with a more negative initial bias failed on identical streams. The
  admission diagnostics use a separate 128-token batch per seed.
- The [copy head](copy_memory.py) ties a normalized learned byte dictionary
  to the stored payload and the output scorer. It has four 27D slots and
  an exact diagonal affine prefix scan. Slots are replaced discretely at
  evaluation. Training begins with soft assignments and reaches hard writes
  by step 500. The [isolated head](artifacts/byte_copy_sm75_2026-12-18.json)
  solved all six lengths. The [joint additive model](artifacts/copy_delta_recall_sm75_2026-12-18.json)
  also solved all six, but failed every query using new value IDs.
- The [pointer variant](artifacts/pointer_delta_recall_sm75_2026-12-18.json)
  learns whether a key authorizes the **next** byte independently of that
  byte. A learned mixture combines the backbone and copy distributions.
  This changes two things together. Separate ablations would be needed to
  assign credit. It solved all 4,608 standard queries. At 4K, clearing only
  the copy state before the query dropped accuracy from 768/768 to 88/768.
  Its two-layer backbone has width 64. The combined model has 118,372
  parameters. Copy parameters use AdamW at 0.01 and backbone parameters
  at 0.003. This follow-up changes the optimizer settings and architecture
  relative to the first gate.

The [transfer probe](copy_screen.py) uses 256 additional 4K examples per
seed. It swaps the two prefix key IDs while holding the query fixed, or
relabels all values from 16–23 to 80–87, or relabels both keys to 101–102.

| Joint model | Original and swapped both correct | New values | New keys |
|---|---:|---:|---:|
| Additive copy | 768/768 | 0/768 | 640/768 |
| Pointer mixture | 768/768 | 768/768 | 95/768 |

New IDs never occur as inputs or positive targets in training, though the
full vocabulary participates in the softmax. The pointer handles unfamiliar
payloads at familiar addresses. It fails to discover new addresses. Training
and transfer use a fixed two-key format. The transfer variants were developed
after inspecting the first failures and need fresh tasks and seeds. The next
test should randomize the key set per episode and vary the number of live
associations. Measure collisions and compare against the same local backbone.

## Local checkpoints

From the repository root in the [SM75 WSL environment](../hybrid_memory_v1_4/SM75_NATIVE_RUNTIME.md),
set `PYTHONPATH=SSM-Models`. The [demo](delta_demo.py) verifies a published
checkpoint digest before loading. The six exported files are local to this
machine. The compact models are tiny text experiments and generate rough
byte samples. The pointer checkpoints are trained on the two-key task.

```bash
export PYTHONPATH=SSM-Models
models=/mnt/c/Users/HaydenLocal/Downloads/delta-sm75-2026-12-18
python -m pure_f4_delta_ssm_v1_3.delta_demo "$models/compact_2741.pt"
python -m pure_f4_delta_ssm_v1_3.delta_demo "$models/copy_2833.pt"
```

## Reproduction

Use a clean checkout and a new external output directory. The original WSL
run root is `/home/local/protected-delta.ugok9v2q`. JSON files in the tables
retain seeds, checkpoint digests, scores and source revisions. Training
outputs stay outside Git. Run the following with the pinned offline data
and the environment above. For exact historical implementation details use
the revision in each report. The later runners add the comparison flags.

```bash
out=$(mktemp -d)
pkg=pure_f4_delta_ssm_v1_3
python -m "$pkg.protected_text" "$out/text"
python -m "$pkg.compact_delta" "$out/text" "$out/compact"
python -m "$pkg.protected_text" "$out/local" --local-only
python -m "$pkg.protected_text" "$out/combined" --with-copy
python -m "$pkg.protected_text" "$out/ptrtext" --pointer
python -m "$pkg.protected_recall" "$out/recall"
python -m "$pkg.protected_recall" "$out/anneal" --continue-from "$out/recall"
python -m "$pkg.copy_screen" "$out/copy"
python -m "$pkg.copy_screen" "$out/joint" --joint --standalone "$out/copy"
python -m "$pkg.copy_screen" "$out/pointer" --joint --pointer
python -m pytest -q SSM-Models/pure_f4_delta_ssm_v1_3
```

The compact exporter and standalone transfer replay check the checkpoint
digests in their local training reports. The demo accepts only the six
archived checkpoint digests.
