# Learned retrieval for Shakespeare dialogue

**Research author and maintainer** — Hayden Austin

19 December 2026 · [Research log and measurements](RESULTS.md) · [Prior work and design](PLAN.md) · [Recurrent model](../README.md)

The **learned pointer** recovers most of the improvement over exact suffixes with 644,260 bytes of streaming state. The **error** variant had the lowest loss in the initial study and uses 5,362,980 bytes. The [selective retrieval follow-up](trust/README.md) adds `-Mode trust` using a separate calibration budget. It lowered whole-text loss but missed the [stricter dialogue criterion](trust/RESULTS.md). The optional turn policy can choose speaker names explicitly and reduces word loops in the validation samples. None of these modes reliably keeps a scene on topic.

The [whole-turn follow-up](plan/README.md) trains a reply planner over the frozen recurrent network. Its [results and source audit](plan/RESULTS.md) cover three comedies, lexical distractors and separate tests of generated and edited replies.

The [five-play architecture audit](architecture/RESULTS.md) tests whether retrieval gains persist when known words point to the wrong reply. The [replay guide](architecture/README.md) includes the new constant-input and recurrent-state controls.

[Recurrent relational retrieval](relations/README.md) investigates [how the next instruction is learned](relations/RESULTS.md) and [whether to change the speaker reference while reading](relations/SPEAKERS.md). These models run independently of the generator.

## Run the trained models

In PowerShell from the repository root, run the [WSL launcher](sample.ps1). The first command uses error correction and the explicit turn policy. The second leaves speaker names entirely to the pointer model. The third runs the prior suffix baseline.

```powershell
.\SSM-Models\shakespeare_recurrent\dialogue\sample.ps1 -Dialogue -Length 384
.\SSM-Models\shakespeare_recurrent\dialogue\sample.ps1 -Mode learned -Length 384
.\SSM-Models\shakespeare_recurrent\dialogue\sample.ps1 -Mode exact -Length 384
```

The default prompt ends with Juliet about to reply to Romeo. Use `-Prompt` to replace it. Defaults are `-Mode error -Seed 3109 -SampleSeed 41 -Temperature 0.85`. Other model seeds are 3119 and 3137. Temperature zero makes the byte choices greedy. With `-Dialogue`, the turn scorer still samples from its own seeded distribution. Length is measured in bytes.

The local export root is `C:/Users/HaydenLocal/Downloads/shakespeare-recurrent-sm75-2026-12-19`. The [sampler](sample.py) loads the frozen network and suffix selector from `extended` and the learned weights from `dialogue`. Supply an alternate WSL root via `-Models`. All modes of this launcher load the complete model set for the chosen seed. The original [base launcher](../sample.ps1) remains independent. Weights stay local. Source, fit reports, raw continuations and scores are in Git.

## What the memory learns

1. The [frozen language model](../model.py) produces a 192-dimensional normalized recurrent state before local attention. The original selector mixes its prediction with the most recent continuations of one- to six-byte suffixes.
2. The [pointer](memory.py) learns a shared 32-dimensional projection for current and earlier states. At position `t`, any `j` with `1 <= t-j <= 4096` can vote for byte `j+1`, which has already arrived. No string match is required. Each score combines cosine similarity, log distance, a learned write score, how surprising that successor was to the bare model and its current probability under the suffix model. A learned abstention score competes with all earlier positions in one softmax. Votes for the same byte add together. Abstaining assigns that share of probability to the suffix model.
3. The optional [error correction](errors.py) learns its own projection. For each past prediction it stores the observed one-hot byte minus the pointer's predicted probability vector. A positive similarity and distance kernel combines those signed vectors. The correction is bounded per byte by `4 tanh(delta / 4)`, added to current log probabilities and renormalized. Neither stage updates parameters while reading the test stream.
4. The [streaming implementation](stream.py) uses Triton with the [SM75 decoder](../decode.py) and a CUDA graph after 128 bytes. Shorter prefixes use full causal evaluation. The [turn policy](turns.py) is a separate, optional decoding intervention. It has access to speaker boundaries and names. The retrieval fits receive next-byte supervision alone.

## Reproduce

Use the original, verified 6,000-step models and selectors in `$root/extended`, plus the local [Tiny Shakespeare cache](../../pure_f4_delta_ssm_v1_3/data.py). The starting checkpoint hashes are pinned to the [parent experiment](../artifacts/quality.json). Run from `SSM-Models` in WSL Ubuntu on the RTX 2070 SUPER. Use a fresh output directory to avoid overwriting fits.

```bash
source ~/.venvs/sm75-native-2026/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
root=~/shakespeare-recurrent-20261219
out=$(mktemp -d)
pkg=shakespeare_recurrent.dialogue
python -m "$pkg.train" "$root" "$out" --seeds 3109 3119 3137
python -m "$pkg.score" "$root" "$out" validation
python -m "$pkg.errors" "$root" "$out"
python -m "$pkg.score" "$root" "$out" validation --errors
python -m "$pkg.score" "$root" "$out" test --errors
python -m "$pkg.generation" "$root" "$out"
python -m "$pkg.timing" "$root" "$out"
python -m "$pkg.turns" "$out"
python -m "$pkg.directed" "$root" "$out"
python -m "$pkg.audit" "$root" "$out"
python -m "$pkg.sample" "$root" "$out" --mode error --dialogue --prompt $'ROMEO:\nSpeak to me.\n\nJULIET:\n'
python -m pytest -q shakespeare_recurrent/dialogue/test_dialogue.py
```

Run `python -m shakespeare_recurrent.dialogue.verify` to check the [stored evidence](artifacts/SHA256SUMS), original scores, training schedules and reply counts. Add `--export /mnt/c/Users/HaydenLocal/Downloads/shakespeare-recurrent-sm75-2026-12-19/dialogue` to check the nine archived checkpoints and turn weights against the recorded run. A new run can differ in timing, metadata and binary hashes.
