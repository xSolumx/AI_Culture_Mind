# Selective retrieval for Shakespeare

**Research author and maintainer** — Hayden Austin · 19 December 2026

[Research log and results](RESULTS.md) · [Design and prior work](PLAN.md) · [Selection before test](DECISION.md) · [Parent models and local export](../README.md)

In PowerShell from the repository root, use the existing launcher with `-Mode trust`. The second example adds explicit speaker selection and repetition controls.

```powershell
.\SSM-Models\shakespeare_recurrent\dialogue\sample.ps1 -Mode trust -Length 384
.\SSM-Models\shakespeare_recurrent\dialogue\sample.ps1 -Mode trust -Dialogue -Length 384
```

The mode reads the selected rows of [fit.json](artifacts/fit.json) and verifies the local pointer and error checkpoint hashes. No extra binary weights are required. The launcher defaults to the previous `error` model. Its `-Temperature` applies at sampling time after any model calibration. The plain `learned` pointer remains cheaper than either corrected mode.

## The decision at each byte

Let B, P and E denote the log probability vectors produced by the bare network, the pointer including the suffix selector, and the pointer with signed error correction. Compute

```text
final = log_softmax(a B + g (P - B) + h (E - P))
```

The [gate](gate.py) fits one global inverse temperature a. Two linear functions of eight visible features, each passed through twice a sigmoid, produce g and h. Each model supplies its maximum probability and entropy. The last two features are the total variation distances from bare to pointer and from pointer to corrected. There are 19 fitted parameters per seed. Values below one damp the corresponding change in log probabilities. A zero copy coefficient still allows evidence through the signed correction if h is positive. The gate is a soft intervention on the final distribution. All memory reads still run and the error memory continues storing the original pointer residual.

The [training and selection code](study.py) fits a separate calibration model on 32,768 validation targets per seed. The chosen configuration gives non-header examples where the six original suffix candidates all missed 1.4 times the usual training weight. This is a retrospective label used for fitting and evaluation. The [single extra Triton kernel](stream.py) sees only the three predictive distributions and gate parameters. It never sees the true next byte or a speaker label mask.

## Reproduction

From `SSM-Models` in Ubuntu WSL on SM75, use the original verified [network and retrieval checkpoints](../README.md). Alternatively use the Windows export root and set `keys="$root/dialogue"`. Training requires the cached Tiny Shakespeare split. The evaluation downloads three pinned [MIT Shakespeare plays](https://github.com/TheMITTech/shakespeare/tree/6b82db852c7322dd33e95db347f0ddfc812c6409) to the new output directory and checks their SHA-256 digests. No play is used for fitting.

```bash
source ~/.venvs/sm75-native-2026/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
root=~/shakespeare-recurrent-20261219
keys=~/shakespeare-keys-20261219
out=$(mktemp -d)
pkg=shakespeare_recurrent.dialogue.trust
python -m "$pkg.study" "$root" "$keys" "$out"
python -m "$pkg.controls" "$root" "$keys" "$out"
python -m "$pkg.evaluate" "$root" "$keys" "$out"
python -m "$pkg.bench" "$root" "$keys" "$out"
python -m "$pkg.scenes" "$root" "$keys" "$out"
python -m "$pkg.verify"
python -m pytest -q shakespeare_recurrent/dialogue
```

[Verification](verify.py) checks the archived [checksums](artifacts/SHA256SUMS), selection, original target hashes, paired scores and numerical parity, then prints an exploratory paired resampling analysis. It needs no network or GPU. Reproduction writes separate outputs. The CLI sampler uses the archived coefficients, while the experiment runners use the coefficients in their output directory.
