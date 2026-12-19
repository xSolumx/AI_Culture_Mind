# What the Shakespeare dialogue model remembers

**Research author and maintainer** — Hayden Austin · 19 December 2026

[Findings and decisions](RESULTS.md) · [Primary comparison before fitting](PLAN.md) · [Recurrent input follow-up](STATE.md) · [Original planner](../plan/README.md) · [Retrieval and local generation](../README.md)

The experiments distinguish three effects that can improve a reply score. A head can adapt the frozen model to dialogue openings, retrieve useful text from earlier speech, or predict something about the next turn. Only the last would support the original claim about planning. A shared input recovered the improvement in opening loss. An adaptive read helped predict bytes, especially letters inside words. We retained the existing sampler.

The [relational follow-up](../relations/README.md) leaves the planner unchanged and tests directed retrieval on [paired paths](../relations/RESULTS.md) and [real speaker changes](../relations/SPEAKERS.md).

## Run the checks

From `SSM-Models`, the first command needs Python and NumPy. It reads the [recorded evidence](artifacts/SHA256SUMS) without PyTorch, GPU, original plays or checkpoints. On the local WSL setup, use the second command to verify the exported weights and reports too.

```bash
p=shakespeare_recurrent.dialogue.architecture
python -m "$p.verify"
root=/mnt/c/Users/HaydenLocal/Downloads/shakespeare-recurrent-sm75-2026-12-19
python -m "$p.verify" --export "$root/dialogue/architecture"
python -m pytest -q shakespeare_recurrent/test_model.py shakespeare_recurrent/dialogue memory_structure/test_memory.py
```

## Reproduce the experiments on SM75

Run from `SSM-Models` in the WSL environment using the verified [parent](../../README.md), [dialogue readouts](../README.md) and [planner](../plan/README.md) folders. The pinned Tiny Shakespeare data must already be cached. The [corpus loader](corpus.py) downloads five plays for evaluation with SHA-256 checks. No additional text enters training. Use one fresh output directory for all commands.

```bash
source ~/.venvs/sm75-native-2026/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
p=shakespeare_recurrent.dialogue.architecture
root=/mnt/c/Users/HaydenLocal/Downloads/shakespeare-recurrent-sm75-2026-12-19
keys="$root/dialogue"
plans="$keys/plan"
out=$(mktemp -d)
python -m "$p.train" "$root" "$plans" "$out"
python -m "$p.evaluate" "$root" "$keys" "$plans" "$out"
python -m "$p.lexical" "$out"
python -m "$p.intervene" "$root" "$out"
python -m "$p.state" "$root" "$plans" "$out"
```

[Training](train.py) fits the constant control and [matched readers](read.py). The [evaluation](evaluate.py) produces `audit.json`. The [word overlap baseline](lexical.py) and [read interventions](intervene.py) produce `lexical.json` and `regions.json`. The [state experiment](state.py) fits two more variants per seed and writes `state_<seed>.json`. The saved [primary observations](artifacts/audit.json.gz) and [read interventions](artifacts/regions.json.gz) use gzip-compressed JSON. Each paired measurement stores the mean genuine loss and the sum of swapped losses minus the sum of genuine losses. For latent comparisons loss means negative cosine. Word counts are for selection only. ASCII letter runs define the three position columns in order of initial letters, later letters, and all other bytes. GPU runs may vary slightly.

The [offline audit](verify.py) compares the archived export against this run. Refit checkpoints can have different hashes. The six experimental heads and controls per seed, including the training mean, are kept locally under `Downloads/shakespeare-recurrent-sm75-2026-12-19/dialogue/architecture`. No new mode was added to the user-facing sampler.
