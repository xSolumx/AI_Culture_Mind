# Whole-turn prediction and recurrent refinement

**Research author and maintainer** — Hayden Austin · 19 December 2026

[Research log and results](RESULTS.md) · [Study design](PLAN.md) · [Decision before outside scoring](DECISION.md) · [Parent dialogue model](../README.md) · [Selector calibration](../trust/README.md)

The [planner](model.py) predicts a 64-dimensional representation of the next speech from the dialogue so far. It can refine that prediction three times before producing the first byte. The strongest short exchanges came from **editing training lines**. The freely composed replies are still unreliable. This is a separate research sampler. The existing [fast sampler](../sample.ps1) remains available.

**Follow-up** · The [five-play architecture audit](../architecture/RESULTS.md) found that a constant plan matched the opening-loss gain. The data do not establish that three passes improve dialogue.

## Try an exchange on the RTX 2070 SUPER

From PowerShell in the repository root, run the [WSL launcher](sample.ps1). The first command displays source lines and training overlap. The second and third generate candidates directly from learned models.

```powershell
$play = '.\SSM-Models\shakespeare_recurrent\dialogue\plan\sample.ps1'
& $play -Mode restricted -Count 3 -Sources
& $play -Mode neural -Count 3
& $play -Mode word -Count 3 -Prompt "KING:`nWhat news from France? Is there a peace, or war?`n`nMESSENGER:`n"
```

Provide exactly one opening speech and the next speaker header. Both speaker names must start with a capital letter. Leave a blank line between them and terminate the prompt with a newline. The cast alternates by construction. The default prompt is Juliet asking whether Romeo will leave. Settings are `-Seed 3109 -Arm jepa3 -SampleSeed 41 -Temperature 0.77 -Batch 384 -Count 4`. Model seeds 3119 and 3137 are also available. The experimental word decoder only supports 3109 and jepa3. Compare `byte1`, `byte3`, `jepa1` and `jepa3` with other modes. Small proposal batches can leave no eligible replies.

| Mode | Candidate source | Recorded outputs |
|---|---|---|
| neural | Byte model constrained to training spellings | [16 scenes](artifacts/scenes_neural.json) |
| word | Separate word LSTM with a soft preference for topic words | [16 scenes](artifacts/scenes_word.json) |
| anchor (default) | Byte candidates plus word chains grown around a keyword | [16 scenes](artifacts/scenes_anchor.json) |
| restricted | Byte candidates plus one-word edits of training sentences | [16 development scenes](artifacts/scenes_restricted.json) and [8 new openings](artifacts/fresh.json) |
| hybrid | Byte candidates plus joined training clauses | [Early development traces](artifacts/hybrid.json) |

The command reads the local export under `C:/Users/HaydenLocal/Downloads/shakespeare-recurrent-sm75-2026-12-19`. It needs the parent `extended` and `dialogue` folders and the new `dialogue/plan` weights and fit reports. Pass an alternate WSL path with `-Models`. The [pinned training corpus](../../../pure_f4_delta_ssm_v1_3/data.py) must be cached in WSL. Git contains the code, traces and checksums. The weights stay local.

## Reproduce

Run from `SSM-Models` in WSL Ubuntu with the [parent models](../README.md#reproduce) already exported. Verification uses the [checked-in evidence](artifacts/SHA256SUMS). Training uses a fresh directory. Only scoring needs the three [checksum-pinned plays](corpus.py) downloaded on first use. New GPU runs can differ in binary hashes, timing and sampled text.

```bash
source ~/.venvs/sm75-native-2026/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
root=/mnt/c/Users/HaydenLocal/Downloads/shakespeare-recurrent-sm75-2026-12-19
keys="$root/dialogue"
p=shakespeare_recurrent.dialogue.plan
python -m "$p.verify" --export "$keys/plan"
python -m pytest -q shakespeare_recurrent/test_model.py shakespeare_recurrent/dialogue memory_structure/test_memory.py

out=$(mktemp -d)
python -m "$p.train" "$root" "$out"
python -m "$p.score" "$root" "$keys" "$out"
python -m "$p.echo" "$out"
python -m "$p.word" "$root" "$out"
python -m "$p.scenes" "$root" "$keys" "$out"
python -m "$p.openings" "$root" "$keys" "$out"
```

For the six early development prompts, run `python -m "$p.development" "$root" "$keys" "$out" anchor`. Replace `anchor` with `first` or `hybrid` for the earlier rules. The retired unrestricted editor in [the original traces](artifacts/scenes_edit.json) is preserved in Git at `d871f1b`. Use the current restricted editor for interactive tests.
