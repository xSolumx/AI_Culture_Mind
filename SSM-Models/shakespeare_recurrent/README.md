# Recurrent language model for Tiny Shakespeare

**Research author and maintainer** — Hayden Austin · 19 December 2026

[Results and research log](RESULTS.md) · [Protocol and prior work](PROTOCOL.md) · [Budget extension](EXTENDED.md) · [Preceding Duet study](../pure_f4_delta_ssm_v1_3/TREFOIL_RESULTS.md) · [Spin comparison](../memory_structure/RESULTS.md#what-to-take-from-shakespeare)

The [dialogue sampler](dialogue/README.md) adds learned retrieval and optional speaker selection to the 6,000-step model. See the [reply tests, repetition failures and SM75 costs](dialogue/RESULTS.md) for comparisons with the exact suffix selector.

The [selective retrieval study](dialogue/trust/RESULTS.md) tests a 19-parameter gate on Tiny Shakespeare and independently sourced Hamlet, Macbeth and Othello. The [optional sampler mode](dialogue/trust/README.md) uses calibration data from the historical validation split.

The [whole-turn planner](dialogue/plan/README.md) compares one and three refinement passes. [Reply swaps and generated scenes](dialogue/plan/RESULTS.md) separate recognition, neural generation and edits of training sentences.

The [architecture audit](dialogue/architecture/RESULTS.md) tests the same planner against a constant input, a changing memory query and direct conditioning inside the second LSTM. The previous sampler remains available.

The separate [relational memory study](dialogue/relations/README.md) learns what to look up next in a controlled test and measures [next-speaker prediction](dialogue/relations/SPEAKERS.md) on eleven plays.

## Run a trained model

In PowerShell from the repository root, the [launcher](sample.ps1) uses Ubuntu in WSL and the exported 3,000-step weights. The [sampler](sample.py) verifies the checkpoint and model source against its JSON report. Use `-Seed 3109`, `3119` or `3137` to select the training run and `-SampleSeed` to change the draw. Temperature zero uses greedy decoding. The first example runs the base network. The second adds the optional trained suffix selector.

```powershell
.\SSM-Models\shakespeare_recurrent\sample.ps1 -Prompt "JULIET:" -Length 384
.\SSM-Models\shakespeare_recurrent\sample.ps1 -Prompt "ROMEO:" -Length 512 -Copy -Models /mnt/c/Users/HaydenLocal/Downloads/shakespeare-recurrent-sm75-2026-12-19/extended
```

The local Windows export directory is `C:/Users/HaydenLocal/Downloads/shakespeare-recurrent-sm75-2026-12-19`. The 3,000-step and 6,000-step model directories are named `light` and `extended`. Each contains three pairs of checkpoint and report files and three equivalent pairs for retrieval. The trained weights are local. The repository stores source and benchmark evidence. An ordinary sample from an exported model needs neither a teacher nor a corpus.

## Design

The [network](model.py) embeds raw bytes at width 192. A first LSTM reads normalized embeddings. A second reads the normalized output of the first. Their outputs sum before a residual attention read over the last 128 recurrent outputs. Six queries share two sets of keys and values with rotary positions. A 200-unit SwiGLU residual layer precedes a normalized, tied byte classifier. Total trainable weights are 856,512. No Spin features, learned address table or Duet layers are required. The optional [selector](../pure_f4_delta_ssm_v1_3/dynamic_keys.py) learns a distribution over keeping that prediction and copying a byte after the most recent occurrence of each matching suffix of length one through six.

The [SM75 decoder](decode.py) uses a table of the first cell's input projection for all 256 byte IDs. Only the hidden-state contribution changes with the history. Triton kernels apply the four LSTM gates, update state and reuse the [local attention ring and SwiGLU kernels](../pure_f4_delta_ssm_v1_3/trefoil_fast.py). A CUDA graph records one step. Short prompts use full forward passes until the 128-byte cache is filled. The model keeps its recurrent state across cache wraps. The [optional copy step](../pure_f4_delta_ssm_v1_3/trefoil_copy.py) searches up to 4,096 previous positions. Its input history includes an extra five bytes to compare the longest suffix.

## Reproduce on SM75

Start in `SSM-Models` with the [native environment](../hybrid_memory_v1_4/SM75_NATIVE_RUNTIME.md), the pinned [Tiny Shakespeare cache](../pure_f4_delta_ssm_v1_3/data.py) and the complete [Trefoil study output](../pure_f4_delta_ssm_v1_3/TREFOIL_RESULTS.md#reproduce), including teacher, student, distilled Mamba-3, scores and policies. The small Duet demo export alone lacks the complete teacher and control set. The following uses the original local WSL directory. Set `base` to a reproduced study on other machines. Use a new output directory to preserve prior results.

```bash
source ~/.venvs/sm75-native-2026/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
base=~/trefoil.ZPWd5pwe
out=$(mktemp -d)
python -m pytest -q shakespeare_recurrent/test_model.py
python -m shakespeare_recurrent.train "$base" "$out/main"
python -m shakespeare_recurrent.train "$base" "$out/light" --lr 0.005 --dropout 0.025 --seeds 3109 3119 3137
python -m shakespeare_recurrent.train "$base" "$out/extended" --steps 6000 --lr 0.005 --dropout 0.075 --seeds 3109 3119 3137
python -m shakespeare_recurrent.train "$base" "$out/direct" --lr 0.005 --dropout 0.025 --direct
python -m shakespeare_recurrent.train "$base" "$out/noattention" --lr 0.005 --dropout 0.025 --without-attention
python -m shakespeare_recurrent.evaluate "$base" "$out" --extended
python -m shakespeare_recurrent.breakdown "$base" "$out"
python -m shakespeare_recurrent.context "$base" "$out"
python -m shakespeare_recurrent.timing "$base" "$out"
python -m shakespeare_recurrent.timing "$base" "$out" --repeat
python -m shakespeare_recurrent.generation "$base" "$out"
python -m shakespeare_recurrent.sample "$out/light" --prompt 'KING LEAR:' --copy
```

[Training](train.py) uses validation for development. [Evaluation](evaluate.py) fits the optional copy policies on training data before loading the test slice. It checks the original target and teacher digests, verifies the longer stream prefix and re-scores both references. [Loss breakdown](breakdown.py) checks every category against the full test result. [Timings](timing.py) require a quiet GPU. [Sample audit](generation.py) measures exact training overlap in generated bytes only.

The [diagnostic plan](DIAGNOSTICS.md) explains the [matched-context experiment](context.py), passage resampling, speaker and word categories and text overlap checks.

Run `python -m shakespeare_recurrent.verify` from `SSM-Models` to check the stored JSON evidence and [normalized hashes](artifacts/SHA256SUMS). Pass `--export /path/to/export` to check the local model and selector files too. The timing repeat reverses the order of models and retrieval settings within each seed, preserving the first run.
