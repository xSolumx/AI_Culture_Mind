# Recurrent Tiny Shakespeare on a Turing GPU

**Research author and maintainer** — Hayden Austin · 19 December 2026 · RTX 2070 SUPER · Ubuntu under WSL · FP32

[Run the model](README.md) · [Study design and precedents](PROTOCOL.md) · [Additional budget](EXTENDED.md) · [Secondary analyses](DIAGNOSTICS.md) · [Verify records](verify.py)

## Decision

Use the two-layer LSTM with one local attention layer as the new Shakespeare reference. On the [primary test](artifacts/quality.json) it scored **2.19211 bits per byte** at the same student target count as Duet (2.22762) and distilled Mamba-3 SISO (2.22539). It beat both on all three seeds. The reduction in byte perplexity is 2.43% and 2.28% respectively. The longer schedule improves the mean further to **2.17705** at twice the training exposure. For generation with a substantial history, the longer model with the optional suffix selector scored **1.99599** at 4,096 bytes. All three models benefited from that selector.

These results support this particular architecture and training recipe on the existing Tiny Shakespeare split. They do not isolate recurrence as the cause. The text and test split were used in earlier work. The three seeds share a corpus and are insufficient to claim general superiority over selective state-space models. Generated text still has poor syntax and continuity.

## Research log

The [three-view comparison](../memory_structure/RESULTS.md#what-to-take-from-shakespeare) concerned which repeated suffix to trust. At 4,096 bytes on validation, the original Duet selector scored 1.920716, one vector view 1.919243 and Spin with three representations 1.919271. The difference between the rotation methods was 0.000028 bits per byte. The underlying Duet weights were identical within each seed. Separately, [Pure Spin v1.2](../pure_spin_ssm_v1_2/FRONTIER_TRAINING_RESULTS.md) lost its own matched text tests to Mamba-2. Its better results on supplied symmetries did not establish a language advantage.

I selected a stacked nonlinear recurrent network after reading [SHA-RNN](https://arxiv.org/pdf/1911.11423), [AWD-LSTM](https://arxiv.org/abs/1708.02182), [Griffin](https://arxiv.org/abs/2402.19427) and [Samba](https://arxiv.org/abs/2406.07522). SHA-RNN is the nearest byte-model precedent. It used substantially larger layers and a different attention placement on enwik8. The [local implementation](model.py) compresses the prefix into two LSTM states, then lets one attention layer select recent recurrent outputs. It shares the embedding and classifier weights. A separate [suffix policy](../pure_f4_delta_ssm_v1_3/dynamic_keys.py) can retrieve continuations directly from the current history. Original Duet and Mamba code and weights remain unchanged.

The [trainer](train.py) uses only the chronological 90% training slice of [pinned Shakespeare bytes](../pure_f4_delta_ssm_v1_3/data.py). The final two slices are 5% each. Every 3,000-step run used 6,144,000 training targets, with identical seeded windows, 120 warmup steps, cosine decay to one tenth of peak, AdamW, gradient clipping at one and masks held fixed across time. The distilled loss weights hard cross entropy by 0.65 and teacher cross entropy by 0.35 times temperature squared, at temperature 1.5. Each seed uses the same independent frozen three-stage Shakespeare teacher as its two reference students. No synthetic examples, additional plays, external teachers or pretrained weights entered training. The [earlier students](../pure_f4_delta_ssm_v1_3/TREFOIL_RESULTS.md) used HarmonicMuonAdamW and Duet had additional losses.

| Development seed 3109 | Validation 256 | Test 256 | Parameters |
|---|---:|---:|---:|
| Initial, 0.0035 peak LR and 10% dropout | 2.02039 | 2.21509 | 856,512 |
| Selected, 0.005 peak LR and 2.5% dropout | 1.97456 | 2.17750 | 856,512 |
| Selected schedule without teacher | 2.00860 | 2.24286 | 856,512 |
| Selected schedule without attention | 1.99586 | 2.19854 | 758,016 |
| 6,000 updates, 0.005 peak LR and 7.5% dropout | 1.94614 | 2.16590 | 856,512 |

Selection used final validation on 3109. Both learning rate and regularization changed in development. Removing the teacher cost 0.06536 test bits per byte on this seed. Removing attention cost 0.02104 and removed 98,496 parameters. This second comparison cannot separate attention from capacity. The longer schedule changed both dropout and training duration. It used the same first 6,144,000 targets and another 6,144,000 from the same training slice. Every run used its last weights. Some training runs overlapped on the GPU. Recorded training times include validation and are unsuitable for speed comparisons.

## Paired quality

The [evaluator](evaluate.py) checks teacher, model, train and target hashes, replays the actual saved Duet and upstream Mamba-3 SISO checkpoints and verifies the original 128 and 256 scores. The primary test covers 55,552 targets in 217 contiguous windows. All scores use causal full-sequence forward passes with a reset every window. Lower is better. The first three rows are matched on targets and teacher. Mamba-3 has 822,216 parameters versus Duet's 858,816 and the new model's 856,512. Compute and optimization differ.

| Without retrieval | Validation 256 mean | Test 3109 | Test 3119 | Test 3137 | Test 256 mean | Test 128 mean |
|---|---:|---:|---:|---:|---:|---:|
| Duet | 1.99255 | 2.20880 | 2.22640 | 2.24766 | 2.22762 | 2.24823 |
| Mamba-3 SISO | 1.98965 | 2.21657 | 2.23173 | 2.22787 | 2.22539 | 2.24728 |
| Recurrent, 3,000 steps | 1.97725 | 2.17750 | 2.20705 | 2.19178 | **2.19211** | **2.21302** |
| Recurrent, 6,000 steps | 1.94973 | 2.16590 | 2.17457 | 2.19068 | 2.17705 | 2.19874 |

The [paired breakdown](artifacts/breakdown.json) shows that the 3,000-step model won 168 of 217 seed-averaged windows against Duet and 158 against Mamba-3. Resampling contiguous groups of eight windows with the three seeds fixed gave 95% ranges for the mean differences of [−0.04732, −0.02561] and [−0.05248, −0.01804]. The ranges measure sensitivity to passages on this particular test split.

| Test 256 category | Bytes | Duet | Mamba-3 | Recurrent 3,000 | Recurrent 6,000 |
|---|---:|---:|---:|---:|---:|
| Uppercase speaker headers | 4,131 | 4.34350 | 4.36264 | **4.02774** | 4.20830 |
| First letters of runs | 9,758 | 3.96641 | 3.96125 | 3.95307 | **3.93438** |
| Other letters | 28,709 | 1.74204 | 1.74957 | 1.73068 | **1.69574** |
| Spaces and newlines | 10,437 | 0.64953 | 0.64992 | 0.64555 | **0.62319** |
| Other bytes | 2,517 | 4.09611 | **3.94817** | 4.02849 | 3.96358 |
| All except headers | 51,421 | 2.05763 | 2.05369 | 2.04464 | **2.01387** |

Headers account for **66%** of the primary improvement over Duet and **75%** against Mamba-3. Excluding them, both recurrent schedules still beat both references on every seed. The longer run gets worse at headers while improving elsewhere. The [labels](breakdown.py) are purely for analysis and omit mixed-case speaker titles. A lower loss inside words does not demonstrate understanding of the dialogue.

## Where the longer context helps

The optional selector trains on 98,304 additional training targets per model with the [same 500-update procedure](../pure_f4_delta_ssm_v1_3/trefoil_keys.py). It never trains on validation or test. On the full 256 test with retrieval, Duet scored 2.18341, Mamba-3 2.18082, the 3,000-step model 2.14979 and the 6,000-step model 2.13242.

The [fixed-target study](artifacts/context.json) uses 53,248 targets at **every** length. Each cell gives base / with retrieval. The target set differs from the full 256 test above.

| Reset interval | Duet | Mamba-3 | Recurrent 3,000 | Recurrent 6,000 |
|---|---:|---:|---:|---:|
| 256 | 2.21661 / 2.17421 | 2.21331 / 2.17089 | 2.18276 / 2.14207 | 2.16477 / 2.12200 |
| 512 | 2.20657 / 2.12385 | 2.20305 / 2.11973 | 2.17329 / 2.09295 | 2.15601 / 2.07384 |
| 1,024 | 2.20101 / 2.08369 | 2.19743 / 2.08073 | 2.16789 / 2.05608 | 2.15095 / 2.03713 |
| 2,048 | 2.19791 / 2.05471 | 2.19423 / 2.05247 | 2.16475 / 2.02973 | 2.14769 / 2.01053 |
| 4,096 | 2.19672 / 2.03863 | 2.19329 / 2.03781 | 2.16373 / 2.01495 | 2.14694 / **1.99599** |

For the 6,000-step model, extending both reset intervals from 256 to 4,096 saved 0.12601 bits per byte. [Extending only the suffix history](context.py) brought 2.12200 down to 2.01418, recovering 85.6% of that gain. Extending only the model state brought it to 2.10417. The history-only fraction was also 85.3% for the 3,000-step model, 84.9% for Duet and 85.6% for Mamba-3. Effects can interact. This result concerns longer intervals between resets. Most suffix matches can be much closer than 4,096 bytes.

## Batch-one decoding

The [first timing](artifacts/speed.json) and [reversed-order repeat](artifacts/speed_repeat.json) use the same validation prefix, 128 teacher-forced steps and 128 greedy steps per repeat. Numbers are medians over three seed medians of nine synchronized repeats. Each cell gives first / reversed order. Prefill covers 128 bytes with cache creation. [Measurement code](timing.py) excludes graph capture, table construction, CPU display and stochastic sampling. Timing was isolated from training.

| Model | Greedy ms/byte | Fixed trace ms/byte | Prefill ms | State bytes |
|---|---:|---:|---:|---:|
| Duet fused | 0.07395 / 0.07263 | 0.05828 / 0.05805 | 2.22 / 2.25 | 131,088 |
| Mamba-3 SISO | 0.20171 / 0.20252 | 0.12470 / 0.12549 | 4.89 / 4.96 | 311,040 |
| Recurrent 3,000 | 0.05289 / 0.05391 | 0.04697 / 0.04665 | 2.71 / 2.68 | 68,616 |
| Recurrent 6,000 | 0.05372 / 0.05385 | 0.04724 / 0.04646 | 2.71 / 2.68 | 68,616 |
| Duet + retrieval | 0.09469 / 0.09438 | 0.08709 / 0.08198 | 13.12 / 12.88 | 147,492 |
| Mamba-3 + retrieval | 0.22198 / 0.17446 | 0.14034 / 0.16921 | 17.00 / 15.19 | 327,444 |
| Recurrent 3,000 + retrieval | 0.08282 / 0.08298 | 0.07468 / 0.07293 | 12.30 / 12.41 | 85,020 |
| Recurrent 6,000 + retrieval | 0.08442 / 0.08373 | 0.07289 / 0.07551 | 12.49 / 12.54 | 85,020 |

The 3,000-step model generated greedily 1.35–1.40× as fast as fused Duet. Duet prefills faster without retrieval. The [new decoder](decode.py) also allocates 789,504 bytes of shared precomputed gate tables and biases. Duet uses 396,288 bytes of shared tables. State counts exclude these, weights and CUDA graph allocations. The smaller recurrent state alone does not imply a smaller total footprint at batch one.

Mamba-3's greedy samples clustered around 0.127 and 0.20 ms/byte. The [earlier timing](../pure_f4_delta_ssm_v1_3/TREFOIL_RESULTS.md#batch-one-inference-on-sm75) was close to the lower cluster. The current greedy medians are sensitive to that variation. The more stable fixed-input measurement shows a 2.65–2.69× throughput ratio over Mamba-3. The comparison uses the same upstream Triton SISO step described in the prior study. The optimized recurrent step changed zero top choices in the measured traces. Maximum absolute differences were below 0.00009 without retrieval and 0.00013 with it. SISO had two changed top choices per 384 positions in each setting and a maximum trace loss difference below 0.00058 bits per byte. All quality results above use full forward passes.

## Generation and limits

The [54 unfiltered samples](artifacts/samples.json) contain three 512-byte continuations for each seed and model setting in the [sample plan](DIAGNOSTICS.md). The median longest exact span also present in training was 21 bytes for Duet, 20 for the 3,000-step model and 23 for the 6,000-step model. With retrieval these medians were 21, 19 and 21. The maximum of 33 bytes was a Henry VI title and speaker line. This small probe cannot rule out memorization. Generated dialogue still confuses speakers and invents words such as “mainstor”. The next useful test is whether longer retrieval can help choose the next word in dialogue without relying on speaker labels. The strongest evidence here is for byte prediction and efficient incremental execution.

## Records

The [initial design](PROTOCOL.md) was committed at `b4fff01`, the first training implementation at `a26956f` and the [extension](EXTENDED.md) at `edb9023`. The 3,000-step development run with the lower dropout started before the extension note. That note precedes its result, all extended runs and new test evaluation. The first trainer's hash differs because imports and dictionary syntax were formatted after the initial screen. The [diagnostic definitions](DIAGNOSTICS.md) and [context code](context.py) were in `aa25143` before evaluation. The reversed timing repeat was added after seeing variability. The [six JSON records](artifacts/SHA256SUMS) use SHA-256 with normalized LF line endings. The [verification command](README.md#reproduce-on-sm75) additionally checks raw checkpoint hashes when supplied a local export.
