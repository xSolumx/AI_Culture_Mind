# A fixed plan recovers the byte gain. Repeated reads mostly help spelling.

19 December 2026 · [Reproduce and verify](README.md) · [Primary design](PLAN.md) · [State follow-up](STATE.md) · [Previous results](../plan/RESULTS.md)

**Decision. Keep the recurrent backbone and calibrated retrieval as references. Retire the three-pass planner as the presumed source of better dialogue.** A constant plan recovered the opening-loss gain. Changing the query while writing helped strongly against a single read, but about 85% of its net saved bits occurred inside words. A simple count of shared words almost matched its reply selection accuracy. These are recognition and likelihood experiments. The existing generator is unchanged.

## The experiment that changed the interpretation

The earlier study found that a plan from the wrong exchange hurt prediction. This can happen if the wrong plan adds noise even when the right one carries little useful information. Two better controls remove the turn-specific signal.

- **Constant** trains the [same three-pass network](../plan/model.py) on zeros in place of all four historical rows. Its history encoder receives no useful input. The remaining layers can still learn a single shared correction conditioned on the frozen decoder state.
- **Training mean** replaces each predicted plan with the average of 6,179 training predictions from that seed, without rescaling it. With dropout off, the original residual is linear in the plan for any fixed decoder state. This gives the mean logit correction exactly, before the softmax.

The backbone always sees the real 512-byte history when scoring a genuine reply. A constant plan removes only the planner's access to dialogue. Historical word and speaker information still reaches the LSTMs.

| Model or intervention | Opening bits/byte ↓ | Pair accuracy | Margin | Word-matched accuracy |
|---|---:|---:|---:|---:|
| Frozen recurrent | 2.10347 | 57.55% | 0.00715 | 52.92% |
| Byte loss, one pass | 2.09244 | 56.53% | 0.00822 | 51.20% |
| Byte loss, three passes | 2.09199 | 56.59% | 0.00821 | 55.67% |
| JEPA, one pass | 2.09161 | 57.52% | 0.00942 | 54.30% |
| JEPA, three passes | 2.09177 | 57.40% | 0.00873 | 54.30% |
| JEPA, other history's plan | 2.09260 | 54.84% | 0.00520 | 51.89% |
| JEPA, latest speech only | 2.09297 | 56.76% | 0.00840 | 53.26% |
| JEPA, earlier rows reversed | 2.09180 | 57.31% | 0.00875 | 54.98% |
| JEPA, metadata only | 2.10465 | 55.74% | 0.00797 | 56.70% |
| JEPA, training mean | **2.09070** | 57.17% | 0.00693 | 54.64% |
| Constant | **2.09071** | 57.14% | 0.00694 | 53.61% |

Three-pass JEPA cost 0.00106 more bits/byte than the constant control, with a paired 95% range of +0.00049 to +0.00163. Its preference rate was 0.26 percentage points higher, range −1.46 to +1.98. Its mean margin improved by 0.00180, range +0.00059 to +0.00297. There is a small ranking signal. It did not earn the extra computation on opening likelihood. Held-out Tiny Shakespeare validation also favored constant, 1.96923 versus 1.97122.

Adding the heads to calibrated retrieval gave 1.96245 for JEPA, 1.96143 for constant and 1.96042 for the training mean, versus 1.96562 for retrieval alone. This transfer uses the [prior calibration budget](../trust/RESULTS.md). A training-mean correction could be folded into the last projection if a separate speed and whole-text study supports it.

## Did the three passes learn the order of turns?

The three iterations always receive the same initial summary. They can transform it but cannot consult an omitted word. With the [past speech vectors](../plan/model.py) perturbed at evaluation, the full-reply cosine assignment scored 55.24% with the full planner, 55.48% with just the last speech, 55.91% with earlier rows reversed and 52.33% with only metadata. Dropping old turns also reduced mean genuine cosine from 0.03186 to 0.02043. Earlier context affects the representation without providing a clear assignment advantage. The paired range for full minus latest-only accuracy is −1.89 to +1.43 percentage points.

On 97 word-matched pairs, three-pass cosine assignment reached 52.58% for whole replies and 52.92% for the same openings as the byte model. The earlier 61.45% was an equal-play mean on 82 different pairs. This audit pools pairs and uses new plays. Those comparisons cannot by themselves explain the earlier estimate. The original 82 had no overlap between the first full reply and the second history. Length could still bypass the vocabulary control on 29. In the broader earlier sample, 41 of 960 full replies reached into the later history. This affects interpretation of whole-reply diagnostics. The short byte comparisons were already disjoint.

## Changing the query while writing

Both [readers](read.py) learn the same 56,435 parameters. Project recurrent states to 64 dimensions, score by normalized similarity and learned recency, and allow abstention. Each of 511 visible history states supplies a learned embedding of its observed successor byte. Combine the weighted value with the current decoder state to adjust logits. The fixed reader queries once at the reply header. The adaptive reader queries with the latest state after every byte. Neither writes incoming reply bytes into the prefix bank. Both use causal recurrent states while generating. The adaptive head performs more query work.

| Play | Same-role pairs | Strict pairs | Fixed accuracy | Adaptive accuracy | Calibrated retrieval |
|---|---:|---:|---:|---:|---:|
| Antony and Cleopatra | 311 | 42 | 53.27% | 63.77% | 62.81% |
| Julius Caesar | 202 | 20 | 58.25% | 70.46% | 67.16% |
| The Merchant of Venice | 195 | 5 | 58.63% | 70.60% | 71.45% |
| A Midsummer Night's Dream | 145 | 9 | 56.09% | 75.63% | 74.94% |
| The Two Gentlemen of Verona | 291 | 21 | 58.30% | 77.21% | 75.14% |
| **Pooled** | **1,144** | **97** | **56.70%** | **71.04%** | **69.73%** |

The adaptive reader met the [directional test](PLAN.md) on both populations. On all 1,144 same-role pairs, it lowered loss from 2.09122 to 2.03656, change −0.05465 [−0.05961, −0.05001], and improved accuracy by 14.34 points [11.68, 17.02]. On the 97 strict pairs, loss fell from 2.21952 to 2.19453 and accuracy rose from 52.92% to 59.45%, change +6.53 points [−1.72, 15.12]. The smaller sample leaves uncertainty. The prior calibrated reader scored 1.96562 on the larger set and 2.09526 on the strict set. Its accuracy difference from the adaptive reader on the larger set is uncertain.

Swapping just the adaptive bank across histories dropped accuracy to 32.81%. The fixed reader fell to 55.74%. The [same adaptive weights](intervene.py) with no accessible entries scored 57.34%. Rotating values by 97 places with keys intact gave 50.61%. The learned alignment matters.

### What the reader reads

| Genuine target class | Bytes per seed | Fixed bits/byte | Adaptive bits/byte | Share of net bits saved |
|---|---:|---:|---:|---:|
| First ASCII letter of a run | 22,444 | 4.02143 | 3.99526 | 10.52% |
| Later ASCII letters | 62,059 | 1.64656 | 1.56982 | 85.34% |
| Other bytes | 25,734 | 1.43755 | 1.42858 | 4.14% |

This table weights individual bytes. All other opening scores weight replies equally. A word containing an apostrophe has two letter runs. The categories are assigned after scoring. A separate causal check applies the adaptive query only when the **previous** byte is a letter and uses the initial query elsewhere. It kept 69.26% accuracy at 2.04887 bits/byte. Updating only after nonletters yielded 63.43% at 2.09157. Holding the query fixed with adaptive weights gave 54.81% at 2.10388. This supports a strong spelling contribution. It does not identify the linguistic purpose of every saved bit.

### Why accuracy is easy to overinterpret

Count distinct words shared between a reply opening and a candidate history, and choose the assignment with the larger sum. The [count baseline](lexical.py) gives 706 correct, 263 wrong and 175 tied assignments, **69.36%** with half credit for ties. The adaptive reader beats it by 1.68 points [−0.92, 4.28]. Even the strict rule only matches word presence over the entire prefix. Counting overlap with the **last speech** alone scores 59.79% on those pairs.

On the 48 strict pairs where both counters tie, the adaptive reader scored 59.72% [48.61, 70.14] and three-pass JEPA scored 48.61% [40.28, 56.94] using byte likelihood. Comparing predicted plans directly with the embeddings of the candidate openings gave 59.03% [50.69, 67.36]. That possible recognition signal merits a separate test. On the 55 pairs where both counts tie in the broader, separately constructed set, the same cosine test got 49.09%. These are post hoc controls. More than half the 48 strict pairs come from Antony and Cleopatra.

| Stage | All opening bits/byte | All pairs | 263 pairs where word overlap favors the swap |
|---|---:|---:|---:|
| Frozen recurrent | 2.10347 | 57.55% | 53.36% |
| Exact suffix selector | 2.03123 | 65.79% | 47.28% |
| Learned pointer including suffixes | 1.99406 | 68.68% | 47.15% |
| Signed error correction | 1.98829 | 68.97% | 46.01% |
| Calibrated retrieval | 1.96562 | 69.73% | 45.75% |
| Separate adaptive reader | 2.03656 | 71.04% | 47.02% |
| Same reader, last speech and next label only | 2.07216 | 68.50% | 56.78% |

The drop on misleading words already appears with exact suffixes. It cannot be assigned solely to the learned keys. On that subset, calibrated retrieval still improved genuine loss from 2.08624 to 1.99661. Higher likelihood of the genuine speech can coexist with even larger gains for the distractor.

Restricting the adaptive bank to the last turn increased misleading-case accuracy by 9.76 points [4.44, 15.08] and reduced pooled accuracy by 2.53 points [−4.66, −0.29]. Earlier positions help elsewhere. Their removal cost 0.03560 bits/byte overall. Recurrent keys and decoder states still encode the full history in every mask condition. Selecting a mask after seeing which answer overlaps would leak the label.

## What if the plan changes the recurrent state?

The [follow-up](STATE.md) let a learned input modify the second LSTM at every step, starting at the last byte of the responding header. This runs the actual frozen second LSTM and its attention path. A zero shift matched original logits exactly on the checked windows across the three seeds. The [implementation](state.py) compares a 192-parameter bias with a 12,480-parameter bias plus a linear map of the centered JEPA plan. Validation loss favored the bias on each seed, averaging 1.98216 versus 1.98317. This uses a new injection point and learning rate on the same plays. It is exploratory.

| Second LSTM input | Opening bits/byte | Same-role accuracy | Strict accuracy |
|---|---:|---:|---:|
| No adjustment | 2.10347 | 57.55% | 52.92% |
| Shared bias | 2.10465 | 57.37% | 52.92% |
| Bias plus predicted plan | 2.10523 | 56.06% | 53.26% |
| Same fit, mean plan | 2.10467 | 57.37% | 53.26% |
| Same fit, wrong plan | 2.10548 | 54.57% | 48.80% |

Relative to the shared bias, conditioning cost 0.00058 bits/byte [0.00021, 0.00096]. Relative to swapping the plan it saved a small, uncertain 0.00025 bits/byte. Moving the existing signal inside the recurrence did not fix it. This leaves joint training and other targets open.

## Research log and next decision

The [training runs](train.py) used the original Tiny Shakespeare training slice, parent hashes and 600 batches of 64 speeches per seed. Only the first 96 available bytes received byte supervision. The constant and read heads used peak learning rate 0.002, the state experiment 0.00025. No checkpoint selection. All ran on an RTX 2070 SUPER. See [3109](artifacts/fit_3109.json), [3119](artifacts/fit_3119.json), [3137](artifacts/fit_3137.json) and the state runs for [3109](artifacts/state_3109.json), [3119](artifacts/state_3119.json) and [3137](artifacts/state_3137.json).

[Five additional plays](corpus.py) shared zero of 97,194 normalized 12-word windows with Tiny Shakespeare. The Tempest was excluded during data checks for overlap. Hold fixed the ordered speakers and compare the two possible assignments of replies to 512-byte histories. Each reply is scored on 12–64 available opening bytes. Margin is summed swapped loss minus summed genuine loss. The original pairing produced 1,195 role pairs and 98 strict pairs. Excluding full-reply overlap left 1,144 and 97. The populations are paired separately and may share speeches. They are never added together.

[Resampling](verify.py) uses 10,000 draws of pairs within each play, keeping seed results together and preserving each play's pair count. Brackets give central 95% ranges conditional on these seeds, plays and pairings. Neighboring examples can share history and the many exploratory comparisons are unadjusted. [Raw observations](artifacts/audit.json.gz), [interventions](artifacts/regions.json.gz) and [overlap counts](artifacts/lexical.json) are retained. [Dialogue response selection work](https://aclanthology.org/2020.acl-main.55/) motivates caution about swapped responses that could still be acceptable.

**Next architecture decision.** Keep byte retrieval for local prediction. Separate the question of what to say from how to spell it. First test an explicit speaker-conditioned representation of who did what to whom. Give it paired histories with the same words, names, recent overlap and length but different agents, negations or commitments. Require a change in its chosen reply when the roles change and stability when only incidental wording changes. Compare against a constant state, the last speech and both count baselines. Train only from the training slice, audit ambiguous alternatives, and reserve new text for evaluation. Test free generation separately before adding any new component to the sampler. More passes over the same compressed summary have low priority.
