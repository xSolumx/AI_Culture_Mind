# What the Shakespeare planner learns

19 December 2026 · [Run the models](README.md) · [Design and prior research](PLAN.md) · [Choice before scoring](DECISION.md) · [Raw paired measurements](artifacts/score.json)

**The planner learns some information about which speech comes next. Free generation still struggles to form grammatical sentences and keep track of who did what.** Three passes and a whole-turn prediction loss narrowly met the directional comparison on the outside plays. The effect is small, depends on weighting and did not carry consistently to Tiny Shakespeare. Keep this experimental.

**Later evidence** · In the [five-play controlled comparison](../architecture/RESULTS.md), a shared plan matched or improved the byte loss, and the whole-reply assignment advantage weakened. The original 82 strict pairs had no reply crossing into the alternative history, although 29 pairs had at least one reply longer than the word-matched opening. In the broader 960, 41 full replies reached into the alternative history. The byte tests used short openings throughout. The follow-up excludes such pairs from all comparisons.

## What the model actually said

A selected example from [16 development scenes](artifacts/scenes_restricted.json), with a supplied opening from Romeo and Juliet, supplied speaker names and three model-selected replies. Capitalization and punctuation are preserved.

> **JULIET** (prompt)
>
> Wilt thou be gone? it is not yet near day.
>
> **ROMEO**
>
> I shall be gone and live, or stay and die.
>
> **JULIET**
>
> Will you not stay awhile?
>
> **ROMEO**
>
> Ay, to be murder'd by your enemies.

The source sentences are in the training data. The first is from the same balcony exchange. The editor changed **must → shall**, **Can → Will** and **his → your**. Without the planner's ranking terms, the same candidate pools yielded “I will be gone and live, or stay and die.”, “Stay, yet; I'll go alone.” and the same third reply. Each comparison uses the planned history so this is a local choice comparison. The fourth planned line was “All these the enemies to your poor bark.” The model lost the scene.

The [byte model with no prototype proposals](artifacts/scenes_neural.json) opened with “Why, having is well given me to be gone?” The [word model](artifacts/scenes_word.json) opened with “I will not call me speak.” The [keyword sampler](artifacts/scenes_anchor.json) opened with “I shall not be gone.”, then asked “What, will you be gone?” and produced “I thank you must be gone.” Better surface grammar in the first excerpt comes largely from borrowing.

After development, [eight more prompts](openings.py) were committed at `1fe449b` before running the unchanged restricted search. Their longest continuous training matches were two or three words. In the [full outputs](artifacts/fresh.json), “The gates are shut. How shall we save the town?” drew “The gates shall never be open'd.”, then “Are you all resolved to give their voices?” A request to leave a ring drew “I take thy leave with many thousand thanks.” The brother asking forgiveness drew “By heaven, I would not do thee so much ease.” All 32 selections were single-word edits, including **then → never** for the gates. The planner changed 12 selections. These are qualitative examples with no blind quality ratings.

## Research log

1. The [previous retrieval experiment](../trust/RESULTS.md) improved compression while leaving the correct-reply test unresolved. The [literature review](PLAN.md) motivated a whole-turn prediction target, a shared recurrent cell, and separate tests for predicting and choosing a reply. Training uses the chronological 90% Tiny Shakespeare slice. The base model, suffix selector, learned pointer and error correction stay frozen. Only the transfer and sampling runs use the prior trust policy, which used an extra 32,768 validation targets.
2. Of 6,189 delimited training speeches, 6,179 had 512 preceding bytes. These contained 920,373 speech bytes. [Isolated target encoding](model.py) runs the frozen pair of LSTMs from zero on the complete body, omitting its label. Concatenate the average recurrent features over the speech, the first eight bytes and the last eight. Center, project onto the 64 highest-variance directions fitted on training, divide by the fourth root of each eigenvalue and normalize. Extraction batches are limited by 12,288 padded positions after an initial memory issue. No speech was shortened for this target.
3. Use up to four previous speech fragments in the last 512 bytes ending at the new header. A GRU reads these vectors plus indicators for the same speaker, visible label, name mention, final question mark and length. A second GRU starts from that summary and takes the same summary as input once or three times with shared weights. Project and normalize its final state. A 48-channel multiplicative interaction with causal recurrent features supplies a byte-logit correction. The decoder only sees the predicted plan. Full candidate embeddings become available separately during search.
4. [Matched training](train.py) used 600 updates of 64 turns, AdamW, initial learning rate 0.002 with cosine decay, gradient clipping at 1 and dropout 0.18. All four variants share initialization and batch order within each seed, and each trains 79,664 parameters. Byte cross-entropy covers up to 96 bytes per turn, 406,873 distinct training positions. JEPA adds 0.3 times one minus the cosine to the isolated target. More passes cost more computation. See fits [3109](artifacts/train_3109.json), [3119](artifacts/train_3119.json) and [3137](artifacts/train_3137.json). The [validation decision](DECISION.md) kept the final weights for all 12 fits.
5. [Outside evaluation](corpus.py) used [MIT Shakespeare at a fixed revision](https://github.com/TheMITTech/shakespeare/tree/6b82db852c7322dd33e95db347f0ddfc812c6409). Zero of 61,793 normalized 12-word windows overlapped Tiny Shakespeare. No outside text entered the vocabulary, retrieval store, training or generation. Shorter phrases can overlap.

## Can it assign two replies to their histories?

The [pair builder](../trust/plays.py) takes two exchanges with the same ordered speakers, complete 512-byte histories within scenes, and reply offsets at least 640 bytes apart. Match the presence or absence in both histories of every word in the two scored openings. This leaves 19 pairs from As You Like It, 26 from Much Ado About Nothing and 37 from Twelfth Night. Each reply is used once per pairing rule. Different pairs may have overlapping histories.

The [scorer](score.py) measures the first 12–64 bytes available per reply. Add the two per-byte losses with histories swapped, then subtract the sum with correct histories. A positive margin counts as one win. The first three numeric columns weight each play and seed equally. The last counts individual decisions over the 82 pairs repeated across three seeds. One or three denotes refinement passes.

| Model | Genuine bits/byte ↓ | Wins ↑ | Margin ↑ | Pooled wins / 246 |
|---|---:|---:|---:|---:|
| Frozen recurrent | 2.156200 | 51.93% | 0.001411 | 128 |
| Byte 1 | **2.142623** | 54.41% | 0.005109 | 135 |
| Byte 3 | 2.144565 | 53.79% | 0.000255 | 130 |
| JEPA 1 | 2.143456 | 54.11% | 0.005237 | 134 |
| JEPA 3 | 2.142890 | 55.32% | 0.005651 | 134 |
| JEPA 3 with the other plan | 2.144792 | 51.18% | −0.002193 | 127 |
| Calibrated retrieval | 2.033468 | 59.22% | 0.074962 | 145 |
| Retrieval + byte 1 | 2.028272 | 60.28% | 0.078640 | 150 |
| Retrieval + byte 3 | 2.029807 | 60.23% | 0.074019 | 145 |
| Retrieval + JEPA 1 | 2.028071 | 60.93% | 0.078434 | 147 |
| Retrieval + JEPA 3 | **2.027367** | 60.60% | 0.078926 | 146 |

The [specified directions](PLAN.md) all held for JEPA 3 against byte 3 and JEPA 1 on bare logits. JEPA 1 and 3 tied in pooled wins. Byte 1 achieved lower loss than JEPA 3. Swapping only the plan raised JEPA 3 loss by 0.001902 bits/byte and reversed the margin. Much of the gain over the frozen base survives a wrong plan. The added head can improve local prediction without knowing the right exchange.

[Exploratory uncertainty](verify.py) resamples pairs within each play 10,000 times, keeping all three seed observations together. The central 95% ranges for the win-rate change in percentage points were −4.69 to +7.67 versus byte 3 and −4.22 to +7.02 versus JEPA 1. Adding JEPA 3 to calibrated retrieval gave −2.86 to +5.90. All three margin-change ranges also included zero. These estimates condition on these plays and seeds and ignore nearby scene dependence.

For **complete replies**, pairing by summed cosine similarity alone gave JEPA 3 **61.45%** (148/246) and JEPA 1 **58.43%** (141/246). The cosine margins were 0.06801 and 0.07463, respectively. Only the opening segments were word-matched. Form, length, names and words later in the reply can help. Byte-only latent coordinates lack direct alignment supervision. This test cannot identify a learned semantic representation.

## Where retrieval helps and hurts

- With calibrated retrieval, JEPA 3 changed strict wins from 35 to 37 out of 57 on As You Like It, 45 to 49 out of 78 on Much Ado, and 65 to 60 out of 111 on Twelfth Night. Across the broader 960 speaker-matched pairs it moved loss from 1.945677 to 1.944033 and left wins at 2,029/2,880.
- On the reused 465 [Tiny Shakespeare comparisons](../score.py), each reply gets one alternative history for the same speaker. Bare JEPA 3 scored 2.026257 and 749/1,395, behind byte 3 on loss and JEPA 1 on both metrics. Calibrated retrieval went from 1.954610 to 1.950679 and 940 to 944 wins with JEPA 3. These are selected reply openings, not whole-text results.
- The post hoc [lexical audit](echo.py) counts distinct reply words present in each history. Subtract the total with swapped assignments from the total with correct ones. [Per-pair gaps](artifacts/echo.json) divide the broader 960 pairs into the groups below. These rates pool all three seeds. They describe associations and cannot establish that word overlap caused the errors.

| Word overlap favors | Pairs | Bare | JEPA 3 | Calibrated retrieval | Retrieval + JEPA 3 |
|---|---:|---:|---:|---:|---:|
| Wrong assignment | 242 | 54.13% | 55.23% | 48.76% | 49.86% |
| Neither | 157 | 57.11% | 56.05% | 68.58% | 68.79% |
| Correct assignment | 561 | 56.15% | 55.97% | 80.33% | 79.80% |

## Search and the word decoder

The [first attempt](artifacts/first.json) selected “I do beseech you, sir.” five times in six, with all six choices found in training. [Joining clauses](artifacts/hybrid.json) often combined incompatible thoughts. Subsequent tests used [context-sensitive ranking](https://aclanthology.org/N16-1014/), [backward and forward keyword generation](https://aclanthology.org/C16-1316/), [retrieve and refine](https://aclanthology.org/W18-5713/) and [prototype editing](https://aclanthology.org/Q18-1031/) as design precedents. The local proposal methods use observed counts and explicit edits. They do not reproduce those papers' trained systems.

The [search](search.py) samples 384 paths, up to 96 bytes, with optional extra proposals. [Filters](phrases.py) require 5–14 words, reject complete training matches and repeated prompt triples, and restrict new titles. Rank by mean calibrated log probability per byte with the planner correction, plus 0.42 times whole-candidate cosine for JEPA. Shared hand-set terms include word counts up to order four, length, topic links, dialogue punctuation and a reward for being more likely with history than with the responding name alone. [Anchor](bidirectional.py) grows a sentence around a visible keyword. [Restricted](edit.py) finds training sentences by topic or similarity to the preceding speech and changes one function word within a small class if both adjacent word pairs have occurred. Earlier free substitution produced “before I juliet”. The fixed classes can still change the wrong pronoun or reverse a fact.

The [word LSTM](word.py) is a separate one-seed development test motivated by [regularized word-level language modeling](https://arxiv.org/abs/1708.02182). It ties embeddings and output weights, uses locked dropout, consumes the last 24 tokens and injects the predicted plan at the response boundary. It has 1,301,908 parameters, 3,600 lexical entries plus four special symbols, up to 40 response targets per turn and 134,326 scored training positions. Of 8,305 validation targets, 631 were unknown. [Epoch 4 of 20](artifacts/word.json) minimized validation loss at 6.26765 bits/token, versus 6.27299 with shifted plans and 6.27043 with zero plans. This unit includes punctuation and unknown tokens. During sampling visible topic words get a 1.35 logit bonus. The word model produced shorter search times and poor grammar.

[Identical development openings](scenes.py) used model seed 3109, sampling seeds 41–44 and temperature 0.77. The unplanned ranking uses the same candidates and histories, removing the residual and cosine terms only. The neural proposals already depend on the planner. A changed choice need not be a better one. Median wall time per reply includes filtering, ranking and overlap checks, excluding loading. These exploratory times include possible competing GPU activity.

| Proposals | Changed choices / 64 | Non-neural selections / 64 | Seconds/reply |
|---|---:|---:|---:|
| [Byte](artifacts/scenes_neural.json) | 11 | 0 | 1.043 |
| [Word](artifacts/scenes_word.json) | 14 | 0 | 0.556 |
| [Anchor](artifacts/scenes_anchor.json) | 19 | 62 | 2.161 |
| [Early edits](artifacts/scenes_edit.json) | 26 | 63 | 1.758 |
| [Restricted edits](artifacts/scenes_restricted.json) | 27 | 64 | 1.604 |

## Decision

Keep the base model and its fast decoder unchanged. The strongest follow-up is to train on near-miss responses where the same words express a different speaker, action or negation. [Manipulated dialogue negatives](https://aclanthology.org/2021.naacl-main.120/) and [response selection evaluation](https://aclanthology.org/2022.sigdial-1.30/) motivate testing those against random swaps. Use training-only examples, check false negatives, evaluate new plays, and measure the quality of freely generated exchanges separately from recognition and edited quotations. More refinement steps alone have little support here.
