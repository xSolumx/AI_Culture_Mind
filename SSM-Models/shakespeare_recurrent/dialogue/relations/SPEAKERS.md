# Speaker prediction across eleven plays

**Research author and maintainer** — Hayden Austin · 19 December 2026

[Controlled results](RESULTS.md) · [Initial test](PLAN.md) · [Name matches](MENTIONS.md) · [One-read control](READS.md) · [Verification](README.md)

**Decision.** The word-based three-read model missed its criterion. Against one read, it assigned more probability to the right speaker on average, but missed slightly more difficult speaker changes. It also lost to a local scorer on overall accuracy and loss. Updating the continuous retrieval query helped. Moving the focus to another person hurt the hard subset in both sets of plays. Keep the one-read name model as the reference for further work.

## What the model sees

The [training windows](speech.py) contain 16 previous speeches from Tiny Shakespeare train. Each previously seen header is one candidate. The model can also predict a single “new to these 16 turns” label. It cannot identify the new person by name. A speaker's identity is local to the window. A name hit means that a speech includes a word in an observed header, after a small stop list. Titles can be ambiguous. The word model pools at most twelve words from each end, with up to 24 words total. Every model sees length and terminal punctuation. No current reply words or speaker labels enter its history.

The [local scorer](exchange.py) sees positions where each person spoke, optional name hits, that person's pooled words and the last speech features. The graph adds 15 directed transitions from each known speaker to whoever spoke next. Each read weights a transition by its learned content score and the current probability on its source plus 0.01. Destination weights form the new speaker distribution. A shared GRU updates the content query from the retrieved values. The adjustment uses the first and final speaker distributions and final query. The additional routing model can send mass to a distinct earlier participant mentioned in the source speech. Observed turn order is a weak proxy for addressee identity.

All fits use the same 6,173 training histories, eight epochs, three seeds, batch size 96 and AdamW at 0.003. Tiny Shakespeare lacks reliable scene boundaries. A training history may straddle scenes. Test windows never do. Evaluation uses five plays from the [architecture audit](../architecture/README.md) and six used in earlier [retrieval](../trust/README.md) and [planning](../plan/README.md) studies. The six were first scored on this task after the name follow-up was specified. The final one-read name comparison is exploratory on both. No synthetic histories, pretrained model weights or test plays enter speaker training.

## Results

“Hard” means at least three speakers are visible, the next speaker is one of them and the speaker from two turns back is wrong. This uses the outcome to select cases. The model receives no such flag. Reported bits are negative log probability **per speaker prediction**. Lower is better. Accuracy averages predictions over seeds without ensembling. The two-back rule has no probabilistic score here.

| Model | Five plays accuracy | Hard | Bits | Six more accuracy | Hard | Bits |
|---|---:|---:|---:|---:|---:|---:|
| Two-back rule | 66.29% | 0% | — | 67.00% | 0% | — |
| Local with words | 65.33% | 7.54% | 1.4468 | 66.15% | 7.45% | 1.3559 |
| Words, one read | 62.82% | 19.99% | 1.5135 | 64.08% | 23.26% | 1.4512 |
| Words, three reads | 63.26% | 19.62% | 1.4995 | 64.16% | 22.81% | 1.4378 |
| Three reads, no words or names | 66.29% | 8.76% | 1.3928 | 67.46% | 13.41% | 1.3135 |
| Name matches, local | 66.42% | 1.27% | 1.4006 | 67.15% | 1.23% | 1.3151 |
| Name matches, one read | 66.50% | 10.81% | 1.3733 | 67.48% | 14.93% | 1.3083 |
| Name matches, three reads | 66.44% | 8.81% | 1.3745 | 67.52% | 13.74% | 1.3044 |
| Name matches, three reads trained with fixed person | 66.55% | 8.86% | 1.3714 | 67.55% | 13.48% | 1.3036 |
| Additional third-party route, one read | 66.54% | 10.81% | 1.3731 | 67.42% | 14.80% | 1.3086 |
| Additional third-party route, three reads | 66.54% | 8.97% | 1.3745 | 67.55% | 13.80% | 1.3049 |

Five plays supply 2,545 windows, 632 hard, in 68 scenes. The six others supply 4,021 windows, 1,029 hard, in 86 scenes. The word model's larger hard-case gains carry an accuracy cost on all remaining windows. Three reads with words scored 77.68% and 78.39% there versus 84.42% and 86.34% for local with words. Hard-case accuracy in isolation rewards a tendency to depart from turn alternation.

## Which part of the read mattered?

The [verifier](verify.py) averages seeds within each scene and resamples whole scenes 5,000 times with paired model comparisons. These percentile intervals describe sensitivity to scenes in these plays. They do not cover play selection, training randomness or multiple comparisons.

- **Words.** Three minus one read saved 0.0140 and 0.0134 bits. The respective 95% intervals for the difference were [−0.0230, −0.0056] and [−0.0229, −0.0040]. Rotating only the language and address indicators attached to edges increased three-read loss by 0.0334 and 0.0317. Local features, source and destination speakers, recency and punctuation stayed fixed. The model uses content, even though its best overall alternative here drops the full word table.
- **Names.** Adding name matches to three reads saved 0.0183 and 0.0091 bits versus removing both words and names. The direction held in every play. [Coverage](artifacts/coverage.json) shows that only 154 and 167 hard histories had a last-speech match to another candidate. Of those, 81 and 95 included the true speaker among matches. Removing the optional third-party detour alone increased loss by just 0.00025 and 0.00004 bits, with both paired intervals crossing zero.
- **Read count.** Without the detour, both name models have 9,539 parameters. Three minus one read changed loss by +0.0012 and −0.0039 bits with intervals [−0.0044, +0.0069] and [−0.0079, +0.0005]. Hard accuracy fell by 2.00 and 1.20 percentage points. The intervals for the accuracy change were [−3.09, −0.99] and [−2.16, −0.25] points.
- **State.** In the three-read name model, restoring the original content query before each read raised loss from 1.3745 to 1.3849 and from 1.3044 to 1.3109. Restoring only the speaker before each read instead gave 1.3735 and 1.3061. Hard accuracy rose from 8.81% to 12.29% and 13.74% to 15.78% when the speaker stayed fixed. The word model showed the same direction on that diagnostic. These interventions reuse trained weights.

## Does that intervention predict how to train?

The [final comparison](ANCHOR.md) holds the speaker fixed throughout training and updates the GRU query on each read. Compared with one read, mean loss fell by 0.0019 and 0.0047 bits. All six seed and play-group differences favored the fixed-person model. Both paired scene intervals still include zero, [−0.0078, +0.0043] and [−0.0107, +0.0016]. Hard accuracy fell by 1.95 and 1.46 percentage points. Holding the continuous query fixed too increased loss to 1.3906 and 1.3141, while hard accuracy rose to 13.71% and 15.65%. This reversal shows why a change on a label-selected subset cannot stand alone as evidence of reasoning. The trained variant missed the declared criterion. See [initial scores](artifacts/anchor_3109.json) and [additional plays](artifacts/more_anchor_3109.json).

## Breakdown by play

| Play | Windows | Hard | Words, local | Words, one | Words, three | No words, three | Name matches, three |
|---|---:|---:|---:|---:|---:|---:|---:|
| Antony and Cleopatra | 669 | 139 | 1.3792 | 1.4543 | 1.4447 | 1.3260 | 1.3078 |
| Julius Caesar | 544 | 163 | 1.6751 | 1.7141 | 1.6972 | 1.5934 | 1.5785 |
| The Merchant of Venice | 388 | 121 | 1.6399 | 1.7304 | 1.6993 | 1.6154 | 1.5800 |
| A Midsummer Night's Dream | 358 | 123 | 2.0478 | 2.1870 | 2.1646 | 1.9479 | 1.9259 |
| The Two Gentlemen of Verona | 586 | 86 | 0.8170 | 0.8398 | 0.8398 | 0.7962 | 0.7884 |
| As You Like It | 526 | 134 | 1.2891 | 1.4023 | 1.3920 | 1.2693 | 1.2598 |
| Hamlet | 843 | 185 | 1.2526 | 1.3391 | 1.3159 | 1.2004 | 1.1926 |
| Macbeth | 287 | 93 | 1.7074 | 1.7352 | 1.7004 | 1.5714 | 1.5666 |
| Much Ado About Nothing | 723 | 225 | 1.6016 | 1.6899 | 1.7027 | 1.5484 | 1.5377 |
| Othello | 967 | 199 | 1.1453 | 1.2411 | 1.2191 | 1.1204 | 1.1095 |
| Twelfth Night | 675 | 193 | 1.4259 | 1.5537 | 1.5438 | 1.4045 | 1.3968 |

The natural-text task never supplies the next relation or explicit destination. The [controlled finding](RESULTS.md) that a changing person can be necessary on designed walks is fully compatible with a fixed reference working better on speaker prediction. The next useful test is whether a speaker-anchored query can discriminate two plausible replies when names and word overlap are matched.
