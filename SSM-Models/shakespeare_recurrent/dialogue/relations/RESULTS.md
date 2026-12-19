# The next read needs a person and a relation

**Research author and maintainer** — Hayden Austin · 19 December 2026

[Reproduction and evidence](README.md) · [Study design](PLAN.md) · [Dialogue results](SPEAKERS.md) · [Earlier architecture audit](../architecture/RESULTS.md)

**Decision.** A small recurrent memory learned to follow a changing instruction using supervision only on the final person. Withholding six combinations exposed an error in choosing the next relation even when it retrieved the correct person. A shared operation recovered those combinations. The real speech tests favor a much more conservative design. Keep the current speaker available as the reference during retrieval. Leave the generator unchanged.

## What the model learns

The [controlled simulator](stories.py) constructs declarations from 18 three-word strings that occur verbatim after lowercasing Tiny Shakespeare train. Six verbs combine with “I … thee”, “I … you” and “you … me”. The scenario generator supplies a speaker and an addressee for each declaration. These histories, assignments, questions and answers are synthetic. The model sees anonymous local person IDs and words. The simulator alone sees canonical facts, the correct path and which record was last at an address.

The [encoder](state.py) predicts two distributions over the pair of participants, a distribution over verbs and a write gate. For every person and verb address it multiplies the predicted actor probability, verb probability and gate to get a write strength. A new write replaces that fraction of the addressed row. The remaining fraction keeps the previous row. [Reverse cumulative products](state.py) implement the same update in parallel. Initial mass starts on an absorbing unknown symbol.

The [first reader](probe.py) receives the sequence of verbs. Each read returns a distribution over people that addresses the next row. Across seeds 3109, 3119 and 3137 it recovered all 3,072 random paths per seed, including tests beginning with the excluded love → tell pair. Only 55 of the 512 random 24-step paths had a known endpoint, so the stronger check was necessary. In [paired histories](artifacts/bind_3109.json) swapping two destinations preserved the words, participant counts and final utterance. The reader got both answers **and every intermediate person** on 2,304 of 2,304 pairs per seed. Resetting to the original person or reading oldest declarations last left zero pairs solved. Edits to the unrelated final fact and reversed perspectives preserved all answers. These are designed interventions. The model already has a way to follow the supplied path.

## Remove the path

The [next model](policy.py) receives one verb and one person. It writes a joint distribution over the next person and the next verb. Multiplying the current distribution by this memory repeatedly selects the next address. It has 4,401 parameters. Its state uses a dense matrix of size (6N + 1) squared for N people. This is a mechanism test with a supplied number of steps. It has no learned stopping rule.

The [hidden code](POLICY.md) cycles through love, tell, give, know, leave, bid. “I … thee” advances one position, “I … you” advances two, “you … me” advances three. The code is an artificial test of content-dependent routing. English has no such rule.

In [one recorded example](artifacts/policy_3109.json), start with person 9 and leave. “I leave thee” reaches person 13 and selects bid. The next two people are 0 and 9. Change it to “I leave you” and compensate by swapping the pronoun in an obsolete record. Person 13 is still the first answer. The next relation becomes love and the next two people become 3 and 7. All directed person-to-person facts remain the same. Each seed got both answers on all 2,226 changed pairs and preserved both answers on the other 334 pairs.

| Test per seed | Full reader | Keep first verb | Shift instruction predictions by one record |
|---|---:|---:|---:|
| 1 step, 14 people | 512/512 | 512/512 | 512/512 |
| 3 steps | 512/512 | 36/512 | 55/512 |
| 24 steps | 512/512 | 54/512 | 48/512 |
| 24 steps visiting 25 distinct people from 28 | 512/512 | 16/512 | 11/512 |

The [distinct-person test](artifacts/stress.json) rules out success solely from short cycles. The complete model also recovered the person and next verb at every step in these runs. Mean final probability on the correct joint state ranged from 0.9610 to 0.9914. All seeds saw the same evaluation worlds. Repeated seed evaluations are not additional independent examples.

## A failure to compose familiar words

The [withheld-form test](GENERALIZATION.md) removes “I … thee” for even-indexed verbs, counting from zero, and “I … you” for odd ones everywhere in training. The paired tests differ only at the starting address. One uses a familiar first-person form, the other the excluded one. Both always have the same first person. [Raw counts](artifacts/stress.json) separate the first read from subsequent errors.

| Restricted full encoder | Familiar endpoints / 1,024 | Excluded first person | Excluded next verb | Excluded endpoint |
|---|---:|---:|---:|---:|
| 3109 | 852 | 1,024 | 0 | 106 |
| 3119 | 237 | 1,017 | 323 | 152 |
| 3137 | 1,024 | 1,024 | 0 | 106 |

Seed 3119 already struggled on familiar phrases. Seed 3137 cleanly separates the two predictions. Its failure occurs after identifying the right person, when deciding what to retrieve next. A lucky collision can give a correct endpoint despite an erroneous path.

## What repaired it

The [factorized model](shared.py) learns the address from the middle word and the operation, roles and write gate from the first and third words. A dense operation has one transition row per input verb. A cyclic operation shares the same distribution of shifts across rows. Both learn only from the final answer. The [comparison](artifacts/shared.json) includes a deliberately incompatible circular ordering.

| Restricted training, per seed | Parameters | Familiar answers / 1,024 | Excluded answers / 1,024 | 24 distinct steps / 512 |
|---|---:|---:|---:|---:|
| Unrestricted transition | 3,311 | 1,024 | 106 | 17 |
| Wrong circular order | 2,321 | 374–425 | 120–145 | 18–22 |
| Supplied correct order | 2,321 | 1,024 | 1,024 | 512 |
| Same unrestricted weights with compiled action | 3,311 plus table | 1,024 | 1,024 | 512 |

For the last row the [compiler](discover.py) sees only the unrestricted network's twelve familiar top address and next-verb decisions, grouped by the two surrounding words. It randomly renames all six channels. Its rule is precise.

1. Put six labels around a circle. Exclude duplicate orders that differ only by turning the whole circle or reading it backwards. There are 60 candidates.
2. For each wording, calculate how many positions each predicted transition moves forward. Reject the order if two familiar examples of the same wording disagree.
3. If exactly one order survives, use its three shifts on the network's soft input addresses, including the six unknown combinations. Refuse to complete if the evidence is inconsistent or ambiguous.

Each seed left one order. [Recorded edges, recovered coordinates and complete traces](artifacts/discovery.json) show that this recovered all excluded and distinct-person paths without another gradient update. The role, gate and key logits remain untouched. The procedure supplies the cyclic family and grouping by wording. It recovers an ordering within that family. It has not discovered the family from free text. The simulator was designed to obey that symmetry. The order check was exploratory after the operator results. A learned parser for ordinary Shakespeare remains an open problem.

## Research log and limits

The [initial test](PLAN.md) was specified before training. Each subsequent question followed an observed result. [Next-instruction learning](POLICY.md) removed supplied paths. [Distinct walks and excluded phrases](GENERALIZATION.md) separated depth from composition. [Shared actions](SHARED.md) and [order recovery](DISCOVERY.md) tested how much structure had to be supplied. Each has its own pre-run note. The synthetic encoder was trained for 450 steps for the supplied-path variant, 900 otherwise, with 64 histories per step and depths cycling 1–3. Seven people appeared in training. Evaluation used 14 or more for the random instruction tests. Paired forks used a cast determined by path length. AdamW ran at 0.005 for the first variant, 0.004 for the rest. Training ran in FP32 on a GeForce RTX 2070 SUPER. The local export contains 48 total fits across both studies.

The conclusions about [real speech](SPEAKERS.md) are narrower. The language task measures likely next speakers, with no supplied semantic graph. No synthetic mechanism is installed in the language model. These experiments measure neither generated dialogue quality nor inference speed.
