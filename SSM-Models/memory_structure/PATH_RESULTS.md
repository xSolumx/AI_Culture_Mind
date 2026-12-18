# Recovering addresses and following references

**Research author and maintainer** — Hayden Austin · 18–19 December 2026

[Study index](README.md) · [Single-lookup evidence](RESULTS.md) · [Runnable example](walk_demo.py) · [Checksums](artifacts/SHA256SUMS)

## The task

Every node has a list of links in chronological order. A query supplies a word and a bit. Each word encodes one of six or eight addresses. Several different words can mean the same address. The bit requests either the oldest or the newest link at that address. Its meaning changes between training runs. Each selected link leads to the node for the next query.

The researcher provides the record format, two possible read directions, a traversal loop and a finite group constraint. The learner estimates word equivalences and which bit chooses which direction from the answer loss. Every run trains on one hidden system. The compiler groups strings whose lists of predicted matches have a Dice overlap above 0.5. It rejects inconsistent groupings and checks whether appending each operation defines a consistent permutation. It never sees the hidden table. [Audit code](path_audit.py) subsequently compares every transition with the hidden system, permitting one relabeling. Three seeds each on Q8, D4 and S3 give nine systems per condition.

Each system receives 32 fresh maps at each length of 3, 8, 32 and 128 hops. Each map has 16 locations, 14 outgoing links per location, all addresses present and new words of length 7–15. We intervene by incrementing the selected first destination modulo 16, then rerun the route. A pass requires the right graph, both bit meanings and every intermediate location on both routes. The SM75 network trains in WSL. During compiled evaluation, [dynamic keys](../pure_f4_delta_ssm_v1_3/dynamic_keys.py) resolve local links on CPU and integer indexing executes the loop. This is a test of transfer to new data within a learned system.

## Training only on the final answer

[Training](paths.py) used 600 batches of 128 six-node maps with ten outgoing records per node and four possible final values. Many paths can give the same value. The first training plan split examples between two and three hops. Conditioning divides each node's link probabilities by their sum because one matching link is guaranteed. The curriculum trained for 300 updates on one hop, 150 on two, then 150 on three.

| Complete systems out of nine | Three Spin views | Vector view |
|---|---:|---:|
| [Original plan](PATH_PROTOCOL.md) · [training](artifacts/paths_sm75.json) · [audit](artifacts/paths_audit_sm75.json) | 0 | 2 |
| [Conditional](PATH_CONDITIONING.md) · [training](artifacts/paths_conditional_sm75.json) · [audit](artifacts/paths_conditional_audit_sm75.json) | 0 | 6 |
| [Curriculum](PATH_CURRICULUM.md) · [halfway](artifacts/paths_curriculum_early_sm75.json) | 0 | 4 |
| [Curriculum weights](artifacts/paths_curriculum_sm75.json) · [final audit](artifacts/paths_curriculum_audit_sm75.json) | 1 | 6 |

All learned the bit meanings. The remaining systems failed the consistency checks, so no exact table was emitted. The conditional rerun reused the development seeds and missed the eight-system criterion. The curriculum used new seeds. A map generation check caught accidental reuse of replaced spelling indices before training. Commit `d1a077b` separates source indices from sampled words.

## Training a local read and reusing it

In a [retrospective transfer](artifacts/transfer_sm75.json), the nine [order learners](artifacts/order_sm75.json) trained on single lookups, including missing answers, passed every check without map training. Each compiled system correctly executed 256 routes. Across the nine, **2,304/2,304** included every step. Reversing the bit meanings yielded 56, 1, 0 and 0 complete paths out of 576 per length. At 128 hops, 253 of 288 original and edited pairs had already rejoined by the final node. A correct final answer alone can hide errors. Without compilation, the learned comparisons gave 275/576 and 195/576 complete paths at lengths three and eight. Longer uncompiled paths were not measured.

## What did missing answers contribute?

[Masking the missing answers](MISSING_PROTOCOL.md) gave [9/9 versus 1/9](artifacts/missing_sm75.json) for three views, but it removed 432,817 of 921,600 supervised answers. The [equal-count test](BALANCE_PROTOCOL.md) kept 400 updates of 256 answers for each arm. Within each seed and hidden system, both arms shared initial weights and 128 successful lookups per batch. The other half was either 128 misses or 128 additional hits. These runs used overlap compilation without replaying training answers.

| Systems passing all checks | Half missing | Successful reads only |
|---|---:|---:|
| [Three views, prospective](artifacts/balance_sm75.json) | 9/9 | 0/9 |
| [One view, follow-up](artifacts/balance_vector_sm75.json) | 9/9 | 8/9 |

For a miss, the loss is the negative sum of log one minus the match probability for each record. Every false match carries a penalty. For a hit, several records can supply the same payload, so a wrong association can receive credit. This is a plausible mechanism. The experiment also changes the distribution of queries. Both three-view arms learned the bit meanings. All nine successful-only three-view relations violated transitivity. A [post-hoc check](artifacts/balance_margins_sm75.json) found no direct similarity threshold separating all true from false pairs in any of these nine. All nine mixed runs admitted a separating threshold, though only seven learned one directly.

The single-view failure on D4 seed 3943 produced a consistent four-address table for an eight-address problem. It solved 10/256 routes and zero at lengths 32 and 128. A valid smaller quotient can pass the algebraic checks while losing essential distinctions. These controlled tasks give no general preference for three views. See the [Shakespeare diagnostic](RESULTS.md#what-to-take-from-shakespeare) for a direct language comparison.

The [22 JSON files](artifacts/SHA256SUMS) are hashed after CRLF-to-LF normalization. [Tests](test_memory.py) check the manifest, outcome counts and correspondence between the interactive example and saved weights.
