# Learning address equivalence from retrieval alone

**Research author and maintainer** — Hayden Austin

## Development and lock

Development used world seed 3203, episodes 3204 and initialization 3205. The last training batch gave perfect hard reads in all six cells. Exact thresholding rejected Spin on D4 and both models on S3 for nontransitive equality. Replacing each comparison by majority overlap between the endpoints' match sets changed 6, 54 and 2 ordered comparisons respectively and resolved all three contradictions. No change to the training loss. Development is excluded from the following test.

## First confirmation

Freeze before running. For each of Q8, D4 and S3, use seeds 3251, 3271 and 3299. Permute the four operation symbols using the seed. Use seed + 1 for examples and seed + 2 for initialization. Compare the actual Pure Spin factorized action in three views against its single vector view with identical coordinates, optimizer and data. These are parameter-matched, with different feature and compute costs.

Each episode has five random writes followed by a query. Keys consist of one to four randomly drawn operation symbols. The unknown ordered product determines which writes refer to the same address. Values are uniform among four symbols. The only target is the last matching value or absence. Give neither endpoints, group, cardinality, inverse pairs, comparison labels nor a correct record index to the learner or compiler. Supply operation boundaries, an identity for padding, hard-coded recency order and the assumption that address relations compose. Train for 400 updates of 256 episodes. Use the final checkpoint only. Log the result of compiling an untrained model as a negative control.

Compare every word of length zero to four to every other word, with no label queries. Raw equality uses the trained threshold. Primary compilation uses Sørensen–Dice overlap strictly above one half on the raw match sets. Require equivalence, two or more examples per extension, deterministic extension and the existing regular permutation closure check. Reject trivial and oversized partitions. Keep refusals as failures. Preserve both compiled tables and learned weights. Post hoc, check the recovered state graph starting from the empty word against every true token edge up to a bijection. Correct cardinality alone cannot pass.

## Evaluation

Evaluate new words at 7, 16, 63, 256, 1024 and 4096 operations. Compare real-valued uncompiled similarity, compiled addresses plus dynamic suffix retrieval, literal word matching and the supplied endpoint ceiling. Include edits that swap an adjacent noncommuting pair in a matching write while leaving its payload, all other writes and the query fixed. Require both before and after answers to be correct as a pair. Mix variable-width names with shared endings and overlapping value symbols. Compare against routing by name alone. Independently replay latest-write semantics. Report invented misses, correct absence and overwrite counts. Include a wrong-symbol-order control. Run a separate 16,384-operation stress test for compiled execution.

Primary criterion per architecture is at least eight of nine exact recoveries with perfect compiled retrieval including all interventions and lengths in each accepted cell. Report each group separately. No advantage for Spin follows from a tie. This is a synthetic test of address discovery and exact execution. It does not test parsing arbitrary streams, learning recency itself, language modeling or general semantic retrieval.
