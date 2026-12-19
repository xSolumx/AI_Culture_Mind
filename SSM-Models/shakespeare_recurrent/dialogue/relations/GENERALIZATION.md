# Does it generalize beyond the phrase inventory?

**Research author and maintainer** — Hayden Austin · 19 December 2026

The [next-relation study](POLICY.md) recovered the full 24-step trace, including the verb chosen on each read. A graph with 84 live addresses can have short cycles. The language also has only 18 possible phrases. Run two exploratory checks on exactly the same architecture.

1. Evaluate the saved model on new graphs with 28 people. Plant a 24-step path visiting 25 distinct people in each graph. Keep distractors and obsolete declarations. Measure exact person and verb trajectories as well as the remaining probability assigned to the correct joint state. Include the same two interventions.
2. Retrain for the same 900 updates and seeds, removing one first-person surface form per verb everywhere in the history. Exclude “I … thee” for even-indexed verbs and “I … you” for odd-indexed ones. Both directions and all verbs remain represented. Compare fresh walks with only observed phrases against walks where only the starting address has the excluded form. Check the first person and next verb separately. A correct first person and wrong second verb would localize a failure in the routing rule. Withheld combinations underdetermine the mapping. There is no guarantee that the learned encoder uses modular arithmetic.
