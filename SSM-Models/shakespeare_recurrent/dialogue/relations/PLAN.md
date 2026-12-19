# Can the answer to one read change what the next read finds?

**Research author and maintainer** — Hayden Austin · 19 December 2026

The [earlier audit](../architecture/RESULTS.md) found that opening loss was a poor proxy for planning and much of the benefit from adaptive retrieval lay inside words. Leave those checkpoints, the generator and the planner alone. Test a directed memory and its retrieval mechanism directly, then test the idea on connected speech. The two experiments have separate weights and separate training sets.

[End-to-End Memory Networks](https://arxiv.org/abs/1503.08895) use repeated attention conditioned on earlier reads. [Entity Networks](https://arxiv.org/abs/1612.03969) maintain dynamic state keyed by entities. [CLUTRR](https://arxiv.org/abs/1908.06177) motivates testing withheld compositions and greater depths. [Interlocutor-aware dialogue modeling](https://aclanthology.org/K19-1067/) motivates tracking directed exchanges. These are precedents for the questions. None establishes a benefit for our data.

## Controlled attribution

Recombine literal three-word fragments of the Tiny Shakespeare training partition with anonymous participant pairs into synthetic histories. Supply the speaker, the addressed party, a start person and a sequence of verb IDs. Treat each utterance as a declaration. For instance, A to B saying “you love me” records B loves A. The most recent declaration about a given actor and verb supersedes any earlier one. A missing answer goes to an absorbing unknown slot. Following love then tell from B asks whom A tells. This convention is artificial. It does not parse the intentions of characters in plays.

Train only on final answers at depths 1–3. Withhold one verb in second position after one other verb, and some whole surface forms. Score fresh random graphs, longer walks and larger casts. Swap two corresponding destinations on one step of two disjoint paths. Keep the same word sequence, participant counts, query and last utterance. Score both endpoints correct together. Also change an irrelevant declaration and restate a fact with reversed speaker and addressee. Measure queried intermediates without using them as labels. Reset the next lookup to the original person to break feedback, and reverse event order to test updates. These interventions measure reliance on the supplied computation. They cannot show that the model invented the computation.

## Unscripted dialogue

Predict the next speaker or a new-to-window label from the previous 16 turns. Fit only on contiguous Tiny Shakespeare train turns. Test on the [five previously inspected plays](../architecture/corpus.py) with complete, within-scene histories. Measure accuracy and log loss on all windows. Separately disclose accuracy when three or more speakers are present, the next one is known and the two-back heuristic fails. This label-selected diagnostic is unsuitable for choosing a model alone.

Compare a learned local scorer, a single read, three shared reads, three reads without words, and a two-back rule. Remove feedback and disrupt earlier words at evaluation. Keep input history, batches and training budget matched across learned variants. Use seeds 3109, 3119 and 3137, report each play, retain the final fit and avoid checkpoint selection. Require lower overall log loss than both local and one read, a positive hard-case accuracy difference against both, and degradation under interventions before claiming a useful recurrent content effect. Inspect consistency across plays and seeds. These plays are development evidence. Speaker prediction is only one measurable part of dialogue coherence.
