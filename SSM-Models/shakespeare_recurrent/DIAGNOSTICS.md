# Diagnostics specified before scoring the new weights on test

19 December 2026 · Secondary analysis. The [primary decision](PROTOCOL.md) is unchanged. The historical Duet and Mamba-3 results were already available. Training and the first few samples informed these questions. The sample beginning with ROMEO at seed 3109 had already shown weak syntax.

## Which history matters?

[Context ablation in LSTMs](https://arxiv.org/abs/1805.04623) and [copying in long-context Transformers](https://arxiv.org/abs/2109.09115) indicate that improved next-token loss at long range can be concentrated in a few repeated words. [Infini-gram](https://arxiv.org/abs/2401.17377) studied combining suffix evidence with neural models. Here the index searches only the current history. No external text or persistent training index is available.

Use [the same six-way suffix selector training code](../pure_f4_delta_ssm_v1_3/trefoil_keys.py) for each frozen model on 384 training windows, then evaluate both with and without the selector. At resets 256, 512, 1,024, 2,048 and 4,096, retain exactly the first 13 complete 4,096-byte windows and their successors. [Change the reset interval](context.py) of the network alone, of suffix retrieval alone and of both. Resetting a model includes its recurrent state and any attention cache. When only one is extended, the other resets every 256 bytes. This measures the benefit of retaining information across boundaries. It cannot isolate a single dependency at exactly 4,096 bytes.

## What changes in the text?

The [byte-level error analysis](https://arxiv.org/abs/1506.02078) suggests checking where a model reduces loss. On the full 256-byte test, [split target positions](breakdown.py) into uppercase speaker headers including their colon, ASCII letters starting a run, later letters in that run, spaces and line feeds, and remaining punctuation or other bytes. Header detection uses complete lines for labeling after prediction. It misses mixed-case titles. Word starts here are after any nonletter, including an apostrophe. Measure each independently and verify the weighted sum against the original result.

Report sensitivity to passage sampling by [paired resampling](https://aclanthology.org/W04-3250/). Average paired differences by reset window over the three fixed seeds. Draw 10,000 samples, each containing 217 windows in circular blocks of eight, truncating the last block as needed. Report the 2.5th and 97.5th percentiles. This interval omits variation from new training seeds, other plays, development choices and the selected block size.

## Does a longer schedule copy more?

A [study of verbatim reproduction](https://arxiv.org/abs/2411.10242) motivates a limited diagnostic here. Keep all [54 continuations](generation.py) from Duet and the two recurrent schedules, with and without retrieval, across three seeds and three prompts, at temperature 0.85. Report the maximum length of a continuous, case-sensitive byte span in each 512-byte continuation that occurs in the training split. Exclude prompt bytes. Common names and phrases can match without memorization. The metric cannot establish plot consistency, creativity or general recall.
