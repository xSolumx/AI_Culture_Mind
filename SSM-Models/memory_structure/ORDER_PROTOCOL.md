# Learning which matching write to use

**Question.** Can the model learn which keys refer to the same address and which matching write a query requests, using only final answers?

Train a new model from scratch for each of the same three worlds at seeds 3511, 3527 and 3547, with the same exposure, symbol order randomization, repeats and optimization schedule as [the first experiment](PROTOCOL.md). Use only the three-view model for this test. Each query includes a uniformly drawn bit. In each run the environment assigns one bit to the oldest matching value and the other to the newest. Reverse the assignment across runs. With no matching address the answer remains absent. The two possible scan directions are supplied, with one learned scalar per query symbol mixing their answer probabilities. No loss supervises the direction or the matching writes.

Compile only from direct action similarities with [unique partition search](FOLLOWUP.md) followed by [replay](replay.py). For each candidate use the learned direction, choosing newest if its probability exceeds one half. Drop tables with any observed answer error and accept only if one survives. Preserve failures. Report the earlier overlap alternative separately. Check token transitions and both symbol meanings after choosing. Never use ground truth to repair a table.

Evaluate both query symbols on the exact same held-out histories of 8 writes using 63 and 4096 operations per key, with variable names. Use 48 paired interventions per length, including 32 overwrites whose old and new values differ. Check all 384 individual queries per run, every paired direction change on these overwrites and the always-newest and always-oldest controls. The early direction reverses the order of completed writes before lookup and leaves the query last. That implementation reads a bounded stored history. It is not evidence of discovering a new storage algorithm.

Require the correct transition graph, both bit meanings and every compiled query correct in at least 8/9 runs for the primary direct-and-replay test. Treat any lower total as a failure. Report the overlap variant even when it does better. No automatic switch between methods.
