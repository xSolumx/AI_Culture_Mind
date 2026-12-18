# Budget extension before test evaluation

19 December 2026. The initial run improved on validation through update 3,000. Test whether the continued decline survives a longer schedule. Keep the equal-target comparison primary. The second development schedule at 3,000 updates uses 0.025 dropout and a 0.005 peak learning rate. Take the lower final validation score on seed 3109 to the other seeds, with the same choice for the two one-seed ablations.

Also screen a separate **6,000-update** schedule on seed 3109 at 0.075 dropout and a 0.005 peak rate. If the final validation result beats the best 3,000-step configuration, repeat on 3119 and 3137. The first 6.144M training targets are the same, the second half are newly sampled windows of the same Shakespeare training slice. A longer schedule and dropout both change here. This arm receives twice the student training and teacher predictions. Score it separately with no fair-budget inference. Report all attempted validation runs.

The same byte targets, test resets and batch-one procedure in [the original plan](PROTOCOL.md) still apply. Use no copy selector for the primary or extended model.
