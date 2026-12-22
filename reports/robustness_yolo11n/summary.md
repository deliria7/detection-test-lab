# Robustness evaluation

Fixed 100-image subset, seed 42; original pixel coordinates preserved.
Fresh clean control and all corruptions use exactly the same image IDs, model and metric settings.

| Scenario | mAP | Delta mAP | Recall | Delta recall |
|---|---:|---:|---:|---:|
| clean | 0.480987 | +0.000000 | 0.530529 | +0.000000 |
| brightness | 0.480524 | -0.000463 | 0.519674 | -0.010855 |
| noise | 0.405332 | -0.075655 | 0.432836 | -0.097693 |
| blur | 0.448454 | -0.032534 | 0.469471 | -0.061058 |

These deterministic corruptions measure the configured stress cases on this subset; they do not establish robustness to every real-world condition.
