## Experiment 1:
Which model performs best?

Table I — Overall Prediction Performance

Input control : Use past 3s, estimate next 1s
| Model | ADE (px) | FDE (px) | RMSE | 
| --- | --- | --- | --- |
| Constant Position | TBD	| TBD | TBD |
| Constant Velocity | TBD | TBD | TBD |
| Linear Regression | TBD | TBD | TBD |
| Random Forest | TBD | TBD | TBD |
| MLP | TBD | TBD | TBD |

Estimate result: The best model in prediction
## Experiment 2:
Does Observation Length affect precision?

Input Control: Best model we get from E1
| Model | Observation Length | Prediction Horizon | ADE (px) | FDE (px) |
| --- | --- | --- | --- | --- |
| Best Model | 0.5s | 1s | — | — |
| Best Model | 1s | 1s | — | — |
| Best Model | 2s | 1s | — | — |
| Best Model | 3s | 1s | — | — |

Expected outcome: Best observation length . Longer may be better.

## Experiment 3:
Reliable Prediction Horizon. By our trained prediction model, how far can we see?

The model we used is from E1 and E2

Set a ADE value to be our threshold
| Error Threshold | Tolerance Level | Reliable Prediction Horizon |
| --- | --- | --- |
| TBD| Strict | TBD |
| TBD | Moderate | TBD |
| TBD | Relaxed | TBD |