| Dataset | Model | PR-AUC | Precision | Recall | F1 | Frauds caught | False alarms |
|---|---|---|---|---|---|---|---|
| Credit card | Logistic Regression | 0.693 | 0.403 | 0.811 | 0.538 | 77 of 95 | 114 |
| Credit card | Random Forest | 0.820 | 0.851 | 0.779 | 0.813 | 74 of 95 | 13 |
| Credit card | XGBoost | 0.816 | 0.881 | 0.779 | 0.827 | 74 of 95 | 10 |
| Credit card | TabM | 0.816 | 0.811 | 0.811 | 0.811 | 77 of 95 | 18 |
| Credit card | Kumo-Tabular | 0.830 | 0.852 | 0.789 | 0.820 | 75 of 95 | 13 |
| PaySim | Logistic Regression | 0.677 | 0.158 | 0.914 | 0.270 | 1501 of 1643 | 7991 |
| PaySim | Random Forest | 0.957 | 0.462 | 0.983 | 0.628 | 1615 of 1643 | 1883 |
| PaySim | XGBoost | 0.973 | 0.527 | 0.992 | 0.688 | 1630 of 1643 | 1463 |
| PaySim | TabM | 0.952 | 0.389 | 0.996 | 0.559 | 1636 of 1643 | 2570 |
| PaySim | Kumo-Tabular | 0.990 | 0.618 | 0.999 | 0.764 | 1641 of 1643 | 1014 |

Test set, threshold 0.5. PR-AUC of a random guess = the fraud rate (about 0.0013-0.0017).
