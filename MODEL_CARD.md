# Model card · First EMI

## Prediction and scope

The scenario is a vehicle loan at disbursement. The target is the probability that its first scheduled EMI is missed on the due date. The data covers originated loans. Performance for rejected applications is unobserved. Final disbursement terms might be unavailable earlier in an application. The product is a portfolio demonstration for fictional scenarios and retrospective analytics only.

## Inputs and preprocessing

Thirteen scenario fields become nineteen model inputs. See [source mapping](data/README.md). The six added features are indicators for no history and unscored history, active and overdue shares of primary accounts, disbursement divided by asset cost, and existing primary balance divided by disbursement. Shares use a minimum denominator of one. Unknown bureau scores get a fixed 650 placeholder along with the separate indicators. This value has no credit interpretation.

Non-negative amounts, counts, history and the balance multiple use log(1+x) to compress tails. Negative primary balances are floored at zero for this exercise, which loses information about credits. The simulator accepts non-negative balances only. Only the logistic model uses training-set standardization. Missing employment stays in a separate audit category. No synthetic oversampling or class weighting is used. Average precision is compared with observed prevalence.

## Validation design and limitations

- Disbursals are partitioned by date. XGBoost uses a seeded eight-trial Optuna search. The other three candidates use fixed settings. Raw Brier on the selection window determines the app default. Selection scores are in models/metadata.json. Final base models are refitted on August and early September.
- The same late-September records fit separate sigmoid and isotonic mappings for each model. Only sigmoid mappings are served. Their affine transformation of model margins allows direct decomposition of calibrated log odds. Isotonic regression is an evaluation-only comparator.
- The October labels are used only for final performance reporting, diagnostic plots, threshold exploration and group audits. The exact first due dates and label availability dates are missing. The chronological partition cannot prove prior outcomes were available by the next window. A production backtest would need a label maturity gap, more cohorts and independent review.
- Validation covered only three months of 2018. The October rate rose 4.52 percentage points relative to late September. All four sigmoid calibrators underestimated the later rate. The LightGBM top decile averaged 30.61% predicted against 36.05% observed. Its bottom decile averaged 7.91% against 11.11%. This systematic gap limits probability interpretation. Investigate drift on fresh cohorts before considering recalibration.
- The ROC chart uses subsampled points for display. Metrics use every held-out record. The observed CatBoost AUC of 0.6201 indicates modest separation. Differences between tree models are too small to support strong claims. An always-on-time classifier would reach 76.49% accuracy while catching zero misses.

## Interpretation

The tree models use native TreeSHAP contributions. The linear model uses independent-feature SHAP, computed as each coefficient times its standardized input relative to the fitted training mean. The references can differ across model families. With raw bias b, SHAP values s, calibration slope a and intercept c, the displayed probability equals sigmoid(a × b + c + sum(a × s)). The simulator exports all contributions and shows the eight largest by magnitude. Training compares the reconstructed predictions against native predictions on a fixed sample of 1,500 held-out rows for each model. Global importance is the mean absolute calibrated contribution in that sample.

Contributions describe model associations. Derived features can share information and split importance. They cannot identify causes or justify adverse action. The display score is round(850 − 550 × probability). No bureau equivalence is implied. Routing uses the unrounded probability. At 24.9876% a case remains below a 25% cutoff even if rounded to 25.0% for display.

## Review sensitivity

| Cutoff | Reviewed | Misses caught | On-time loans flagged | Misses unflagged |
|---|---:|---:|---:|---:|
| 20% | 45,516 | 13,750 | 31,766 | 9,380 |
| 25% | 18,913 | 6,370 | 12,543 | 16,760 |
| 30% | 3,542 | 1,515 | 2,027 | 21,615 |

These results use sigmoid LightGBM. The simulator computes false positives × assumed false alert cost + false negatives × assumed miss cost. It omits review effectiveness, recoveries, exposure, borrowing costs and lost opportunities. The minimum on this sweep is exploratory. Use a separate future period to evaluate a chosen threshold.

## Group checks

At 25%, LightGBM recall was 31.27% for salaried borrowers (40,420 loans) and 25.03% for self-employed borrowers (54,373 loans). False positive rates were 18.59% and 15.13% respectively. Another 3,571 loans lacked employment information. The observed gaps warrant investigation even though employment is excluded from model inputs.

Approximate age uses elapsed days at disbursement divided by 365.2425. Two-digit birth years are interpreted as 19xx except 00, treated as 2000. Employment and age appear only in analytics. Bureau coverage is an input and a diagnostic slice. Groups of fewer than 50 or with a single outcome class are skipped in the audit. All three group dimensions reconcile to the full holdout in this version. No sex or gender field is available. Proxies, selection effects and missing demographic variables constrain any fairness conclusion.
