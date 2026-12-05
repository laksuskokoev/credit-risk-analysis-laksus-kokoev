# Findings — synthetic loan applications

This is an educational scenario, not a deployed credit decisioning system.

Sample: 5000 applications, observed default rate 20.42%. Stratified train/validation/test split 60/20/20.

## Model comparison on untouched test data

| Model | ROC-AUC | PR-AUC | Recall | Rejected | Toy cost (RUB) |
|---|---:|---:|---:|---:|---:|
| baseline | 0.5000 | 0.2040 | 100.0% | 100.0% | 3,980,000 |
| logistic_regression | 0.7280 | 0.4362 | 83.3% | 61.3% | 3,575,000 |
| approve_all | n/a | n/a | n/a | 0.0% | 8,160,000 |
| reject_all | n/a | n/a | n/a | 100.0% | 3,980,000 |

The validation-selected logistic decision threshold is 0.1340.

## Decision assumptions

- Approved applicant defaults: illustrative loss of 40,000 RUB.
- Rejected non-defaulting applicant: illustrative forgone margin of 5,000 RUB.
- The threshold is tuned only on validation data: all distinct score cutoffs and approve-all are compared. Ties favor fewer rejections.
- Approve-all and reject-all are fixed no-model benchmarks, not fitted policies.
- Costs omit funding, time value of money, recovery, customer impact and operational expenses.

## Recommendation

Use the logistic model as a learning benchmark if it improves test ranking and assumed costs, but **do not deploy** based on these synthetic results.
Validate probabilities/calibration on real consented data; study drift, subgroup performance, governance, legal requirements and independent model validation.

## Limitations

Synthetic outcomes were generated from a known formula; observed predictive performance can be optimistic versus a real credit portfolio. This is not evidence of real-world bank profit or performance.
