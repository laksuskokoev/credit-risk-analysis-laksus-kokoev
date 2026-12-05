# Credit Risk Analysis — Logistic Regression & Decision Costs

**Data Analytics / Risk Analytics · Synthetic dataset**

## Business question
How can a lender estimate 12-month default risk, compare a transparent model to a baseline, and select a decision threshold when false approvals and false rejections have different costs?

**This is an educational simulation, not a real-world credit-scoring product.** All 5,000 records are synthetic and contain no personal data.

## What is included
- Reproducible synthetic applications: `src/generate_data.py`
- Data validation and leakage-aware 60/20/20 train/validation/test split
- Baseline vs standardized logistic regression with ROC-AUC and PR-AUC
- Threshold optimized over distinct validation score cutoffs using **illustrative** decision costs
- Holdout evaluation, confusion matrix, and approve-all/reject-all cost benchmarks
- Exploratory SQLite-compatible SQL queries, Jupyter analysis notebook, unit tests

## Results
See [model comparison and decision limitations](reports/findings.md) and [numeric results](reports/metrics.json).

![ROC curve](figures/roc_curve.png)

![Confusion matrix](figures/confusion_matrix.png)

## Run
From the repository root, using Python 3.10+:

```bash
python -m pip install -r requirements.txt
python -m src.generate_data
python -m src.analysis
python -m unittest discover -s tests -v
```

## Folder layout
`data/` artificial applications · `src/` generation and analysis · `sql/` exploratory SQL · `notebooks/` analysis notebook · `reports/` model metrics and recommendations · `figures/` plots · `tests/` automated tests.

## Interpretation and ethics
The cost of an approved default (40,000 RUB) and forgone margin on a rejected good application (5,000 RUB) are **hypothetical modeling inputs**, not established banking figures. A decision threshold minimizing these assumed costs is not automatically valid or fair for real applicants. Before any real use, independent validation, calibration, legal compliance, bias assessment and responsible human oversight are necessary.

