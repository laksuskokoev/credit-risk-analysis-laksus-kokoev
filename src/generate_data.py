"""Reproducible synthetic credit applications. Not real borrower data."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def make_dataset(n=5000, seed=42):
    rng=np.random.default_rng(seed)
    age=rng.integers(21,67,n)
    income=np.round(rng.lognormal(np.log(85000),0.48,n),2)
    loan=np.round(rng.uniform(20000,650000,n),2)
    employment=rng.integers(0,21,n)
    late=rng.poisson(0.45,n).clip(0,5)
    utilization=np.round(rng.beta(2.3,3.2,n),3)
    debt_income=np.round(rng.beta(2.2,4.5,n),3)
    months=rng.choice([6,12,18,24,36],n,p=[.08,.28,.12,.37,.15])
    z=(-3.45 + 2.3*utilization + 2.5*debt_income + 0.70*late +
       0.30*(loan/income > 3) - 0.045*employment + 0.20*(months>=24))
    prob=1/(1+np.exp(-z))
    default=rng.binomial(1,prob)
    return pd.DataFrame({'application_id':np.arange(1,n+1),'age':age,'monthly_income_rub':income,
        'loan_amount_rub':loan,'employment_years':employment,'previous_late_payments':late,
        'credit_utilization':utilization,'debt_to_income':debt_income,'loan_term_months':months,
        'default_12m':default})
if __name__=='__main__':
    out=ROOT/'data'/'applications_synthetic.csv'
    out.parent.mkdir(exist_ok=True)
    df=make_dataset(); df.to_csv(out,index=False)
    print(f'Created {out}: {len(df):,} rows, default rate={df.default_12m.mean():.2%}')
