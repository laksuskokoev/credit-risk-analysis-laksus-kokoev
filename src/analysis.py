"""Credit risk benchmark with train/validation/test separation and transparent costs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (roc_auc_score,average_precision_score,brier_score_loss,
    roc_curve,confusion_matrix,precision_score,recall_score)
ROOT=Path(__file__).resolve().parents[1]
FEATURES=['age','monthly_income_rub','loan_amount_rub','employment_years',
          'previous_late_payments','credit_utilization','debt_to_income','loan_term_months']
# Toy decision model: accepting a default costs 40,000 rubles; rejecting a nondefault
# application forgoes 5,000 rubles of margin. These are assumptions, not estimates.
LOSS_DEFAULT=40_000
LOST_MARGIN=5_000

def expected_cost(y,p,threshold):
    """Total hypothetical cost: predict default => reject application."""
    y=np.asarray(y,dtype=int)
    reject=np.asarray(p)>=threshold
    return int(np.sum((~reject)&(y==1))*LOSS_DEFAULT + np.sum(reject&(y==0))*LOST_MARGIN)

def choose_threshold(y_validation, p_validation):
    """Minimize toy costs across distinct validation decisions, including approve-all.

    Equal scores always receive the same decision. When several policies have
    equal validation cost, select the one that rejects fewer applications.
    """
    y = np.asarray(y_validation, dtype=int)
    p = np.asarray(p_validation, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or not len(y):
        raise ValueError('Validation labels and scores must be matching, nonempty vectors')
    if not np.all(np.isin(y, [0, 1])) or not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError('Require binary labels and probability scores between zero and one')
    order = np.argsort(-p, kind='stable')
    scores, labels = p[order], y[order]
    # The first candidate approves everyone; each subsequent candidate rejects
    # one more score group. Correctly rejecting a default avoids its loss.
    boundaries = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    cost_deltas = np.where(labels == 1, -LOSS_DEFAULT, LOST_MARGIN)
    costs = int(labels.sum()) * LOSS_DEFAULT + np.r_[0, np.cumsum(cost_deltas)[boundaries]]
    best = int(costs.argmin())
    threshold = np.nextafter(scores[0], np.inf) if best == 0 else scores[boundaries[best - 1]]
    return float(threshold), int(costs[best])


def policy_baselines(y):
    """Compute holdout costs for two fixed actions requiring no probability score."""
    y = np.asarray(y, dtype=int)
    return {
        'approve_all': {'rejection_rate': 0.0, 'assumed_cost_rub': int(y.sum()) * LOSS_DEFAULT},
        'reject_all': {'rejection_rate': 1.0, 'assumed_cost_rub': int((y == 0).sum()) * LOST_MARGIN},
    }


def evaluate(y,p,threshold):
    pred=np.asarray(p)>=threshold
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'roc_auc':round(float(roc_auc_score(y,p)),4),
      'pr_auc':round(float(average_precision_score(y,p)),4),
      'brier':round(float(brier_score_loss(y,p)),4),
      'precision':round(float(precision_score(y,pred,zero_division=0)),4),
      'recall':round(float(recall_score(y,pred,zero_division=0)),4),
      'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),
      'rejection_rate':round(float(np.mean(pred)),4),
      'assumed_cost_rub':expected_cost(y,p,threshold)}

def run():
    df=pd.read_csv(ROOT/'data'/'applications_synthetic.csv')
    assert df.application_id.is_unique and df[FEATURES+['default_12m']].notna().all().all()
    assert set(df.default_12m.unique())=={0,1}
    x=df[FEATURES]; y=df.default_12m
    # Stratified 60/20/20 split. Model and scaler see training data only.
    x_train,x_temp,y_train,y_temp=train_test_split(x,y,test_size=.4,
                                                   stratify=y,random_state=42)
    x_val,x_test,y_val,y_test=train_test_split(x_temp,y_temp,test_size=.5,
                                               stratify=y_temp,random_state=42)
    models={'baseline':DummyClassifier(strategy='prior'),
            'logistic_regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1500,random_state=42))}
    metrics={}; selected={}
    for name,model in models.items():
        model.fit(x_train,y_train)
        pv=model.predict_proba(x_val)[:,1]
        # Threshold selected on validation, never on the holdout test set.
        threshold, validation_cost = choose_threshold(y_val, pv)
        selected[name]={'model':model,'threshold':threshold,
                        'validation_cost':validation_cost}
        pt=model.predict_proba(x_test)[:,1]
        metrics[name]={'validation':evaluate(y_val,pv,threshold),
                       'test':evaluate(y_test,pt,threshold),
                       'threshold_selected_on_validation':threshold}
    lr=selected['logistic_regression']['model']
    ptest=lr.predict_proba(x_test)[:,1]
    fpr,tpr,_=roc_curve(y_test,ptest)
    fig,ax=plt.subplots(figsize=(7,5));ax.plot(fpr,tpr,label=f'Logistic regression AUC={roc_auc_score(y_test,ptest):.3f}')
    ax.plot([0,1],[0,1],ls='--',label='Random');ax.set(xlabel='False positive rate',ylabel='True positive rate',title='ROC curve — held-out test set')
    ax.legend();fig.tight_layout();fig.savefig(ROOT/'figures'/'roc_curve.png',dpi=160);plt.close(fig)
    threshold=selected['logistic_regression']['threshold']
    m=confusion_matrix(y_test,ptest>=threshold,labels=[0,1])
    fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(m,cmap='Blues')
    for (i,j),v in np.ndenumerate(m):ax.text(j,i,str(v),ha='center',va='center',fontsize=14)
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Approve','Reject'],yticklabels=['No default','Default'],xlabel='Decision',ylabel='Actual',title='Decision matrix — test set')
    fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(ROOT/'figures'/'confusion_matrix.png',dpi=160);plt.close(fig)
    result={'dataset':{'rows':len(df),'default_rate':round(float(y.mean()),4),
                       'train_rows':len(x_train),'validation_rows':len(x_val),'test_rows':len(x_test)},
            'assumptions':{'loss_per_approved_default_rub':LOSS_DEFAULT,
                           'lost_margin_per_rejected_good_rub':LOST_MARGIN},
            'models':metrics,
            'fixed_policies_test':policy_baselines(y_test)}
    (ROOT/'reports'/'metrics.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    report=['# Findings — synthetic loan applications','',
     'This is an educational scenario, not a deployed credit decisioning system.','',
     f"Sample: {len(df)} applications, observed default rate {y.mean():.2%}. Stratified train/validation/test split 60/20/20.",
     '', '## Model comparison on untouched test data','',
     '| Model | ROC-AUC | PR-AUC | Recall | Rejected | Toy cost (RUB) |',
     '|---|---:|---:|---:|---:|---:|']
    for name in models:
        z=metrics[name]['test'];report.append(f"| {name} | {z['roc_auc']:.4f} | {z['pr_auc']:.4f} | {z['recall']:.1%} | {z['rejection_rate']:.1%} | {z['assumed_cost_rub']:,} |")
    for name, z in result['fixed_policies_test'].items():
        report.append(f"| {name} | n/a | n/a | n/a | {z['rejection_rate']:.1%} | {z['assumed_cost_rub']:,} |")
    validation_threshold = metrics['logistic_regression']['threshold_selected_on_validation']
    report+=['', f'The validation-selected logistic decision threshold is {validation_threshold:.4f}.',
     '', '## Decision assumptions','',

     f'- Approved applicant defaults: illustrative loss of {LOSS_DEFAULT:,} RUB.',
     f'- Rejected non-defaulting applicant: illustrative forgone margin of {LOST_MARGIN:,} RUB.',
     '- The threshold is tuned only on validation data: all distinct score cutoffs and approve-all are compared. Ties favor fewer rejections.',
     '- Approve-all and reject-all are fixed no-model benchmarks, not fitted policies.',
     '- Costs omit funding, time value of money, recovery, customer impact and operational expenses.',
     '', '## Recommendation','',
     'Use the logistic model as a learning benchmark if it improves test ranking and assumed costs, but **do not deploy** based on these synthetic results.',
     'Validate probabilities/calibration on real consented data; study drift, subgroup performance, governance, legal requirements and independent model validation.',
     '', '## Limitations','',
     'Synthetic outcomes were generated from a known formula; observed predictive performance can be optimistic versus a real credit portfolio. This is not evidence of real-world bank profit or performance.']
    (ROOT/'reports'/'findings.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result
if __name__=='__main__':run()
