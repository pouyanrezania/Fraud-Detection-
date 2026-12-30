"""Audit fraud-review stability across chronological held-out windows.

Usage: python time_stability.py /path/to/creditcard.csv --output time_results
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

FEATURES = ['Time', 'Amount'] + [f'V{i}' for i in range(1, 29)]

def run(path, output):
    data = pd.read_csv(path)
    if not set(FEATURES + ['Class']).issubset(data.columns):
        raise ValueError('Missing expected ULB columns')
    if data[FEATURES + ['Class']].isna().any().any():
        raise ValueError('Missing data')
    data = data.sort_values('Time', kind='stable').reset_index(drop=True)
    a, b = int(len(data)*.6), int(len(data)*.8)
    train, valid, test = data.iloc[:a], data.iloc[a:b], data.iloc[b:].copy()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, class_weight='balanced'))
    model.fit(train[FEATURES], train.Class)
    val_score = model.predict_proba(valid[FEATURES])[:, 1]
    cal = LogisticRegression(max_iter=1000, random_state=42)
    cal.fit(logit(np.clip(val_score, 1e-12, 1-1e-12)).reshape(-1,1), valid.Class)
    test_score = model.predict_proba(test[FEATURES])[:, 1]
    test['risk_score'] = cal.predict_proba(logit(np.clip(test_score,1e-12,1-1e-12)).reshape(-1,1))[:,1]
    rows=[]
    for i, frame in enumerate(np.array_split(test,4),1):
        labels=frame.Class.to_numpy()
        scores=frame.risk_score.to_numpy()
        k=int(np.ceil(len(frame)*.005))
        chosen=np.argsort(-scores,kind='stable')[:k]
        caught=int(labels[chosen].sum())
        fraud=int(labels.sum())
        rows.append({'window':i,'start_time_seconds':float(frame.Time.min()),
                     'end_time_seconds':float(frame.Time.max()),'transactions':len(frame),
                     'fraud':fraud,'fraud_rate':fraud/len(frame),
                     'average_precision':float(average_precision_score(labels,scores)) if fraud else None,
                     'roc_auc':float(roc_auc_score(labels,scores)) if 0<fraud<len(frame) else None,
                     'brier':float(brier_score_loss(labels,scores)),
                     'mean_score':float(scores.mean()),'alerts_at_0_5pct':k,
                     'fraud_found_at_0_5pct':caught,'false_alarms':k-caught,
                     'precision_at_0_5pct':caught/k,
                     'recall_at_0_5pct':caught/fraud if fraud else None})
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'time_windows.csv',index=False)
    summary={'train_rows':len(train),'validation_rows':len(valid),'test_rows':len(test),
             'test_fraud':int(test.Class.sum()),'window_count':4,
             'note':'Each window has few fraud labels; estimates are noisy. Windows share one fixed model and calibration mapping.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(pd.DataFrame(rows).to_string(index=False))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('csv',type=Path)
    p.add_argument('--output',type=Path,default=Path('time_results'))
    args=p.parse_args();run(args.csv,args.output)
