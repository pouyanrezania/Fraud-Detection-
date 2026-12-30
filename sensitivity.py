"""Check sensitivity to exact duplicate transactions in the ULB data."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ['Time', 'Amount'] + [f'V{i}' for i in range(1, 29)]

def evaluate(data, name):
    a, b = int(len(data)*0.6), int(len(data)*0.8)
    train, valid, test = data.iloc[:a], data.iloc[a:b], data.iloc[b:]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, class_weight='balanced'))
    model.fit(train[FEATURES], train.Class)
    validation_scores = model.predict_proba(valid[FEATURES])[:, 1]
    scores = model.predict_proba(test[FEATURES])[:, 1]
    count = int(np.ceil(len(test)*0.005))
    ranked = np.argsort(-scores, kind='stable')[:count]
    found = int(test.iloc[ranked].Class.sum())
    metrics = {
        'dataset': name, 'rows': len(data), 'test_rows': len(test),
        'test_fraud': int(test.Class.sum()),
        'validation_average_precision': float(average_precision_score(valid.Class, validation_scores)),
        'test_average_precision': float(average_precision_score(test.Class, scores)),
        'test_roc_auc': float(roc_auc_score(test.Class, scores)),
        'test_brier_score': float(brier_score_loss(test.Class, scores)),
        'test_mean_score': float(scores.mean()),
        'test_fraud_rate': float(test.Class.mean()),
        'top_half_percent_alerts': count,
        'top_half_percent_fraud_found': found,
        'top_half_percent_recall': found / int(test.Class.sum())
    }
    bins = pd.DataFrame({'score': scores, 'actual': test.Class.to_numpy()})
    bins['decile'] = pd.qcut(bins.score.rank(method='first'), 10, labels=False)
    bins = bins.groupby('decile').agg(n=('actual','size'), observed_rate=('actual','mean'),
                                      mean_score=('score','mean'), fraud=('actual','sum')).reset_index()
    bins.insert(0, 'dataset', name)
    return metrics, bins

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('csv', type=Path)
    parser.add_argument('--output', type=Path, default=Path('sensitivity_results'))
    args = parser.parse_args()
    data = pd.read_csv(args.csv).sort_values('Time', kind='stable').reset_index(drop=True)
    if not set(FEATURES + ['Class']).issubset(data.columns):
        raise ValueError('Expected ULB dataset columns')
    if data[FEATURES + ['Class']].isna().any().any():
        raise ValueError('Missing data in required columns')
    original, original_cal = evaluate(data, 'original')
    clean = data.drop_duplicates().reset_index(drop=True)
    dedup, dedup_cal = evaluate(clean, 'deduplicated')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'sensitivity_metrics.json').write_text(json.dumps({
        'original': original, 'deduplicated': dedup,
        'duplicate_rows_removed': len(data)-len(clean)
    }, indent=2)+'\n')
    pd.concat([original_cal,dedup_cal]).to_csv(args.output/'calibration_deciles.csv',index=False)
    print('Exact duplicates removed:', len(data)-len(clean))
    print('Original AP:',round(original['test_average_precision'],4))
    print('Deduplicated AP:',round(dedup['test_average_precision'],4))

if __name__ == '__main__':
    main()
