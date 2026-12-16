"""Extract the selected checkpoint and summarize optional paired multilabel predictions."""

from pathlib import Path
import sys

import pandas as pd

DUTIES = [
    'monitor_duty', 'disseminator_duty', 'spokesperson_duty', 'entrepreneur_duty',
    'troubleshooter_duty', 'resource_allocator_duty', 'negotiator_duty',
    'figurehead_duty', 'leader_duty', 'liaison_duty',
]


def divide(numerator, denominator):
    return numerator / denominator if denominator else float('nan')


def confusion_scores(pairs):
    rows = []
    for duty in DUTIES:
        gold = pairs[f'human_{duty}']
        prediction = pairs[f'predicted_{duty}']
        if not (gold.isin([0, 1]).all() and prediction.isin([0, 1]).all()):
            raise ValueError(f'Use paired binary records for {duty}')
        tp = int((gold.eq(1) & prediction.eq(1)).sum())
        fp = int((gold.eq(0) & prediction.eq(1)).sum())
        fn = int((gold.eq(1) & prediction.eq(0)).sum())
        tn = int((gold.eq(0) & prediction.eq(0)).sum())
        rows.append({
            'duty': duty, 'n': len(pairs),
            'true_positive': tp, 'false_positive': fp, 'false_negative': fn, 'true_negative': tn,
            'accuracy': divide(tp+tn,len(pairs)), 'precision': divide(tp,tp+fp),
            'recall': divide(tp,tp+fn), 'f1_score': divide(2*tp,2*tp+fp+fn),
        })
    return pd.DataFrame(rows)


def main():
    data = Path(sys.argv[1])
    output = Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    epochs = pd.read_csv(data / 'classifier_evaluation.csv')
    selected = epochs.loc[epochs.epoch.eq(48)]
    if len(selected) != 1:
        raise ValueError('Expected one record for epoch 48')
    selected.to_csv(output / 'classifier_epoch_48.csv', index=False)
    if len(sys.argv) > 3:
        pairs = pd.read_csv(sys.argv[3])
        if pairs.empty:
            raise ValueError('Provide at least one paired evaluation observation')
        confusion_scores(pairs).to_csv(output / 'classifier_by_duty.csv', index=False)


if __name__ == '__main__':
    main()
