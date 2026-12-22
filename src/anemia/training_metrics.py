"""Unweighted monitoring metrics; never used for gradients or threshold tuning."""
import time

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                              brier_score_loss, confusion_matrix, f1_score, precision_score,
                              recall_score, roc_auc_score)


def evaluate(model, X, y, threshold=0.5):
    start = time.perf_counter()
    model.eval()
    with torch.inference_mode():
        logits = model(X)
        # Stable unweighted log-loss of raw sigmoid probabilities, without clipping.
        unweighted_loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y).item()
        probability = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
    inference_time = time.perf_counter()-start
    target = y.cpu().numpy().astype(np.int64)
    if not np.isfinite(probability).all() or not np.isfinite(unweighted_loss):
        raise FloatingPointError('Nonfinite monitoring output.')
    predicted = (probability >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(target, predicted, labels=[0, 1]).ravel()
    two_classes = len(np.unique(target)) == 2
    result = {'accuracy': accuracy_score(target, predicted),
              'precision': precision_score(target, predicted, zero_division=0),
              'recall': recall_score(target, predicted, zero_division=0),
              'f1_score': f1_score(target, predicted, zero_division=0),
              'roc_auc': roc_auc_score(target, probability) if two_classes else None,
              'log_loss': unweighted_loss,
              'average_precision': average_precision_score(target, probability) if two_classes else None,
              'specificity': tn/(tn+fp) if tn+fp else None,
              'balanced_accuracy': balanced_accuracy_score(target, predicted) if two_classes else None,
              'brier_score': brier_score_loss(target, probability),
              'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
              'prediction_positive_count': int(predicted.sum()),
              'undefined_metric_reason': '' if two_classes else 'monitoring has one class; ROC-AUC/AP/balanced accuracy undefined',
              'zero_division_policy': 'precision/recall/F1=0 for zero denominator',
              'inference_time_seconds': inference_time}
    return result, probability
