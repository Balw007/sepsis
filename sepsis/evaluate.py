"""Metrics at row level and patient level, and threshold selection."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)


def best_f1_threshold(y_val, p_val):
    precision, recall, thresholds = precision_recall_curve(y_val, p_val)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def recall_threshold(y_val, p_val, target=0.70):
    """Highest threshold that still catches `target` of sepsis rows on validation."""
    _, recall, thresholds = precision_recall_curve(y_val, p_val)
    ok = np.where(recall[:-1] >= target)[0]
    return float(thresholds[ok[-1]])


def scores(y, p, patients, threshold):
    alarm = (p >= threshold).astype(int)
    per = pd.DataFrame({"id": patients, "y": y, "a": alarm}).groupby("id")[["y", "a"]].max()
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "row_recall": float(recall_score(y, alarm)),
        "row_precision": float(precision_score(y, alarm, zero_division=0)),
        "sepsis_patients_flagged": float(per.a[per.y == 1].mean()),
        "other_patients_flagged": float(per.a[per.y == 0].mean()),
    }
