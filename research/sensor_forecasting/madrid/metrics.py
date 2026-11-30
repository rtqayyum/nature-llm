"""Tie-aware common-FPR scoring and a portable threshold chosen on calibration roads."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_curve


def summarize(y, scores, threshold=None):
    fpr, tpr, levels = roc_curve(y, scores, drop_intermediate=False)
    if threshold is None:
        threshold = levels[np.flatnonzero(fpr <= .05)[-1]]
    flagged = scores >= threshold
    y = np.asarray(y, dtype=bool)
    tp, fp = int((flagged & y).sum()), int((flagged & ~y).sum())
    return {"r02": np.interp(.02, fpr, tpr), "r05": np.interp(.05, fpr, tpr),
            "r10": np.interp(.1, fpr, tpr), "average_precision": average_precision_score(y, scores),
            "threshold": float(threshold), "true_warnings": tp, "false_warnings": fp,
            "deployed_recall": tp / y.sum(), "deployed_fpr": fp / (~y).sum(),
            "deployed_precision": tp / (tp+fp) if tp+fp else 0.}
