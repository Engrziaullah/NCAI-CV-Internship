"""
metrics.py
----------
Confusion-matrix-based segmentation metrics (IoU, Dice, precision, recall,
F1). Extracted from the main project's src/train.py so this classical-CV
notebook doesn't need to import PyTorch / segmentation_models_pytorch just
to reuse a metrics function - a "no deep learning" project shouldn't need
a deep learning framework installed to run.

This is the exact same logic (and produces identical numbers) as
bacterial-colony-segmentation/src/train.py's metrics_from_confusion, kept
in sync by hand since the two projects are intentionally independent.
"""
import numpy as np


def metrics_from_confusion(confusion):
    """Derive per-class IoU, Dice, precision, recall, and F1 directly from
    a confusion matrix (rows = ground truth, columns = predicted).

    A class is left as NaN (rather than 0) for a metric when it has no
    ground-truth pixels AND was never predicted - "undefined", not "wrong".
    """
    num_classes = confusion.shape[0]
    iou = np.full(num_classes, np.nan)
    dice = np.full(num_classes, np.nan)
    precision = np.full(num_classes, np.nan)
    recall = np.full(num_classes, np.nan)
    f1 = np.full(num_classes, np.nan)

    for c in range(num_classes):
        tp = confusion[c, c]
        fp = confusion[:, c].sum() - tp
        fn = confusion[c, :].sum() - tp

        if tp + fp + fn > 0:
            iou[c] = tp / (tp + fp + fn)
            dice[c] = 2 * tp / (2 * tp + fp + fn)
        if tp + fp > 0:
            precision[c] = tp / (tp + fp)
        if tp + fn > 0:
            recall[c] = tp / (tp + fn)
        if not np.isnan(precision[c]) and not np.isnan(recall[c]):
            # both are legitimately defined (even if zero) - F1 is 0 in the
            # degenerate case rather than NaN, matching standard convention
            # (NaN is reserved for "undefined", not "measured and it's zero").
            f1[c] = (2 * precision[c] * recall[c] / (precision[c] + recall[c])
                     if (precision[c] + recall[c]) > 0 else 0.0)

    return {"iou": iou, "dice": dice, "precision": precision, "recall": recall, "f1": f1}
