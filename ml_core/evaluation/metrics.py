"""Binary metrics. Positive class is 'fake'. The score is the logit margin fake - real."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def decide(margin: np.ndarray) -> np.ndarray:
    """The application's rule: argmax over [real, fake]; an exact tie resolves to real."""
    return (np.asarray(margin) > 0).astype(int)


def _divide(a, b):
    return float(a) / float(b) if b else 0.0


def threshold_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    tp = int(((labels == 1) & (predictions == 1)).sum())
    tn = int(((labels == 0) & (predictions == 0)).sum())
    fp = int(((labels == 0) & (predictions == 1)).sum())
    fn = int(((labels == 1) & (predictions == 0)).sum())
    precision, recall = _divide(tp, tp + fp), _divide(tp, tp + fn)
    specificity = _divide(tn, tn + fp)
    return {
        "accuracy": _divide(tp + tn, len(labels)),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision, "recall": recall,
        "f1": _divide(2 * precision * recall, precision + recall),
        "false_positive_rate": _divide(fp, fp + tn),
        "false_negative_rate": _divide(fn, fn + tp),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "predicted_counts": {"real": tn + fn, "fake": tp + fp},
    }


def best_balanced_accuracy(labels: np.ndarray, margin: np.ndarray) -> dict:
    """DIAGNOSTIC ONLY: the best any threshold could do on these same images."""
    order = np.argsort(margin, kind="mergesort")
    s, y = np.asarray(margin)[order], np.asarray(labels)[order]
    positives, negatives = int(y.sum()), int(len(y) - y.sum())
    # Predict fake for everything after position k (k = 0..n).
    fn = np.concatenate([[0], np.cumsum(y)])
    tn = np.concatenate([[0], np.cumsum(1 - y)])
    valid = np.concatenate([[True], s[1:] != s[:-1], [True]])
    balanced = ((positives - fn) / max(positives, 1) + tn / max(negatives, 1)) / 2
    balanced = np.where(valid, balanced, -1.0)
    k = int(np.argmax(balanced))
    if k == 0:
        threshold = float(s[0]) - 1.0
    elif k == len(s):
        threshold = float(s[-1])
    else:
        threshold = float((s[k - 1] + s[k]) / 2)
    return {"balanced_accuracy": float(balanced[k]), "margin_threshold": threshold}


def evaluate_scores(labels, margin) -> dict:
    labels = np.asarray(labels, dtype=int)
    margin = np.asarray(margin, dtype=float)
    result = threshold_metrics(labels, decide(margin))
    both = 0 < labels.sum() < len(labels)
    result["roc_auc"] = float(roc_auc_score(labels, margin)) if both else None
    result["pr_auc"] = float(average_precision_score(labels, margin)) if both else None
    result["margin_quantiles"] = {
        name: {q: float(np.quantile(margin[labels == value], float(q)))
               for q in ("0.05", "0.25", "0.5", "0.75", "0.95")}
        for value, name in ((0, "real"), (1, "fake")) if (labels == value).any()}
    result["oracle_threshold_diagnostic_only"] = best_balanced_accuracy(labels, margin)
    return result


def threshold_sweep(labels, margin) -> list[dict]:
    """Behaviour at fixed, predeclared p(fake) thresholds. Not for choosing one."""
    labels, margin = np.asarray(labels, dtype=int), np.asarray(margin, dtype=float)
    rows = []
    for p in (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999):
        metrics = threshold_metrics(labels, (margin > np.log(p / (1 - p))).astype(int))
        rows.append({"p_fake_threshold": p, **{k: metrics[k] for k in (
            "accuracy", "balanced_accuracy", "false_positive_rate", "false_negative_rate")}})
    return rows


def bootstrap_ci(labels, margin, clusters, resamples: int, seed: int) -> dict:
    """95% cluster-bootstrap CIs (graph components are the resampling unit)."""
    labels, margin = np.asarray(labels, dtype=int), np.asarray(margin, dtype=float)
    unique, codes = np.unique(np.asarray(clusters), return_inverse=True)
    members = [np.flatnonzero(codes == i) for i in range(len(unique))]
    rng = np.random.default_rng(seed)
    samples = {"accuracy": [], "false_positive_rate": [], "false_negative_rate": [], "roc_auc": []}
    for _ in range(resamples):
        index = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        y, s = labels[index], margin[index]
        if not 0 < y.sum() < len(y):
            continue
        predicted = decide(s)
        samples["accuracy"].append((predicted == y).mean())
        samples["false_positive_rate"].append(predicted[y == 0].mean())
        samples["false_negative_rate"].append(1 - predicted[y == 1].mean())
        samples["roc_auc"].append(roc_auc_score(y, s))
    return {name: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
            for name, v in samples.items() if v}
