"""Image-level HAM10000 metrics with the canonical seven-class ordering."""

from dataclasses import dataclass

import numpy as np

from htl.utils.constants import CLASS_NAMES, CLASS_TO_IDX, NUM_CLASSES


MELANOMA = CLASS_TO_IDX["mel"]


def _identifiers(values, size, name, *, unique=False):
    values = np.asarray(values)
    if (
        values.shape != (size,) or values.dtype.kind not in "US"
        or not np.all(np.char.str_len(np.char.strip(values)))
    ):
        raise ValueError(f"{name} must contain one nonempty string per image.")
    if unique and np.unique(values).size != size:
        raise ValueError("image_id values must be unique.")
    return values


@dataclass(frozen=True, slots=True)
class Predictions:
    """One aligned row per image. Identifiers are one-dimensional string arrays."""

    logits: np.ndarray
    y_true: np.ndarray
    image_id: np.ndarray
    lesion_id: np.ndarray

    def __post_init__(self):
        logits = np.asarray(self.logits)
        labels = np.asarray(self.y_true)
        if logits.ndim != 2 or logits.shape[1] != NUM_CLASSES or logits.shape[0] == 0:
            raise ValueError("logits must have shape (N, 7) with N > 0.")
        if logits.dtype.kind not in "fiu" or not np.isfinite(logits).all():
            raise ValueError("logits must be finite real numbers.")
        size = len(logits)
        if (
            labels.shape != (size,) or labels.dtype.kind not in "iu"
            or np.any((labels < 0) | (labels >= NUM_CLASSES))
        ):
            raise ValueError("y_true must contain one integer label in [0, 6] per image.")
        images = _identifiers(self.image_id, size, "image_id", unique=True)
        lesions = _identifiers(self.lesion_id, size, "lesion_id")
        _, first, inverse = np.unique(lesions, return_index=True, return_inverse=True)
        if not np.array_equal(labels, labels[first][inverse]):
            raise ValueError("Each lesion_id must have one true label.")
        for name, values in (("logits", logits), ("y_true", labels),
                             ("image_id", images), ("lesion_id", lesions)):
            array = values.copy()
            array.flags.writeable = False
            object.__setattr__(self, name, array)


@dataclass(frozen=True, slots=True)
class MetricResult:
    scores: dict
    per_class: dict
    confusion_matrix: np.ndarray
    normalized_confusion_matrix: np.ndarray


def _confusion(encoded, weights=None):
    return np.bincount(encoded, weights=weights, minlength=NUM_CLASSES**2).reshape(
        NUM_CLASSES, NUM_CLASSES
    )


def _divide(numerator, denominator):
    return np.divide(
        numerator, denominator, out=np.zeros_like(denominator, dtype=np.float64),
        where=denominator != 0,
    )


def _f1_and_recall(matrix):
    support = matrix.sum(axis=1)
    true_positive = matrix.diagonal()
    return (
        _divide(2 * true_positive, support + matrix.sum(axis=0)),
        _divide(true_positive, support),
        support,
    )


def validation_classification_scores(labels, predictions):
    """Return macro-F1 and balanced accuracy without probability-based metrics."""
    matrix = _confusion(NUM_CLASSES * np.asarray(labels) + np.asarray(predictions))
    f1, recall, support = _f1_and_recall(matrix)
    return float(f1.mean()), float(recall[support > 0].mean())


def _classification_metrics(matrix):
    f1, recall, support = _f1_and_recall(matrix)
    predicted = matrix.sum(axis=0)
    true_positive = matrix.diagonal()
    precision = _divide(true_positive, predicted)
    total = float(support.sum())
    correct = float(true_positive.sum())
    negative = total - support[MELANOMA]
    false_positive = predicted[MELANOMA] - true_positive[MELANOMA]
    # Use floating totals in the generalized multiclass MCC calculation.
    p, t = predicted.astype(float), support.astype(float)
    denominator = np.sqrt((total**2 - p @ p) * (total**2 - t @ t))
    scores = {
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "accuracy": correct / total,
        "melanoma_sensitivity": float(recall[MELANOMA]) if support[MELANOMA] else np.nan,
        "melanoma_specificity": float(1 - false_positive / negative) if negative else np.nan,
        "melanoma_precision": float(precision[MELANOMA]),
        "mcc": float((correct * total - p @ t) / denominator) if denominator else 0.0,
    }
    per_class = {
        name: {
            "precision": float(precision[i]), "recall": float(recall[i]),
            "f1": float(f1[i]), "support": int(support[i]),
        }
        for i, name in enumerate(CLASS_NAMES)
    }
    return scores, per_class, support


class _OvRRanking:
    """Reuse the score ordering and tie groups in every weighted resample."""

    def __init__(self, labels, probabilities, label):
        scores = probabilities[:, label]
        self.order = np.argsort(scores, kind="stable")[::-1]
        ordered = scores[self.order]
        self.threshold_ends = np.r_[np.flatnonzero(ordered[1:] != ordered[:-1]), len(labels) - 1]
        self.positive = labels[self.order] == label

    def scores(self, weights):
        ordered_weights = weights[self.order]
        cumulative = np.cumsum(ordered_weights)[self.threshold_ends]
        tp = np.cumsum(ordered_weights * self.positive)[self.threshold_ends]
        fp = cumulative - tp
        # Macro OvR calls this only when every class has positive and
        # negative examples. Zero weight at a threshold contributes no area.
        tpr = np.r_[0.0, tp / tp[-1]]
        fpr = np.r_[0.0, fp / fp[-1]]
        auc = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) * 0.5)
        ap = np.sum(np.diff(tpr) * _divide(tp, cumulative))
        return auc, ap


class _Evaluation:
    """Prepare array operations shared by the point estimate and bootstrap."""

    def __init__(self, data, *, rankings=True, losses=True):
        predicted = data.logits.argmax(axis=1)
        self.correct = predicted == data.y_true
        self.encoded = (NUM_CLASSES * data.y_true + predicted).astype(np.int64)
        self.ranking = []
        self.loss = None
        if rankings or losses:
            logits = data.logits.astype(np.float64)
            with np.errstate(over="ignore"):
                shifted = logits - logits.max(axis=1, keepdims=True)
            exp = np.exp(shifted)
            normalizer = exp.sum(axis=1)
            if losses:
                self.loss = np.log(normalizer) - shifted[np.arange(len(logits)), data.y_true]
            if rankings:
                probabilities = exp / normalizer[:, None]
                self.ranking = [_OvRRanking(data.y_true, probabilities, i) for i in range(NUM_CLASSES)]

    def summarize(self, weights):
        matrix = _confusion(self.encoded, weights)
        scores, per_class, support = _classification_metrics(matrix)
        if self.loss is not None:
            included = weights > 0
            scores["nll"] = float(self.loss[included] @ (weights[included] / weights.sum()))
        if self.ranking:
            if np.all(support > 0):
                auc, ap = np.mean([ranking.scores(weights) for ranking in self.ranking], axis=0)
                scores["macro_auroc"] = float(auc)
                scores["macro_average_precision"] = float(ap)
            else:
                scores["macro_auroc"] = np.nan
                scores["macro_average_precision"] = np.nan
        return scores, per_class, matrix.astype(np.int64)


def compute_metrics(data: Predictions) -> MetricResult:
    """Compute the full applicable metric suite from logits.

    Macro-F1 always averages seven classes. Per-class precision, recall and F1
    use zero division = 0. Balanced accuracy averages supported recalls, as in
    scikit-learn. Missing melanoma positives or negatives make the corresponding
    sensitivity or specificity undefined. If any class is absent, both macro
    ranking metrics are NaN. Zero-support confusion rows remain zero.
    """
    scores, per_class, matrix = _Evaluation(data).summarize(np.ones(len(data.y_true), dtype=int))
    normalized = _divide(matrix, np.broadcast_to(matrix.sum(axis=1, keepdims=True), matrix.shape))
    return MetricResult(scores, per_class, matrix, normalized)


def compute_label_metrics(labels, predicted):
    """Use the same classification metrics when only hard predictions exist."""
    labels, predicted = np.asarray(labels), np.asarray(predicted)
    if (labels.ndim != 1 or not labels.size or predicted.shape != labels.shape
            or any(arr.dtype.kind not in "iu" or np.any((arr < 0) | (arr >= NUM_CLASSES))
                   for arr in (labels, predicted))):
        raise ValueError("Expected aligned, nonempty integer labels in [0, 6].")
    matrix = _confusion(NUM_CLASSES * labels + predicted)
    scores, per_class, support = _classification_metrics(matrix)
    normalized = _divide(matrix, np.broadcast_to(support[:, None], matrix.shape))
    return MetricResult(scores, per_class, matrix, normalized)
