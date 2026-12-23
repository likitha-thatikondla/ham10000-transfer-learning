"""Percentile confidence intervals from lesion-cluster resampling."""

from dataclasses import dataclass

import numpy as np

from htl.eval.metrics import MELANOMA, Predictions, _confusion, _Evaluation, _f1_and_recall


@dataclass(frozen=True, slots=True)
class ConfidenceInterval:
    estimate: float
    lower: float
    upper: float
    valid_resamples: int
    invalid_resamples: int


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    intervals: dict[str, ConfidenceInterval]
    missing_class_resamples: int


def _sample_weights(lesion_id, n_resamples, seed):
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, (int, np.integer)) or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer.")
    lesions, inverse = np.unique(lesion_id, return_inverse=True)
    count = len(lesions)
    rng = np.random.default_rng(seed)
    for _ in range(n_resamples):
        draws = rng.integers(0, count, size=count)
        yield np.bincount(draws, minlength=count)[inverse]


def _interval(estimate, samples):
    samples = np.asarray(samples)
    valid = samples[np.isfinite(samples)]
    lower, upper = np.percentile(valid, (2.5, 97.5)) if valid.size else (np.nan, np.nan)
    return ConfidenceInterval(float(estimate), float(lower), float(upper),
                              int(valid.size), int(samples.size - valid.size))


def _summary(data, evaluate, n_resamples, seed):
    estimate = evaluate(np.ones(len(data.y_true), dtype=int))
    samples = {name: [] for name in estimate}
    missing = 0
    for weights in _sample_weights(data.lesion_id, n_resamples, seed):
        values = evaluate(weights)
        for name, value in values.items():
            samples[name].append(value)
        missing += np.unique(data.y_true[weights > 0]).size < data.logits.shape[1]
    return BootstrapResult(
        {name: _interval(estimate[name], values) for name, values in samples.items()},
        int(missing),
    )


def cluster_bootstrap(data: Predictions, *, n_resamples=2000, seed=42, metrics=None):
    """Return 95% CIs for scalar metrics and per-class precision/recall/F1.

    Optionally request a subset by score name such as ("accuracy",). Per-class
    names use the form "mel.f1". Supports and confusion matrices are descriptive.
    Each resample draws the original number of unique lesions with replacement.
    """
    requested = tuple(metrics) if metrics is not None else None
    prepared = _Evaluation(
        data, rankings=requested is None or bool(
            {"macro_auroc", "macro_average_precision"}.intersection(requested)
        ),
        losses=requested is None or "nll" in requested,
    )

    def evaluate(weights):
        if requested == ("accuracy",):
            return {"accuracy": float(weights @ prepared.correct / weights.sum())}
        scores, per_class, _ = prepared.summarize(weights)
        scores.update({f"{label}.{key}": value for label, result in per_class.items()
                       for key, value in result.items() if key != "support"})
        if requested is None:
            return scores
        if not requested or not set(requested).issubset(scores):
            raise ValueError("metrics must contain supported bootstrap metric names.")
        return {name: scores[name] for name in requested}

    return _summary(data, evaluate, n_resamples, seed)


def paired_bootstrap(first: Predictions, second: Predictions, *, n_resamples=2000, seed=42):
    """Estimate first-minus-second differences on exactly aligned image rows."""
    if any(not np.array_equal(getattr(first, field), getattr(second, field))
           for field in ("image_id", "y_true", "lesion_id")):
        raise ValueError("Paired predictions must have aligned image IDs, labels, and lesion IDs.")
    a = _Evaluation(first, rankings=False, losses=False)
    b = _Evaluation(second, rankings=False, losses=False)

    def evaluate(weights):
        a_f1, a_recall, support = _f1_and_recall(_confusion(a.encoded, weights))
        b_f1, b_recall, _ = _f1_and_recall(_confusion(b.encoded, weights))
        return {
            "macro_f1": float(a_f1.mean() - b_f1.mean()),
            "melanoma_recall": float(a_recall[MELANOMA] - b_recall[MELANOMA])
            if support[MELANOMA] else np.nan,
        }

    return _summary(first, evaluate, n_resamples, seed)


def interpret_comparison(interval: ConfidenceInterval) -> str:
    """Apply D33 in the direction first minus second."""
    estimate, lower, upper = interval.estimate, interval.lower, interval.upper
    if not np.isfinite((estimate, lower, upper)).all():
        return "undefined"
    if lower > upper:
        raise ValueError("Confidence interval lower bound exceeds its upper bound.")
    if lower <= 0 <= upper:
        return "indistinguishable"
    if abs(estimate) < 0.02:
        return "marginal"
    return "better" if estimate > 0 else "worse"
