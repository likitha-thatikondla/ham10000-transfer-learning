import numpy as np
import pytest
from scipy.special import softmax
from sklearn import metrics as sk

from htl.eval.bootstrap import (
    ConfidenceInterval,
    _sample_weights,
    cluster_bootstrap,
    interpret_comparison,
    paired_bootstrap,
)
from htl.eval.metrics import Predictions, compute_metrics


def _fixture(n_lesions=21, seed=42):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(n_lesions) % 7, 2)
    return Predictions(
        rng.normal(size=(len(labels), 7)), labels,
        [f"i{i}" for i in range(len(labels))],
        np.repeat([f"l{i}" for i in range(n_lesions)], 2),
    )


def test_t08_5_fixed_seed_confidence_intervals_and_local_rng():
    data = _fixture()
    global_before = np.random.get_state()
    first = cluster_bootstrap(data, n_resamples=60, seed=13)
    second = cluster_bootstrap(data, n_resamples=60, seed=13)
    assert first == second
    after = np.random.get_state()
    assert global_before[0] == after[0] and global_before[2:] == after[2:]
    np.testing.assert_array_equal(global_before[1], after[1])
    scores = compute_metrics(data)
    assert first.intervals["macro_f1"].estimate == scores.scores["macro_f1"]
    assert first.intervals["mel.precision"].estimate == scores.per_class["mel"]["precision"]
    assert first.intervals["macro_average_precision"].valid_resamples > 0


def test_t08_6_draws_whole_lesions_with_multiplicity():
    lesions = np.array(["small", "big", "medium", "big", "medium", "big"])
    draws = list(_sample_weights(lesions, 30, 42))
    assert any(draw.max() > 1 for draw in draws)
    for weights in draws:
        assert weights[1] == weights[3] == weights[5]
        assert weights[2] == weights[4]
        assert weights[[0, 1, 2]].sum() == 3


def test_weighted_ranking_intervals_match_expanded_sklearn_resamples():
    data = _fixture(n_lesions=49)
    # Ties and integer multiplicities both affect AP and AUROC.
    data = Predictions(data.logits.round(), data.y_true, data.image_id, data.lesion_id)
    auc, ap = [], []
    for weights in _sample_weights(data.lesion_id, 20, 42):
        rows = np.repeat(np.arange(len(weights)), weights)
        labels = data.y_true[rows]
        if len(np.unique(labels)) < 7:
            continue
        probabilities = softmax(data.logits[rows], axis=1)
        auc.append(sk.roc_auc_score(labels, probabilities, multi_class="ovr"))
        ap.append(sk.average_precision_score(np.eye(7)[labels], probabilities))
    result = cluster_bootstrap(data, n_resamples=20)
    for key, expected in (("macro_auroc", auc), ("macro_average_precision", ap)):
        interval = result.intervals[key]
        assert interval.valid_resamples == len(expected)
        assert (interval.lower, interval.upper) == pytest.approx(np.percentile(expected, [2.5, 97.5]))


def test_t08_7_paired_antisymmetry_and_identical_models():
    first = _fixture()
    second = _fixture(seed=43)
    ab = paired_bootstrap(first, second, n_resamples=80)
    ba = paired_bootstrap(second, first, n_resamples=80)
    aa = paired_bootstrap(first, first, n_resamples=80)
    for metric, forward in ab.intervals.items():
        backward = ba.intervals[metric]
        assert forward.estimate == -backward.estimate
        assert forward.lower == pytest.approx(-backward.upper)
        assert forward.upper == pytest.approx(-backward.lower)
        identical = aa.intervals[metric]
        assert (identical.estimate, identical.lower, identical.upper) == (0, 0, 0)
        assert identical.valid_resamples == forward.valid_resamples


def test_t08_8_cluster_coverage_and_naive_undercoverage():
    # Preselected seed 42. Population: 10,000 lesions at 75% true accuracy,
    # four perfectly correlated image outcomes per lesion. Sample 80 lesions
    # per fixture without replacement and use B=200 for both intervals.
    rng = np.random.default_rng(42)
    truth = 0.75
    cluster_covered = image_covered = 0
    image_ids = np.array([f"i{i}" for i in range(320)])
    labels = np.full(320, 5)
    lesion_ids = np.repeat([f"l{i}" for i in range(80)], 4)
    for i in range(300):
        correct = np.repeat(rng.choice(10_000, size=80, replace=False) < 7_500, 4)
        logits = np.eye(7)[np.where(correct, 5, 0)]
        data = Predictions(logits, labels, image_ids, lesion_ids)
        naive = Predictions(logits, labels, image_ids, image_ids)
        cluster_ci = cluster_bootstrap(data, seed=i, n_resamples=200, metrics=("accuracy",)).intervals["accuracy"]
        image_ci = cluster_bootstrap(naive, seed=i, n_resamples=200, metrics=("accuracy",)).intervals["accuracy"]
        cluster_covered += cluster_ci.lower <= truth <= cluster_ci.upper
        image_covered += image_ci.lower <= truth <= image_ci.upper
    print(f"Cluster coverage: {cluster_covered}/300. Naive coverage: {image_covered}/300.")
    assert 0.92 <= cluster_covered / 300 <= 0.98
    assert image_covered < cluster_covered
    assert image_covered / 300 < 0.92


def test_t08_9_missing_class_resamples_are_counted_per_metric():
    data = _fixture(n_lesions=7)
    summary = cluster_bootstrap(data, n_resamples=100, seed=42)
    assert 0 < summary.missing_class_resamples <= 100
    for name in ("macro_auroc", "macro_average_precision"):
        interval = summary.intervals[name]
        assert interval.invalid_resamples == summary.missing_class_resamples
        assert interval.valid_resamples + interval.invalid_resamples == 100
    assert summary.intervals["macro_f1"].valid_resamples == 100
    assert 0 < summary.intervals["melanoma_sensitivity"].invalid_resamples < 100
    assert summary.intervals["accuracy"].valid_resamples == 100
    only_one_class = Predictions(np.zeros((2, 7)), [0, 0], ["i1", "i2"], ["l1", "l1"])
    undefined = cluster_bootstrap(only_one_class, n_resamples=5).intervals["macro_auroc"]
    assert undefined.invalid_resamples == 5
    assert np.isnan([undefined.estimate, undefined.lower, undefined.upper]).all()


@pytest.mark.parametrize("estimate,lower,upper,expected", [
    (0.02, 0.001, 0.05, "better"),
    (-0.02, -0.05, -0.001, "worse"),
    (0.019999, 0.001, 0.05, "marginal"),
    (-0.019999, -0.05, -0.001, "marginal"),
    (0.03, 0.0, 0.05, "indistinguishable"),
    (-0.03, -0.05, 0.0, "indistinguishable"),
    (0.0, 0.0, 0.0, "indistinguishable"),
    (0.01, np.nan, np.nan, "undefined"),
])
def test_t08_10_d33_comparison_boundaries(estimate, lower, upper, expected):
    assert interpret_comparison(ConfidenceInterval(estimate, lower, upper, 10, 0)) == expected


@pytest.mark.parametrize("field", ["image_id", "lesion_id", "y_true"])
def test_paired_rejects_mismatched_identities_and_labels(field):
    first = _fixture()
    replacement = {
        "image_id": first.image_id[::-1],
        "lesion_id": first.lesion_id[::-1],
        "y_true": (first.y_true + 1) % 7,
    }[field]
    fields = {name: getattr(first, name) for name in ("logits", "y_true", "image_id", "lesion_id")}
    with pytest.raises(ValueError, match="aligned"):
        paired_bootstrap(first, Predictions(**(fields | {field: replacement})))


@pytest.mark.parametrize("count", [0, -1, 1.5, True])
def test_bootstrap_rejects_invalid_resample_count(count):
    with pytest.raises(ValueError, match="positive integer"):
        cluster_bootstrap(_fixture(), n_resamples=count)
