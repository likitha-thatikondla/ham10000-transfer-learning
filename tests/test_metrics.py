import numpy as np
import pytest
import torch
from scipy.special import softmax
from sklearn import metrics as sk

from htl.eval.metrics import Predictions, compute_metrics, validation_classification_scores
from htl.utils.constants import CLASS_NAMES


def predictions(labels, logits, *, images=None, lesions=None):
    count = len(labels)
    return Predictions(
        logits, labels,
        images if images is not None else [f"image-{i}" for i in range(count)],
        lesions if lesions is not None else [f"lesion-{i}" for i in range(count)],
    )


@pytest.mark.parametrize("tied", [False, True])
def test_t08_1_metrics_match_sklearn(tied):
    rng = np.random.default_rng(42)
    labels = np.tile(np.arange(7), 12)
    logits = rng.normal(size=(len(labels), 7))
    if tied:
        logits = logits.round()
    result = compute_metrics(predictions(labels, logits))
    probs = softmax(logits, axis=1)
    pred = logits.argmax(axis=1)
    labels_onehot = np.eye(7)[labels]
    assert result.scores == pytest.approx({
        "macro_f1": sk.f1_score(labels, pred, labels=range(7), average="macro", zero_division=0),
        "balanced_accuracy": sk.balanced_accuracy_score(labels, pred),
        "accuracy": sk.accuracy_score(labels, pred),
        "melanoma_sensitivity": sk.recall_score(labels == 4, pred == 4),
        "melanoma_specificity": sk.recall_score(labels != 4, pred != 4),
        "melanoma_precision": sk.precision_score(labels == 4, pred == 4),
        "mcc": sk.matthews_corrcoef(labels, pred),
        "macro_auroc": sk.roc_auc_score(labels, probs, multi_class="ovr", average="macro"),
        "macro_average_precision": sk.average_precision_score(labels_onehot, probs, average="macro"),
        "nll": sk.log_loss(labels, probs, labels=range(7)),
    }, abs=1e-12)
    precision, recall, f1, support = sk.precision_recall_fscore_support(
        labels, pred, labels=range(7), zero_division=0,
    )
    for i, name in enumerate(CLASS_NAMES):
        assert result.per_class[name] == pytest.approx({
            "precision": precision[i], "recall": recall[i], "f1": f1[i], "support": support[i],
        })
    engine_f1, engine_balanced = validation_classification_scores(labels, pred)
    assert engine_f1 == result.scores["macro_f1"]
    assert engine_balanced == result.scores["balanced_accuracy"]
    loss = torch.nn.functional.cross_entropy(torch.tensor(logits), torch.tensor(labels))
    assert loss.item() == pytest.approx(result.scores["nll"], abs=1e-12)


def test_t08_2_perfect_constant_nv_and_absent_classes():
    labels = np.repeat(np.arange(7), [2, 3, 4, 1, 4, 25, 1])
    perfect = compute_metrics(predictions(labels, 1000 * np.eye(7)[labels]))
    for metric, value in perfect.scores.items():
        assert value == (0 if metric == "nll" else 1)
    for result in perfect.per_class.values():
        assert (result["precision"], result["recall"], result["f1"]) == (1, 1, 1)

    constant = compute_metrics(predictions(labels, np.tile(np.eye(7)[5], (len(labels), 1))))
    share = np.mean(labels == 5)
    assert constant.scores["macro_f1"] == pytest.approx((2 * share / (1 + share)) / 7)
    assert constant.per_class["df"]["f1"] == 0
    assert constant.scores["melanoma_precision"] == 0
    missing = compute_metrics(predictions([0, 0], 1000 * np.eye(7)[[0, 0]]))
    assert missing.scores["macro_f1"] == pytest.approx(1 / 7)
    assert missing.scores["balanced_accuracy"] == 1
    assert missing.scores["mcc"] == 0
    assert np.isnan(missing.scores["macro_auroc"])
    assert np.isnan(missing.scores["macro_average_precision"])
    assert np.isnan(missing.scores["melanoma_sensitivity"])
    assert missing.scores["melanoma_specificity"] == 1
    assert np.isnan(compute_metrics(predictions([4], np.eye(7)[[4]])).scores["melanoma_specificity"])


def test_t08_3_melanoma_metrics_from_confusion_counts():
    labels = [4, 4, 4, 0, 1, 2, 6]
    predicted = [4, 4, 0, 4, 1, 2, 6]
    result = compute_metrics(predictions(labels, np.eye(7)[predicted]))
    assert result.scores["melanoma_sensitivity"] == pytest.approx(2 / 3)
    assert result.scores["melanoma_specificity"] == pytest.approx(3 / 4)
    assert result.scores["melanoma_precision"] == pytest.approx(2 / 3)


def test_t08_4_confusion_order_and_zero_support_rows():
    result = compute_metrics(predictions([6, 4, 0, 6], np.eye(7)[[6, 1, 2, 4]]))
    expected = np.zeros((7, 7), dtype=int)
    expected[6, 6] = expected[4, 1] = expected[0, 2] = expected[6, 4] = 1
    np.testing.assert_array_equal(result.confusion_matrix, expected)
    np.testing.assert_array_equal(result.normalized_confusion_matrix.sum(axis=1), [1, 0, 0, 0, 1, 0, 1])
    assert result.normalized_confusion_matrix[6, 4] == 0.5


def test_large_finite_logits_keep_log_loss_without_probability_clipping():
    result = compute_metrics(predictions([4, 0], [[1e4, -1e4, 0, 0, -1e4, 0, 0], np.eye(7)[0] * 1e4]))
    assert result.scores["nll"] == pytest.approx(1e4)


@pytest.mark.parametrize("change,match", [
    ({"logits": np.zeros((0, 7))}, "shape"),
    ({"logits": np.zeros((2, 6))}, "shape"),
    ({"logits": np.full((2, 7), np.inf)}, "finite"),
    ({"logits": np.full((2, 7), np.nan)}, "finite"),
    ({"logits": np.ones((2, 7), dtype=complex)}, "finite"),
    ({"y_true": [0, 7]}, "integer label"),
    ({"y_true": [0, -1]}, "integer label"),
    ({"y_true": [0.0, 1.0]}, "integer label"),
    ({"y_true": [0]}, "integer label"),
    ({"image_id": ["a", "a"]}, "unique"),
    ({"lesion_id": ["", "l2"]}, "nonempty"),
    ({"lesion_id": ["l1"]}, "nonempty"),
    ({"lesion_id": ["l1", "l1"]}, "one true label"),
])
def test_rejects_invalid_logits_label_or_alignment(change, match):
    fields = {"logits": np.zeros((2, 7)), "y_true": [0, 1],
              "image_id": ["a", "b"], "lesion_id": ["l1", "l2"]}
    with pytest.raises(ValueError, match=match):
        Predictions(**(fields | change))
