
import numpy as np
import pandas as pd
import pytest

from htl.data.class_weights import calculate_class_weights
from htl.utils.constants import CLASS_NAMES


@pytest.fixture
def sample_manifest():
    rows = []

    counts = {
        "akiec": 10,
        "bcc": 20,
        "bkl": 30,
        "df": 5,
        "mel": 25,
        "nv": 100,
        "vasc": 10,
    }

    for dx, count in counts.items():
        for _ in range(count):
            rows.append({"dx": dx, "split": "train"})

    rows.extend([
        {"dx": "nv", "split": "validation"},
        {"dx": "df", "split": "test"},
    ])

    return pd.DataFrame(rows)


def test_weights_use_training_split_only(sample_manifest):
    original = calculate_class_weights(sample_manifest)

    modified = sample_manifest.copy()
    modified.loc[
        modified["split"] == "validation", "dx"
    ] = "akiec"
    modified.loc[
        modified["split"] == "test", "dx"
    ] = "akiec"

    changed = calculate_class_weights(modified)

    assert (
        original["normalized_weights"]
        == changed["normalized_weights"]
    )


def test_normalization_equals_one(sample_manifest):
    result = calculate_class_weights(sample_manifest)

    assert abs(
        result["normalization"]["expected_weight"] - 1.0
    ) < 1e-6


def test_rarer_classes_receive_larger_weights(sample_manifest):
    result = calculate_class_weights(sample_manifest)

    weights = result["normalized_weights"]
    counts = result["class_counts"]

    for first in CLASS_NAMES:
        for second in CLASS_NAMES:
            if counts[first] < counts[second]:
                assert weights[first] > weights[second]


def test_exponent_zero_produces_equal_weights(sample_manifest):
    result = calculate_class_weights(
        sample_manifest,
        exponent=0.0,
    )

    weights = list(result["weights_list"])

    assert np.allclose(weights, np.ones(len(weights)))


def test_exponent_one_produces_inverse_frequency(sample_manifest):
    result = calculate_class_weights(
        sample_manifest,
        exponent=1.0,
    )

    weights = result["normalized_weights"]
    counts = result["class_counts"]

    for class_name in CLASS_NAMES:
        expected = (
            1.0 / counts[class_name]
        )

        ratios = [
            weights[name] * counts[name]
            for name in CLASS_NAMES
        ]

        assert ratios[0] == pytest.approx(
            ratios[CLASS_NAMES.index(class_name)]
        )


def test_exponent_half_produces_inverse_sqrt(sample_manifest):
    result = calculate_class_weights(
        sample_manifest,
        exponent=0.5,
    )

    weights = result["normalized_weights"]
    counts = result["class_counts"]

    for first in CLASS_NAMES:
        for second in CLASS_NAMES:
            expected_ratio = np.sqrt(
                counts[second] / counts[first]
            )

            actual_ratio = (
                weights[first] / weights[second]
            )

            assert actual_ratio == pytest.approx(
                expected_ratio
            )


def test_invalid_exponent_raises_error(sample_manifest):
    with pytest.raises(ValueError):
        calculate_class_weights(
            sample_manifest,
            exponent=1.5,
        )
