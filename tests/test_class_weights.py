
import numpy as np
from src.class_weights import calculate_pos_weights


def test_class_weights():
    labels = np.array([
        [1, 0],
        [0, 1],
        [0, 0],
        [0, 0],
    ])

    weights = calculate_pos_weights(labels)

    assert np.allclose(weights, [3.0, 3.0])


def test_zero_positive_label():
    labels = np.array([
        [1, 0],
        [0, 0],
        [0, 0],
    ])

    weights = calculate_pos_weights(labels)

    assert np.allclose(weights, [2.0, 1.0])


import pandas as pd
from src.class_weights import sample_target_negatives

def test_negative_sampling():
    chunks = pd.DataFrame({
        "id": list(range(12)),
        "categories": [
            ["governing law"],
            ["non-compete"]
        ] + [[] for _ in range(10)]
    })

    sampled = sample_target_negatives(
        chunks,
        categories=["governing law", "non-compete"],
        neg_ratio=3
    )

    assert len(sampled) == 8
    assert {0, 1}.issubset(set(sampled["id"]))

    positives = sampled["categories"].apply(bool).sum()
    negatives = len(sampled) - positives

    assert positives == 2
    assert negatives == 6


def test_sampling_reproducibility():
    chunks = pd.DataFrame({
        "categories": [["governing law"]] + [[]] * 10
    })

    first = sample_target_negatives(
        chunks, ["governing law"], seed=42
    )

    second = sample_target_negatives(
        chunks, ["governing law"], seed=42
    )

    pd.testing.assert_frame_equal(first, second)


def test_non_target_categories():
    chunks = pd.DataFrame({
        "categories": [
            ["governing law"],
            ["other clause"],
            ["None"]
        ]
    })

    sampled = sample_target_negatives(
        chunks, ["governing law"], neg_ratio=1
    )

    assert len(sampled) == 2
    assert ["governing law"] in sampled["categories"].tolist()


def test_weight_clipping():
    labels = np.zeros((201, 1))
    labels[0, 0] = 1

    weights = calculate_pos_weights(labels)

    assert np.allclose(weights, [100.0])
