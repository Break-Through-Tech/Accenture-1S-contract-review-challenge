
import numpy as np


def calculate_pos_weights(y_train, max_weight=100.0):
    """
    Calculate per-category positive weights
    for multi-label classification.
    """
    y = np.asarray(y_train)

    if y.ndim != 2 or y.shape[0] == 0:
        raise ValueError("Expected a non-empty 2D label matrix")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary")

    positive_counts = y.sum(axis=0)
    negative_counts = len(y) - positive_counts

    weights = np.divide(
        negative_counts,
        positive_counts,
        out=np.ones_like(negative_counts, dtype=float),
        where=positive_counts > 0,
    )

    return np.clip(weights, 1.0, max_weight)


def sample_target_negatives(chunks, categories, neg_ratio=3, seed=42):
    """
    Keep all target-positive chunks and downsample
    target-negative chunks to at most neg_ratio:1.

    Apply to training data only.
    """
    import pandas as pd

    if neg_ratio < 0:
        raise ValueError("neg_ratio must be non-negative")

    target_categories = set(categories)

    has_target = chunks["categories"].apply(
        lambda labels: bool(target_categories.intersection(labels))
    )

    positives = chunks.loc[has_target]
    negatives = chunks.loc[~has_target]

    if positives.empty:
        raise ValueError("No target-positive chunks found")

    n_keep = min(
        len(negatives),
        int(neg_ratio * len(positives))
    )

    sampled_negatives = negatives.sample(
        n=n_keep,
        random_state=seed
    )

    return (
        pd.concat([positives, sampled_negatives])
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )
