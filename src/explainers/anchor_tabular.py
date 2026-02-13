"""
Anchor Tabular explainer training.

Creates an Alibi AnchorTabular explainer for tabular classification models.
The explainer identifies "anchor" feature conditions that are sufficient
to guarantee a prediction with high precision.
"""

import logging
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
from alibi.explainers import AnchorTabular

logger = logging.getLogger(__name__)


def train_anchor_tabular_explainer(
    predict_fn: Callable,
    X_train: np.ndarray,
    feature_names: list,
    categorical_names: Optional[dict] = None,
    disc_perc: Tuple[int, ...] = (25, 50, 75),
    seed: int = 1,
) -> AnchorTabular:
    """Train an Anchor Tabular explainer.

    Args:
        predict_fn: Model prediction function accepting numpy arrays.
        X_train: Training data for building the perturbation distribution.
        feature_names: List of feature names.
        categorical_names: Mapping of categorical feature indices to value names.
        disc_perc: Percentiles for discretizing ordinal features.
        seed: Random seed for reproducibility.

    Returns:
        Fitted AnchorTabular explainer instance.
    """
    if categorical_names is None:
        categorical_names = {}

    explainer = AnchorTabular(
        predict_fn,
        feature_names,
        categorical_names=categorical_names,
        seed=seed,
    )
    explainer.fit(X_train, disc_perc=disc_perc)

    logger.info(
        "Anchor Tabular explainer trained on %d samples with %d features",
        X_train.shape[0], len(feature_names),
    )
    return explainer


def save_anchor_tabular_explainer(explainer: AnchorTabular, output_dir: Path) -> Path:
    """Save an Anchor Tabular explainer to disk.

    Args:
        explainer: Fitted AnchorTabular instance.
        output_dir: Directory to save the explainer artifact.

    Returns:
        Path to the saved explainer directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    explainer.save(output_dir)
    logger.info("Anchor Tabular explainer saved to %s", output_dir)
    return output_dir
