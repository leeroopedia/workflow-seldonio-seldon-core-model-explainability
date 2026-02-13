"""
Kernel SHAP explainer training.

Creates an Alibi KernelShap explainer that computes Shapley values for
individual predictions. SHAP values indicate each feature's contribution
(positive or negative) to the model output.
"""

import logging
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from alibi.explainers import KernelShap

logger = logging.getLogger(__name__)


def train_kernel_shap_explainer(
    predict_fn: Callable,
    X_background: np.ndarray,
    feature_names: Optional[list] = None,
    categorical_names: Optional[dict] = None,
    link: str = "identity",
    seed: int = 1,
) -> KernelShap:
    """Train a Kernel SHAP explainer.

    Args:
        predict_fn: Model prediction function (typically predict_proba).
        X_background: Background dataset for computing Shapley values.
            A representative subset of training data (100-200 samples typical).
        feature_names: Optional list of feature names.
        categorical_names: Optional mapping of categorical feature indices to names.
        link: Link function for the SHAP model. One of "identity" or "logit".
        seed: Random seed for reproducibility.

    Returns:
        Fitted KernelShap explainer instance.
    """
    kwargs = {}
    if feature_names is not None:
        kwargs["feature_names"] = feature_names
    if categorical_names is not None:
        kwargs["categorical_names"] = categorical_names

    explainer = KernelShap(predict_fn, link, seed=seed, **kwargs)
    explainer.fit(X_background)

    logger.info(
        "Kernel SHAP explainer trained with %d background samples",
        X_background.shape[0],
    )
    return explainer


def save_kernel_shap_explainer(explainer: KernelShap, output_dir: Path) -> Path:
    """Save a Kernel SHAP explainer to disk.

    Args:
        explainer: Fitted KernelShap instance.
        output_dir: Directory to save the explainer artifact.

    Returns:
        Path to the saved explainer directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    explainer.save(output_dir)
    logger.info("Kernel SHAP explainer saved to %s", output_dir)
    return output_dir
