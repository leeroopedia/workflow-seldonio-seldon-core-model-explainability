"""
Anchor Text explainer training.

Creates an Alibi AnchorText explainer for text classification models.
The explainer identifies anchor words in the input text that are
sufficient to guarantee the prediction regardless of other words.
"""

import logging
from pathlib import Path
from typing import Callable

import spacy
from alibi.explainers import AnchorText
from alibi.utils import spacy_model

logger = logging.getLogger(__name__)


def train_anchor_text_explainer(
    predict_fn: Callable,
    spacy_model_name: str = "en_core_web_md",
    sampling_strategy: str = "unknown",
) -> AnchorText:
    """Train an Anchor Text explainer.

    The Anchor Text explainer does not require a fit step. It creates
    perturbations at inference time using the specified NLP model.

    Args:
        predict_fn: Model prediction function accepting a list of text strings.
        spacy_model_name: Name of the spacy model for perturbation generation.
        sampling_strategy: Strategy for generating perturbed text samples.
            One of "unknown", "similarity", or "language_model".

    Returns:
        Configured AnchorText explainer instance.
    """
    spacy_model(model=spacy_model_name)
    nlp = spacy.load(spacy_model_name)

    explainer = AnchorText(
        predictor=predict_fn,
        sampling_strategy=sampling_strategy,
        nlp=nlp,
    )

    logger.info(
        "Anchor Text explainer configured with spacy_model=%s, strategy=%s",
        spacy_model_name, sampling_strategy,
    )
    return explainer


def save_anchor_text_explainer(explainer: AnchorText, output_dir: Path) -> Path:
    """Save an Anchor Text explainer to disk.

    Args:
        explainer: Configured AnchorText instance.
        output_dir: Directory to save the explainer artifact.

    Returns:
        Path to the saved explainer directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    explainer.save(output_dir)
    logger.info("Anchor Text explainer saved to %s", output_dir)
    return output_dir
