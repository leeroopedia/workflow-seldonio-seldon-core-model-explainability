#!/usr/bin/env python3
"""
Train explainer models for Seldon Core 2 deployment.

Supports training Anchor Tabular, Anchor Text, and Kernel SHAP
explainers alongside their base classifier models.

Usage:
    python scripts/train_explainer.py --type anchor_tabular --output-dir artifacts/
    python scripts/train_explainer.py --type anchor_text --output-dir artifacts/
    python scripts/train_explainer.py --type kernel_shap --output-dir artifacts/
    python scripts/train_explainer.py --type all --output-dir artifacts/
    python scripts/train_explainer.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.explainers.anchor_tabular import (
    save_anchor_tabular_explainer,
    train_anchor_tabular_explainer,
)
from src.explainers.anchor_text import (
    save_anchor_text_explainer,
    train_anchor_text_explainer,
)
from src.explainers.kernel_shap import (
    save_kernel_shap_explainer,
    train_kernel_shap_explainer,
)
from src.models.income_classifier import (
    fetch_income_data,
    save_classifier,
    train_income_classifier,
)
from src.models.sentiment_classifier import (
    fetch_sentiment_data,
    save_sentiment_classifier,
    train_sentiment_classifier,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

EXPLAINER_TYPES = ["anchor_tabular", "anchor_text", "kernel_shap", "all"]


def train_anchor_tabular(output_dir: Path, n_estimators: int, seed: int) -> None:
    """Train an income classifier and Anchor Tabular explainer."""
    logger.info("Training Anchor Tabular explainer for income classification...")

    X_train, Y_train, X_test, Y_test, feature_names, category_map = fetch_income_data(
        seed=seed
    )
    model_pipeline = train_income_classifier(
        X_train, Y_train, feature_names, category_map, n_estimators=n_estimators
    )

    # Save the base classifier
    save_classifier(model_pipeline, output_dir / "income" / "classifier")

    # Train and save the explainer
    explainer = train_anchor_tabular_explainer(
        predict_fn=model_pipeline.predict,
        X_train=X_train,
        feature_names=feature_names,
        categorical_names=category_map,
        disc_perc=(25, 50, 75),
        seed=seed,
    )
    save_anchor_tabular_explainer(
        explainer, output_dir / "income" / "anchor-explainer" / "data"
    )

    logger.info("Anchor Tabular training complete.")


def train_anchor_text(output_dir: Path) -> None:
    """Train a sentiment classifier and Anchor Text explainer."""
    logger.info("Training Anchor Text explainer for sentiment classification...")

    train_texts, test_texts, train_labels, test_labels = fetch_sentiment_data()
    clf, vectorizer, predict_fn = train_sentiment_classifier(train_texts, train_labels)

    # Save the base classifier
    save_sentiment_classifier(clf, vectorizer, output_dir / "sentiment" / "classifier")

    # Train and save the explainer
    explainer = train_anchor_text_explainer(
        predict_fn=predict_fn,
        spacy_model_name="en_core_web_md",
        sampling_strategy="unknown",
    )
    save_anchor_text_explainer(
        explainer, output_dir / "sentiment" / "anchor-text-explainer" / "data"
    )

    logger.info("Anchor Text training complete.")


def train_kernel_shap(output_dir: Path, n_estimators: int, seed: int) -> None:
    """Train an income classifier and Kernel SHAP explainer."""
    logger.info("Training Kernel SHAP explainer for income classification...")

    X_train, Y_train, X_test, Y_test, feature_names, category_map = fetch_income_data(
        seed=seed
    )
    model_pipeline = train_income_classifier(
        X_train, Y_train, feature_names, category_map, n_estimators=n_estimators
    )

    # Save the base classifier
    save_classifier(model_pipeline, output_dir / "income" / "classifier")

    # Train and save the SHAP explainer
    explainer = train_kernel_shap_explainer(
        predict_fn=model_pipeline.predict_proba,
        X_background=X_train[:100, :],
        feature_names=feature_names,
        categorical_names=category_map,
        link="identity",
        seed=seed,
    )
    save_kernel_shap_explainer(
        explainer, output_dir / "income" / "kernel-shap-explainer" / "data"
    )

    logger.info("Kernel SHAP training complete.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--type",
        type=str,
        required=True,
        choices=EXPLAINER_TYPES,
        help="Type of explainer to train (or 'all' for all types).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory to save trained model and explainer artifacts.",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=50,
        help="Number of trees for the RandomForest classifier (income model).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility.",
    )
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Output directory: %s", output_dir)

    if args.type in ("anchor_tabular", "all"):
        train_anchor_tabular(output_dir, args.n_estimators, args.seed)

    if args.type in ("anchor_text", "all"):
        train_anchor_text(output_dir)

    if args.type in ("kernel_shap", "all"):
        train_kernel_shap(output_dir, args.n_estimators, args.seed)

    logger.info("All requested explainer training completed successfully!")


if __name__ == "__main__":
    main()
