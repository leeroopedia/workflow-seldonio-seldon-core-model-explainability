#!/usr/bin/env python3
"""
Generate Seldon Core 2 Kubernetes manifests for explainability deployments.

Creates YAML manifests for base models, explainer models, and optional
explainability pipelines.

Usage:
    python scripts/generate_manifests.py --preset income --output-dir manifests/
    python scripts/generate_manifests.py --preset sentiment --output-dir manifests/
    python scripts/generate_manifests.py --preset pipeline --output-dir manifests/
    python scripts/generate_manifests.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.deployment.manifest_generator import ManifestGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def generate_income_manifests(output_dir: Path) -> None:
    """Generate manifests for the income classification explainability setup."""
    gen = ManifestGenerator()

    # Base income classifier
    base = gen.base_model(
        name="income",
        storage_uri="gs://seldon-models/scv2/samples/mlserver_1.6.0/income-sklearn/classifier",
        requirements=["sklearn"],
    )
    gen.save_manifest(base, output_dir / "income.yaml")

    # Anchor Tabular explainer
    explainer = gen.explainer_model(
        name="income-explainer",
        storage_uri="gs://seldon-models/scv2/samples/mlserver_1.6.0/income-sklearn/anchor-explainer",
        explainer_type="anchor_tabular",
        model_ref="income",
    )
    gen.save_manifest(explainer, output_dir / "income-explainer.yaml")

    logger.info("Income manifests generated in %s", output_dir)


def generate_sentiment_manifests(output_dir: Path) -> None:
    """Generate manifests for the sentiment classification explainability setup."""
    gen = ManifestGenerator()

    # Base sentiment classifier
    base = gen.base_model(
        name="sentiment",
        storage_uri="gs://seldon-models/scv2/samples/mlserver_1.6.0/moviesentiment-sklearn",
        requirements=["sklearn"],
    )
    gen.save_manifest(base, output_dir / "moviesentiment.yaml")

    # Anchor Text explainer
    explainer = gen.explainer_model(
        name="sentiment-explainer",
        storage_uri="gs://seldon-models/scv2/samples/mlserver_1.6.0/moviesentiment-sklearn-explainer",
        explainer_type="anchor_text",
        model_ref="sentiment",
    )
    gen.save_manifest(explainer, output_dir / "moviesentiment-explainer.yaml")

    logger.info("Sentiment manifests generated in %s", output_dir)


def generate_pipeline_manifests(output_dir: Path) -> None:
    """Generate manifests for the pipeline-integrated explainability setup."""
    gen = ManifestGenerator()

    # Sentiment explain pipeline
    pipeline = gen.explain_pipeline(
        name="sentiment-explain",
        steps=[
            {
                "name": "sentiment",
                "tensorMap": {
                    "sentiment-explain.inputs.predict": "array_inputs",
                },
            },
            {
                "name": "sentiment-output-transform",
                "inputs": ["sentiment"],
            },
        ],
        output_steps=["sentiment-output-transform"],
    )
    gen.save_manifest(pipeline, output_dir / "sentiment-explain-pipeline.yaml")

    # Pipeline-referenced explainer
    explainer = gen.explainer_model(
        name="sentiment-explainer",
        storage_uri="gs://seldon-models/scv2/examples/huggingface/speech-sentiment/explainer",
        explainer_type="anchor_text",
        pipeline_ref="sentiment-explain",
    )
    gen.save_manifest(explainer, output_dir / "hf-sentiment-explainer.yaml")

    logger.info("Pipeline manifests generated in %s", output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--preset",
        type=str,
        required=True,
        choices=["income", "sentiment", "pipeline", "all"],
        help="Which manifest preset to generate.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("manifests"),
        help="Directory to write generated manifests.",
    )
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.preset in ("income", "all"):
        generate_income_manifests(output_dir)

    if args.preset in ("sentiment", "all"):
        generate_sentiment_manifests(output_dir)

    if args.preset in ("pipeline", "all"):
        generate_pipeline_manifests(output_dir)

    logger.info("Manifest generation complete. Output: %s", output_dir)


if __name__ == "__main__":
    main()
