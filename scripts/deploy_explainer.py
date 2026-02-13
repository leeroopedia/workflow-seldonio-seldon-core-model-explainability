#!/usr/bin/env python3
"""
Deploy models and explainers to Seldon Core 2.

Automates the full deployment workflow: deploy the base model, deploy the
explainer model, verify readiness, and run a test explanation request.

Usage:
    python scripts/deploy_explainer.py --example income
    python scripts/deploy_explainer.py --example sentiment
    python scripts/deploy_explainer.py --base-model config/models/income.yaml \\
        --explainer config/explainers/income-explainer.yaml
    python scripts/deploy_explainer.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.deployment.seldon_client import SeldonClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Pre-configured examples with test payloads
EXAMPLES = {
    "income": {
        "base_model": "config/models/income.yaml",
        "explainer": "config/explainers/income-explainer.yaml",
        "base_model_name": "income",
        "explainer_name": "income-explainer",
        "test_payload": {
            "inputs": [{
                "name": "predict",
                "shape": [1, 12],
                "datatype": "FP32",
                "data": [[47, 4, 1, 1, 1, 3, 4, 1, 0, 0, 40, 9]],
            }]
        },
    },
    "sentiment": {
        "base_model": "config/models/moviesentiment.yaml",
        "explainer": "config/explainers/moviesentiment-explainer.yaml",
        "base_model_name": "sentiment",
        "explainer_name": "sentiment-explainer",
        "test_payload": {
            "parameters": {"content_type": "str"},
            "inputs": [{
                "name": "predict",
                "shape": [1],
                "datatype": "BYTES",
                "data": ["This movie was absolutely fantastic and thrilling"],
            }],
        },
    },
}


def deploy_and_explain(
    client: SeldonClient,
    base_model_path: str,
    explainer_path: str,
    base_model_name: str,
    explainer_name: str,
    test_payload: dict,
) -> None:
    """Execute the full deployment and explanation workflow.

    Args:
        client: Configured SeldonClient instance.
        base_model_path: Path to the base model YAML manifest.
        explainer_path: Path to the explainer YAML manifest.
        base_model_name: Name of the base model resource.
        explainer_name: Name of the explainer model resource.
        test_payload: V2 inference payload for testing.
    """
    # Step 1: Deploy base model
    logger.info("Step 1: Deploying base model '%s'...", base_model_name)
    client.load_model(base_model_path)
    client.model_status(base_model_name, wait_condition="ModelAvailable")
    logger.info("Base model '%s' is available.", base_model_name)

    # Step 2: Test base model prediction
    logger.info("Step 2: Testing base model prediction...")
    prediction = client.infer(base_model_name, test_payload)
    logger.info(
        "Base model prediction: %s",
        json.dumps(prediction, indent=2),
    )

    # Step 3: Deploy explainer model
    logger.info("Step 3: Deploying explainer '%s'...", explainer_name)
    client.load_model(explainer_path)
    client.model_status(explainer_name, wait_condition="ModelAvailable")
    logger.info("Explainer '%s' is available.", explainer_name)

    # Step 4: Generate explanation
    logger.info("Step 4: Generating explanation...")
    explanation = client.infer(explainer_name, test_payload)
    logger.info(
        "Explanation result: %s",
        json.dumps(explanation, indent=2),
    )

    logger.info("Deployment and explanation workflow completed successfully!")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--example",
        type=str,
        choices=list(EXAMPLES.keys()),
        help="Run a pre-configured example (income or sentiment).",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        help="Path to the base model YAML manifest.",
    )
    parser.add_argument(
        "--explainer",
        type=str,
        help="Path to the explainer YAML manifest.",
    )
    parser.add_argument(
        "--base-model-name",
        type=str,
        help="Name of the base model (for status checks).",
    )
    parser.add_argument(
        "--explainer-name",
        type=str,
        help="Name of the explainer model (for status checks and inference).",
    )
    parser.add_argument(
        "--scheduler-host",
        type=str,
        default="0.0.0.0:9004",
        help="Seldon scheduler endpoint.",
    )
    parser.add_argument(
        "--inference-host",
        type=str,
        default="0.0.0.0:9000",
        help="Seldon inference endpoint.",
    )
    args = parser.parse_args()

    client = SeldonClient(
        scheduler_host=args.scheduler_host,
        inference_host=args.inference_host,
    )

    if args.example:
        example = EXAMPLES[args.example]
        deploy_and_explain(
            client=client,
            base_model_path=example["base_model"],
            explainer_path=example["explainer"],
            base_model_name=example["base_model_name"],
            explainer_name=example["explainer_name"],
            test_payload=example["test_payload"],
        )
    elif args.base_model and args.explainer:
        if not args.base_model_name or not args.explainer_name:
            parser.error(
                "--base-model-name and --explainer-name are required "
                "when using --base-model and --explainer"
            )
        # Build a basic test payload for custom deployment
        test_payload = SeldonClient.build_v2_payload(
            input_name="predict",
            data=[[0.0] * 12],
            shape=[1, 12],
            datatype="FP32",
        )
        deploy_and_explain(
            client=client,
            base_model_path=args.base_model,
            explainer_path=args.explainer,
            base_model_name=args.base_model_name,
            explainer_name=args.explainer_name,
            test_payload=test_payload,
        )
    else:
        parser.error("Either --example or --base-model + --explainer is required")


if __name__ == "__main__":
    main()
