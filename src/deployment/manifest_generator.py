"""
Kubernetes manifest generator for Seldon Core 2 Model and Pipeline resources.

Generates the YAML manifests needed to deploy base models, explainers,
and explainability pipelines on Seldon Core 2.
"""

import logging
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

SELDON_API_VERSION = "mlops.seldon.io/v1alpha1"


class ManifestGenerator:
    """Generates Seldon Core 2 Kubernetes manifests for explainability deployments."""

    @staticmethod
    def base_model(
        name: str,
        storage_uri: str,
        requirements: Optional[list] = None,
        memory: Optional[str] = None,
    ) -> dict:
        """Generate a Seldon Model manifest for a base classifier.

        Args:
            name: Model name (used as Kubernetes resource name).
            storage_uri: Remote URI to the model artifact (e.g., gs://bucket/path).
            requirements: Runtime requirements (e.g., ["sklearn"]).
            memory: Optional memory allocation (e.g., "100Ki").

        Returns:
            Dictionary representing the Kubernetes Model manifest.
        """
        manifest = {
            "apiVersion": SELDON_API_VERSION,
            "kind": "Model",
            "metadata": {"name": name},
            "spec": {
                "storageUri": storage_uri,
            },
        }
        if requirements:
            manifest["spec"]["requirements"] = requirements
        if memory:
            manifest["spec"]["memory"] = memory

        logger.info("Generated base model manifest: %s", name)
        return manifest

    @staticmethod
    def explainer_model(
        name: str,
        storage_uri: str,
        explainer_type: str,
        model_ref: Optional[str] = None,
        pipeline_ref: Optional[str] = None,
    ) -> dict:
        """Generate a Seldon Model manifest with an explainer section.

        The explainer model references a base model (via modelRef) or a
        pipeline (via pipelineRef) for black-box explanation generation.

        Args:
            name: Explainer model name.
            storage_uri: Remote URI to the explainer artifact.
            explainer_type: Alibi explainer type (e.g., "anchor_tabular",
                "anchor_text", "kernel_shap").
            model_ref: Name of the base model to explain (mutually exclusive
                with pipeline_ref).
            pipeline_ref: Name of the pipeline to explain (mutually exclusive
                with model_ref).

        Returns:
            Dictionary representing the Kubernetes Model manifest with
            explainer configuration.

        Raises:
            ValueError: If neither model_ref nor pipeline_ref is provided,
                or if both are provided.
        """
        if model_ref and pipeline_ref:
            raise ValueError("Only one of model_ref or pipeline_ref is allowed")
        if not model_ref and not pipeline_ref:
            raise ValueError("One of model_ref or pipeline_ref is required")

        explainer_spec = {"type": explainer_type}
        if model_ref:
            explainer_spec["modelRef"] = model_ref
        if pipeline_ref:
            explainer_spec["pipelineRef"] = pipeline_ref

        manifest = {
            "apiVersion": SELDON_API_VERSION,
            "kind": "Model",
            "metadata": {"name": name},
            "spec": {
                "storageUri": storage_uri,
                "explainer": explainer_spec,
            },
        }

        logger.info(
            "Generated explainer manifest: %s (type=%s, ref=%s)",
            name, explainer_type, model_ref or pipeline_ref,
        )
        return manifest

    @staticmethod
    def explain_pipeline(
        name: str,
        steps: list,
        output_steps: list,
    ) -> dict:
        """Generate a Seldon Pipeline manifest for explainability integration.

        Args:
            name: Pipeline name.
            steps: List of pipeline step definitions, each a dict with
                "name" and optional "inputs", "tensorMap" fields.
            output_steps: List of step names whose outputs form the
                pipeline output.

        Returns:
            Dictionary representing the Kubernetes Pipeline manifest.
        """
        manifest = {
            "apiVersion": SELDON_API_VERSION,
            "kind": "Pipeline",
            "metadata": {"name": name},
            "spec": {
                "steps": steps,
                "output": {"steps": output_steps},
            },
        }

        logger.info("Generated pipeline manifest: %s with %d steps", name, len(steps))
        return manifest

    @staticmethod
    def save_manifest(manifest: dict, output_path: Path) -> Path:
        """Save a manifest dictionary to a YAML file.

        Args:
            manifest: Kubernetes resource manifest dictionary.
            output_path: File path to write the YAML.

        Returns:
            Path to the saved file.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            yaml.dump(manifest, f, default_flow_style=False, sort_keys=False)
        logger.info("Manifest saved to %s", output_path)
        return output_path
