"""Tests for the Seldon Core 2 manifest generator."""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.deployment.manifest_generator import ManifestGenerator


class TestManifestGenerator:
    """Tests for ManifestGenerator methods."""

    def test_base_model_manifest(self):
        manifest = ManifestGenerator.base_model(
            name="test-model",
            storage_uri="gs://bucket/path",
            requirements=["sklearn"],
        )
        assert manifest["kind"] == "Model"
        assert manifest["metadata"]["name"] == "test-model"
        assert manifest["spec"]["storageUri"] == "gs://bucket/path"
        assert manifest["spec"]["requirements"] == ["sklearn"]

    def test_base_model_manifest_no_optional(self):
        manifest = ManifestGenerator.base_model(
            name="test-model",
            storage_uri="gs://bucket/path",
        )
        assert "requirements" not in manifest["spec"]
        assert "memory" not in manifest["spec"]

    def test_explainer_model_with_model_ref(self):
        manifest = ManifestGenerator.explainer_model(
            name="test-explainer",
            storage_uri="gs://bucket/explainer",
            explainer_type="anchor_tabular",
            model_ref="test-model",
        )
        assert manifest["spec"]["explainer"]["type"] == "anchor_tabular"
        assert manifest["spec"]["explainer"]["modelRef"] == "test-model"
        assert "pipelineRef" not in manifest["spec"]["explainer"]

    def test_explainer_model_with_pipeline_ref(self):
        manifest = ManifestGenerator.explainer_model(
            name="test-explainer",
            storage_uri="gs://bucket/explainer",
            explainer_type="anchor_text",
            pipeline_ref="test-pipeline",
        )
        assert manifest["spec"]["explainer"]["pipelineRef"] == "test-pipeline"
        assert "modelRef" not in manifest["spec"]["explainer"]

    def test_explainer_model_both_refs_raises(self):
        with pytest.raises(ValueError, match="Only one"):
            ManifestGenerator.explainer_model(
                name="bad",
                storage_uri="gs://bucket",
                explainer_type="anchor_tabular",
                model_ref="model",
                pipeline_ref="pipeline",
            )

    def test_explainer_model_no_ref_raises(self):
        with pytest.raises(ValueError, match="One of"):
            ManifestGenerator.explainer_model(
                name="bad",
                storage_uri="gs://bucket",
                explainer_type="anchor_tabular",
            )

    def test_explain_pipeline_manifest(self):
        manifest = ManifestGenerator.explain_pipeline(
            name="test-pipeline",
            steps=[
                {"name": "step1"},
                {"name": "step2", "inputs": ["step1"]},
            ],
            output_steps=["step2"],
        )
        assert manifest["kind"] == "Pipeline"
        assert len(manifest["spec"]["steps"]) == 2
        assert manifest["spec"]["output"]["steps"] == ["step2"]

    def test_save_manifest(self, tmp_path):
        manifest = ManifestGenerator.base_model(
            name="test",
            storage_uri="gs://bucket/path",
        )
        output_path = tmp_path / "test.yaml"
        result = ManifestGenerator.save_manifest(manifest, output_path)
        assert result.exists()
        content = result.read_text()
        assert "test" in content
        assert "gs://bucket/path" in content
