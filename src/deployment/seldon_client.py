"""
Seldon Core 2 CLI client wrapper.

Provides a Python interface for interacting with Seldon Core 2 via
the seldon CLI or direct REST API calls. Handles model loading,
status checking, and inference requests.
"""

import json
import logging
import subprocess
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class SeldonClient:
    """Client for interacting with Seldon Core 2 deployment."""

    def __init__(
        self,
        scheduler_host: str = "0.0.0.0:9004",
        inference_host: str = "0.0.0.0:9000",
    ):
        """Initialize the Seldon client.

        Args:
            scheduler_host: Seldon scheduler endpoint.
            inference_host: Seldon inference endpoint.
        """
        self.scheduler_host = scheduler_host
        self.inference_host = inference_host

    def _run_seldon_cmd(self, args: list) -> str:
        """Execute a seldon CLI command.

        Args:
            args: Command arguments (without the "seldon" prefix).

        Returns:
            Command stdout output.

        Raises:
            RuntimeError: If the command fails.
        """
        cmd = ["seldon"] + args
        logger.debug("Running: %s", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"Seldon CLI command failed: {' '.join(cmd)}\n"
                f"stderr: {result.stderr}"
            )
        return result.stdout

    def load_model(self, manifest_path: str, force: bool = False) -> Dict[str, Any]:
        """Load a model from a YAML manifest.

        Args:
            manifest_path: Path to the model YAML manifest.
            force: Whether to force control plane mode.

        Returns:
            Parsed JSON response from the scheduler.
        """
        args = [
            "model", "load",
            "-f", manifest_path,
            "--scheduler-host", self.scheduler_host,
        ]
        if force:
            args.append("--force")

        output = self._run_seldon_cmd(args)
        logger.info("Model loaded from %s", manifest_path)
        return json.loads(output) if output.strip() else {}

    def model_status(
        self,
        model_name: str,
        wait_condition: Optional[str] = "ModelAvailable",
    ) -> Dict[str, Any]:
        """Check model deployment status.

        Args:
            model_name: Name of the model to check.
            wait_condition: Condition to wait for (e.g., "ModelAvailable").

        Returns:
            Parsed JSON status response.
        """
        args = [
            "model", "status", model_name,
            "--scheduler-host", self.scheduler_host,
        ]
        if wait_condition:
            args.extend(["-w", wait_condition])

        output = self._run_seldon_cmd(args)
        logger.info("Model %s status: ready", model_name)
        return json.loads(output) if output.strip() else {}

    def infer(
        self,
        model_name: str,
        payload: Dict[str, Any],
        inference_mode: str = "rest",
    ) -> Dict[str, Any]:
        """Send an inference request to a model or explainer.

        Args:
            model_name: Target model name.
            payload: V2 inference protocol JSON payload.
            inference_mode: Protocol mode, "rest" or "grpc".

        Returns:
            Parsed V2 inference response.
        """
        args = [
            "model", "infer", model_name,
            json.dumps(payload),
            "--inference-mode", inference_mode,
            "--inference-host", self.inference_host,
        ]

        output = self._run_seldon_cmd(args)
        logger.info("Inference completed for model %s", model_name)
        return json.loads(output)

    def unload_model(self, model_name: str) -> Dict[str, Any]:
        """Unload a model from the server.

        Args:
            model_name: Name of the model to unload.

        Returns:
            Parsed JSON response.
        """
        args = [
            "model", "unload", model_name,
            "--scheduler-host", self.scheduler_host,
        ]

        output = self._run_seldon_cmd(args)
        logger.info("Model %s unloaded", model_name)
        return json.loads(output) if output.strip() else {}

    def load_pipeline(self, manifest_path: str) -> Dict[str, Any]:
        """Load a pipeline from a YAML manifest.

        Args:
            manifest_path: Path to the pipeline YAML manifest.

        Returns:
            Parsed JSON response.
        """
        args = [
            "pipeline", "load",
            "-f", manifest_path,
            "--scheduler-host", self.scheduler_host,
        ]

        output = self._run_seldon_cmd(args)
        logger.info("Pipeline loaded from %s", manifest_path)
        return json.loads(output) if output.strip() else {}

    def pipeline_status(
        self,
        pipeline_name: str,
        wait_condition: str = "PipelineReady",
    ) -> Dict[str, Any]:
        """Check pipeline deployment status.

        Args:
            pipeline_name: Name of the pipeline to check.
            wait_condition: Condition to wait for.

        Returns:
            Parsed JSON status response.
        """
        args = [
            "pipeline", "status", pipeline_name,
            "--scheduler-host", self.scheduler_host,
            "-w", wait_condition,
        ]

        output = self._run_seldon_cmd(args)
        logger.info("Pipeline %s status: ready", pipeline_name)
        return json.loads(output) if output.strip() else {}

    @staticmethod
    def build_v2_payload(
        input_name: str,
        data: list,
        shape: list,
        datatype: str = "FP32",
        parameters: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Build a V2 inference protocol payload.

        Args:
            input_name: Name of the input tensor.
            data: Input data as a list.
            shape: Shape of the input tensor.
            datatype: Data type (e.g., "FP32", "BYTES", "INT64").
            parameters: Optional parameters dict (e.g., {"content_type": "str"}).

        Returns:
            V2 inference protocol compliant payload.
        """
        input_spec = {
            "name": input_name,
            "shape": shape,
            "datatype": datatype,
            "data": data,
        }
        if parameters:
            input_spec["parameters"] = parameters

        return {"inputs": [input_spec]}
