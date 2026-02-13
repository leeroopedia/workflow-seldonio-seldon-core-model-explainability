"""Tests for the Seldon Core 2 client wrapper."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.deployment.seldon_client import SeldonClient


class TestSeldonClient:
    """Tests for SeldonClient utility methods."""

    def test_build_v2_payload_basic(self):
        payload = SeldonClient.build_v2_payload(
            input_name="predict",
            data=[[1.0, 2.0, 3.0]],
            shape=[1, 3],
            datatype="FP32",
        )
        assert "inputs" in payload
        assert len(payload["inputs"]) == 1
        assert payload["inputs"][0]["name"] == "predict"
        assert payload["inputs"][0]["shape"] == [1, 3]
        assert payload["inputs"][0]["datatype"] == "FP32"
        assert payload["inputs"][0]["data"] == [[1.0, 2.0, 3.0]]

    def test_build_v2_payload_with_parameters(self):
        payload = SeldonClient.build_v2_payload(
            input_name="text",
            data=["hello world"],
            shape=[1],
            datatype="BYTES",
            parameters={"content_type": "str"},
        )
        assert payload["inputs"][0]["parameters"]["content_type"] == "str"
        assert payload["inputs"][0]["datatype"] == "BYTES"

    def test_build_v2_payload_no_parameters(self):
        payload = SeldonClient.build_v2_payload(
            input_name="predict",
            data=[[1.0]],
            shape=[1, 1],
        )
        assert "parameters" not in payload["inputs"][0]

    def test_client_initialization(self):
        client = SeldonClient(
            scheduler_host="localhost:9004",
            inference_host="localhost:9000",
        )
        assert client.scheduler_host == "localhost:9004"
        assert client.inference_host == "localhost:9000"

    def test_client_default_hosts(self):
        client = SeldonClient()
        assert client.scheduler_host == "0.0.0.0:9004"
        assert client.inference_host == "0.0.0.0:9000"
