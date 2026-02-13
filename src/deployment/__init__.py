"""Seldon Core 2 deployment utilities."""

from src.deployment.manifest_generator import ManifestGenerator
from src.deployment.seldon_client import SeldonClient

__all__ = [
    "ManifestGenerator",
    "SeldonClient",
]
