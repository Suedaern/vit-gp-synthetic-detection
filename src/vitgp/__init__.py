"""vitgp: evolutionary symbolic classification of ViT embeddings (research package).

PHASE 1 provides infrastructure only: configuration, reproducibility utilities,
environment reporting, run tracking, a CLI and gplearn introspection helpers.
Dataset handling, feature extraction and experiments arrive in later phases.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("vitgp")
except PackageNotFoundError:  # pragma: no cover - only when running from an uninstalled tree
    __version__ = "0+unknown"

__all__ = ["__version__"]
