"""Typed, validated project configuration (Pydantic + YAML)."""

from vitgp.config.loader import (
    DEFAULT_CONFIG_RELPATH,
    ResolvedPaths,
    config_hash,
    find_project_root,
    load_config,
    load_config_mapping,
    resolve_paths,
)
from vitgp.config.schema import CONFIG_SCHEMA_VERSION, HASH_EXCLUDED_SECTIONS, ProjectConfig

__all__ = [
    "CONFIG_SCHEMA_VERSION",
    "DEFAULT_CONFIG_RELPATH",
    "HASH_EXCLUDED_SECTIONS",
    "ProjectConfig",
    "ResolvedPaths",
    "config_hash",
    "find_project_root",
    "load_config",
    "load_config_mapping",
    "resolve_paths",
]
