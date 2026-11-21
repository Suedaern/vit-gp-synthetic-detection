"""Loading, validation, hashing and path resolution for :class:`ProjectConfig`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from vitgp.config.schema import HASH_EXCLUDED_SECTIONS, ProjectConfig
from vitgp.errors import ConfigError
from vitgp.utils.hashing import sha256_json

DEFAULT_CONFIG_RELPATH = Path("configs") / "default.yaml"
CONFIG_HASH_VERSION = 1


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """``yaml.SafeLoader`` that rejects duplicate mapping keys.

    Plain ``safe_load`` silently keeps the last duplicate, which would hide
    configuration mistakes.
    """


def _construct_mapping_unique(loader: _UniqueKeySafeLoader, node: yaml.MappingNode) -> dict:
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        if key in mapping:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=True)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping_unique
)


def _format_validation_error(source: str, error: ValidationError) -> str:
    lines = [f"Invalid configuration in {source}: {error.error_count()} problem(s)"]
    for item in error.errors(include_url=False):
        location = ".".join(str(part) for part in item["loc"]) or "<root>"
        message = item["msg"]
        if item["type"] == "extra_forbidden":
            message = "unknown field (not part of the schema; check for typos)"
        elif item["type"] == "missing":
            message = "required field is missing"
        lines.append(f"  - {location}: {message}")
    return "\n".join(lines)


def load_config_mapping(data: Any, *, source: str = "<mapping>") -> ProjectConfig:
    """Validate an already-parsed mapping against the schema."""
    if data is None:
        raise ConfigError(f"Configuration {source} is empty")
    if not isinstance(data, Mapping):
        raise ConfigError(
            f"Configuration {source} must be a mapping at the top level, got {type(data).__name__}"
        )
    try:
        return ProjectConfig.model_validate(dict(data))
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(source, exc)) from exc


def load_config(path: str | Path) -> ProjectConfig:
    """Load and validate a YAML configuration file using safe YAML parsing.

    Raises:
        ConfigError: if the file is missing, unreadable, malformed or invalid.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ConfigError(f"Configuration file not found: {path}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Cannot read configuration file {path}: {exc}") from exc
    try:
        data = yaml.load(text, Loader=_UniqueKeySafeLoader)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Malformed YAML in {path}:\n{exc}") from exc
    return load_config_mapping(data, source=str(path))


def config_hash(config: ProjectConfig) -> str:
    """Deterministic SHA-256 of the configuration's result-relevant content.

    The hash covers the JSON-mode dump of every section except those in
    :data:`HASH_EXCLUDED_SECTIONS`. Paths are already normalised project-relative
    POSIX strings, so the hash is identical across operating systems and checkout
    locations. A hash-format version is included so the scheme can evolve.
    """
    payload = config.model_dump(mode="json", exclude=set(HASH_EXCLUDED_SECTIONS))
    return sha256_json({"config_hash_version": CONFIG_HASH_VERSION, "config": payload})


@dataclass(frozen=True)
class ResolvedPaths:
    """Absolute runtime paths (never hashed, machine-specific)."""

    project_root: Path
    data_dir: Path
    artifacts_dir: Path
    runs_dir: Path


def resolve_paths(config: ProjectConfig, project_root: str | Path) -> ResolvedPaths:
    """Resolve the configuration's project-relative paths against ``project_root``."""
    root = Path(project_root).resolve()
    return ResolvedPaths(
        project_root=root,
        data_dir=root / config.paths.data_dir,
        artifacts_dir=root / config.paths.artifacts_dir,
        runs_dir=root / config.paths.runs_dir,
    )


def find_project_root(start: str | Path | None = None) -> Path | None:
    """Find the nearest ancestor containing ``pyproject.toml`` and ``configs/default.yaml``."""
    current = Path(start if start is not None else Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file() and (
            candidate / DEFAULT_CONFIG_RELPATH
        ).is_file():
            return candidate
    return None
