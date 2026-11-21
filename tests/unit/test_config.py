"""Configuration loading, validation, hashing and path handling."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from vitgp.config import (
    HASH_EXCLUDED_SECTIONS,
    config_hash,
    find_project_root,
    load_config,
    load_config_mapping,
    resolve_paths,
)
from vitgp.errors import ConfigError

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"

# Hash of configs/default.yaml under config_hash_version=1. If this changes,
# the change to the default configuration or hashing scheme must be deliberate.
# schema v3 (PHASE 3: features section, cv.group_seed_name)
EXPECTED_DEFAULT_HASH = "b04e717545e6b6b8b99924954a11ebdfe7a6536f293db3d7bb0e59815cca6ddf"


def test_committed_default_config_is_valid() -> None:
    config = load_config(DEFAULT_CONFIG)
    assert config.schema_version == 3
    assert config.resources.n_jobs == 1
    assert config.resources.blas_threads == 1
    assert config.resources.device == "cpu"


def test_default_config_hash_is_pinned() -> None:
    assert config_hash(load_config(DEFAULT_CONFIG)) == EXPECTED_DEFAULT_HASH


def test_valid_mapping_roundtrip(valid_config_dict, write_yaml) -> None:
    config = load_config(write_yaml(valid_config_dict))
    assert config.model_dump(mode="json") == valid_config_dict


@pytest.mark.parametrize(
    ("section", "field"),
    [("paths", "runs_dir"), ("seeds", "master_seed"), ("resources", "device"), (None, "logging")],
)
def test_missing_required_field(valid_config_dict, write_yaml, section, field) -> None:
    if section is None:
        del valid_config_dict[field]
        expected = field
    else:
        del valid_config_dict[section][field]
        expected = f"{section}.{field}"
    with pytest.raises(ConfigError, match=rf"{expected}: required field is missing"):
        load_config(write_yaml(valid_config_dict))


@pytest.mark.parametrize(
    ("section", "field", "value", "fragment"),
    [
        ("resources", "n_jobs", 0, "greater than or equal to 1"),
        ("resources", "n_jobs", -1, "greater than or equal to 1"),
        ("resources", "n_jobs", "1", "valid integer"),
        ("resources", "n_jobs", 1.0, "valid integer"),
        ("resources", "blas_threads", 1000, "less than or equal to 64"),
        ("resources", "device", "auto", "'cpu' or 'cuda'"),
        ("resources", "memory_guard_gb", -0.5, "greater than or equal to 0"),
        ("seeds", "master_seed", -1, "greater than or equal to 0"),
        ("seeds", "master_seed", 2**32, "less than or equal to"),
        ("seeds", "master_seed", True, "valid integer"),
        ("logging", "level", "VERBOSE", "DEBUG"),
        ("logging", "json_logs", "yes", "valid boolean"),
    ],
)
def test_invalid_values(valid_config_dict, write_yaml, section, field, value, fragment) -> None:
    valid_config_dict[section][field] = value
    with pytest.raises(ConfigError) as info:
        load_config(write_yaml(valid_config_dict))
    assert f"{section}.{field}" in str(info.value)
    assert fragment in str(info.value)


def test_schema_version_must_match(valid_config_dict, write_yaml) -> None:
    valid_config_dict["schema_version"] = 1  # outdated schema
    with pytest.raises(ConfigError, match="schema_version"):
        load_config(write_yaml(valid_config_dict))


@pytest.mark.parametrize("location", ["top", "nested"])
def test_unknown_fields_rejected(valid_config_dict, write_yaml, location) -> None:
    if location == "top":
        valid_config_dict["extra_section"] = {"a": 1}
        expected = "extra_section"
    else:
        valid_config_dict["resources"]["n_job"] = 2  # typo
        expected = "resources.n_job"
    with pytest.raises(ConfigError, match=rf"{expected}: unknown field"):
        load_config(write_yaml(valid_config_dict))


@pytest.mark.parametrize(
    "text",
    [
        "schema_version: 1\npaths: [unclosed\n",
        "schema_version: 1\n  bad_indent: 2\n",
        "key: 'unterminated\n",
    ],
)
def test_malformed_yaml(write_yaml, text) -> None:
    with pytest.raises(ConfigError, match="Malformed YAML"):
        load_config(write_yaml(text))


def test_duplicate_keys_rejected(write_yaml) -> None:
    text = DEFAULT_CONFIG.read_text(encoding="utf-8") + "\nschema_version: 1\n"
    with pytest.raises(ConfigError, match="duplicate key 'schema_version'"):
        load_config(write_yaml(text))


def test_unsafe_yaml_tags_rejected(write_yaml) -> None:
    with pytest.raises(ConfigError, match="Malformed YAML"):
        load_config(write_yaml("!!python/object/apply:os.system ['echo pwned']\n"))


@pytest.mark.parametrize("text", ["", "# only a comment\n"])
def test_empty_config(write_yaml, text) -> None:
    with pytest.raises(ConfigError, match="empty"):
        load_config(write_yaml(text))


def test_non_mapping_top_level(write_yaml) -> None:
    with pytest.raises(ConfigError, match="mapping at the top level"):
        load_config(write_yaml("- a\n- b\n"))


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_undecodable_file(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(ConfigError, match="Cannot read"):
        load_config(path)


# ----------------------------------------------------------------------------- paths
@pytest.mark.parametrize(
    "bad",
    [
        "C:/data",
        "C:\\data",
        "/abs/data",
        "\\\\server\\share",
        "~/data",
        "../outside",
        "a/../../b",
        "",
        " data",
        ".",
        "./",
    ],
)
def test_absolute_or_escaping_paths_rejected(valid_config_dict, bad) -> None:
    valid_config_dict["paths"]["data_dir"] = bad
    with pytest.raises(ConfigError, match=r"paths\.data_dir"):
        load_config_mapping(valid_config_dict)


@pytest.mark.parametrize(
    ("raw", "normalised"),
    [("data", "data"), ("data\\raw", "data/raw"), ("./data//raw/", "data/raw"), ("a/./b", "a/b")],
)
def test_paths_normalised_to_posix(valid_config_dict, raw, normalised) -> None:
    valid_config_dict["paths"]["data_dir"] = raw
    assert load_config_mapping(valid_config_dict).paths.data_dir == normalised


def test_hash_independent_of_path_spelling(valid_config_dict) -> None:
    other = copy.deepcopy(valid_config_dict)
    other["paths"]["runs_dir"] = "artifacts\\runs"
    assert config_hash(load_config_mapping(valid_config_dict)) == config_hash(
        load_config_mapping(other)
    )


def test_resolve_paths(valid_config_dict, tmp_path: Path) -> None:
    resolved = resolve_paths(load_config_mapping(valid_config_dict), tmp_path)
    assert resolved.project_root == tmp_path.resolve()
    assert resolved.runs_dir == tmp_path.resolve() / "artifacts" / "runs"
    assert resolved.data_dir.is_absolute()


def test_find_project_root(project_dir: Path) -> None:
    nested = project_dir / "a" / "b"
    nested.mkdir(parents=True)
    assert find_project_root(nested) == project_dir.resolve()


def test_find_project_root_absent(tmp_path: Path) -> None:
    assert find_project_root(tmp_path) is None


# ----------------------------------------------------------------------------- hash
def test_hash_stable_across_loads(valid_config_dict, write_yaml) -> None:
    first = config_hash(load_config(write_yaml(valid_config_dict, "a.yaml")))
    second = config_hash(load_config(write_yaml(valid_config_dict, "b.yaml")))
    assert first == second
    assert len(first) == 64


def test_hash_independent_of_key_order(valid_config_dict, write_yaml) -> None:
    reordered = dict(reversed(list(valid_config_dict.items())))
    reordered["resources"] = dict(reversed(list(valid_config_dict["resources"].items())))
    assert config_hash(load_config(write_yaml(reordered))) == config_hash(
        load_config_mapping(valid_config_dict)
    )


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("seeds", "master_seed", 1),
        ("resources", "n_jobs", 2),
        ("resources", "blas_threads", 2),
        ("resources", "device", "cuda"),
        ("resources", "memory_guard_gb", 4.0),
        ("paths", "data_dir", "data2"),
    ],
)
def test_hash_changes_with_meaningful_values(valid_config_dict, section, field, value) -> None:
    base = config_hash(load_config_mapping(valid_config_dict))
    valid_config_dict[section][field] = value
    assert config_hash(load_config_mapping(valid_config_dict)) != base


def test_hash_ignores_logging_section(valid_config_dict) -> None:
    assert {"logging"} == HASH_EXCLUDED_SECTIONS
    base = config_hash(load_config_mapping(valid_config_dict))
    valid_config_dict["logging"]["level"] = "DEBUG"
    valid_config_dict["logging"]["json_logs"] = False
    assert config_hash(load_config_mapping(valid_config_dict)) == base


def test_config_is_immutable(valid_config_dict) -> None:
    config = load_config_mapping(valid_config_dict)
    with pytest.raises(Exception, match="frozen"):
        config.resources.n_jobs = 8  # type: ignore[misc]
