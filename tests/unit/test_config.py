from __future__ import annotations

from pathlib import Path

import pytest

from wikimem.config import (
    CONFIG_KEYS,
    effective_status_config,
    env_base_url,
    load_config,
)
from wikimem.errors import ConfigError
from wikimem.models import Config


def write_config(workspace: Path, text: str) -> None:
    (workspace / "wikimem.yaml").write_text(text, encoding="utf-8")


def test_defaults_when_no_config_file(tmp_path: Path) -> None:
    config = load_config(tmp_path, env={})
    assert config.llm.mode == "real"
    assert config.llm.prompt_cache == "auto"
    assert config.cache.l0_budget_tokens == 4000
    assert config.cache.l1_budget_tokens == 12000
    assert config.cache.l1_max_pages == 8
    assert config.cache.zero_hop_min_matches == 3
    assert config.cache.zero_hop_min_cover == pytest.approx(0.6)
    assert config.retrieval.rrf_k == 60
    assert config.retrieval.top_k_seeds == 5
    assert config.ppr.alpha == pytest.approx(0.20)
    assert config.ppr.beta == pytest.approx(1.0)
    assert config.graph.pagerank_alpha == pytest.approx(0.15)
    assert config.trace.enabled is True
    assert config.trace.path == ".wikimem/traces/query.jsonl"
    assert config.mock is False


def test_nested_yaml_overrides_defaults(tmp_path: Path) -> None:
    write_config(
        tmp_path,
        """
ppr: {beta: 0}
retrieval:
  bm25_k1: 2.0
cache:
  zero_hop_min_cover: 0.7
graph:
  pagerank_alpha: 0.15
trace:
  enabled: false
""",
    )
    config = load_config(tmp_path, env={})
    assert config.ppr.beta == 0.0
    assert isinstance(config.ppr.beta, float)
    assert config.retrieval.bm25_k1 == pytest.approx(2.0)
    assert config.cache.zero_hop_min_cover == pytest.approx(0.7)
    assert config.trace.enabled is False


def test_empty_file_equals_defaults(tmp_path: Path) -> None:
    write_config(tmp_path, "")
    assert load_config(tmp_path, env={}) == Config()


def test_table_covers_every_section() -> None:
    tops = {key.split(".", 1)[0] for key in CONFIG_KEYS}
    assert tops == {
        "llm",
        "cache",
        "retrieval",
        "agent",
        "read",
        "raw",
        "embedding",
        "ppr",
        "graph",
        "ingest",
        "lint",
        "trace",
    }


@pytest.mark.parametrize(
    "yaml_text",
    [
        '"ppr.beta": 0\n',
        "unknown_section:\n  x: 1\n",
        "cache:\n  unknown_leaf: 1\n",
        "llm:\n  model: gpt-4o\n",
    ],
)
def test_unknown_keys_rejected(tmp_path: Path, yaml_text: str) -> None:
    write_config(tmp_path, yaml_text)
    with pytest.raises(ConfigError) as info:
        load_config(tmp_path, env={})
    assert info.value.code == "config_unknown_key"
    assert info.value.exit_code == 2


def test_literal_dot_key_in_section_rejected(tmp_path: Path) -> None:
    write_config(tmp_path, 'ppr:\n  "beta": 0\n  "alpha.x": 0.2\n')
    with pytest.raises(ConfigError) as info:
        load_config(tmp_path, env={})
    assert info.value.code == "config_unknown_key"


def test_section_must_be_mapping(tmp_path: Path) -> None:
    write_config(tmp_path, "cache: 5\n")
    with pytest.raises(ConfigError) as info:
        load_config(tmp_path, env={})
    assert info.value.code == "config_invalid"


@pytest.mark.parametrize(
    "yaml_text",
    [
        "cache:\n  l0_budget_tokens: '4000'\n",
        "cache:\n  l0_budget_tokens: true\n",
        "trace:\n  enabled: 1\n",
        "llm:\n  mode: pretend\n",
        "llm:\n  prompt_cache: always\n",
    ],
)
def test_type_and_choice_errors(tmp_path: Path, yaml_text: str) -> None:
    write_config(tmp_path, yaml_text)
    with pytest.raises(ConfigError) as info:
        load_config(tmp_path, env={})
    assert info.value.code == "config_invalid"


@pytest.mark.parametrize(
    "yaml_text",
    [
        "cache:\n  zero_hop_min_matches: 0\n",
        "cache:\n  zero_hop_min_cover: 0\n",
        "cache:\n  zero_hop_min_cover: 1.5\n",
        "ppr:\n  alpha: 0.6\n",
        "ppr:\n  beta: 2.5\n",
        "graph:\n  pagerank_alpha: 0.2\n",
    ],
)
def test_range_errors(tmp_path: Path, yaml_text: str) -> None:
    write_config(tmp_path, yaml_text)
    with pytest.raises(ConfigError) as info:
        load_config(tmp_path, env={})
    assert info.value.code == "config_invalid"


@pytest.mark.parametrize(
    "value",
    ["../escape", "/absolute/path", "a/../b", "a\\b", "C:/tmp/x"],
)
def test_trace_path_must_stay_inside_workspace(tmp_path: Path, value: str) -> None:
    write_config(tmp_path, f"trace:\n  path: {value!r}\n")
    with pytest.raises(ConfigError) as info:
        load_config(tmp_path, env={})
    assert info.value.code == "config_invalid_path"


def test_trace_path_accepts_nested_relative_path(tmp_path: Path) -> None:
    write_config(tmp_path, "trace:\n  path: logs/query.jsonl\n")
    assert load_config(tmp_path, env={}).trace.path == "logs/query.jsonl"


def test_secrets_never_read_from_yaml(tmp_path: Path) -> None:
    canary = "sk-canary-config-0001"
    write_config(tmp_path, f"llm:\n  api_key: {canary}\n")
    with pytest.raises(ConfigError) as info:
        load_config(tmp_path, env={})
    assert info.value.code == "config_unknown_key"
    assert canary not in str(info.value)


def test_invalid_yaml_is_file_error(tmp_path: Path) -> None:
    write_config(tmp_path, "cache: [\n")
    with pytest.raises(ConfigError) as info:
        load_config(tmp_path, env={})
    assert info.value.code == "config_file_error"


def test_non_utf8_config_is_file_error(tmp_path: Path) -> None:
    (tmp_path / "wikimem.yaml").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ConfigError) as info:
        load_config(tmp_path, env={})
    assert info.value.code == "config_file_error"


def test_mode_precedence(tmp_path: Path) -> None:
    write_config(tmp_path, "llm:\n  mode: mock\n")
    assert load_config(tmp_path, env={}).mock is True
    assert load_config(tmp_path, env={"WIKIMEM_MOCK": "0"}).mock is False
    assert load_config(tmp_path, env={"WIKIMEM_MOCK": "yes"}).mock is True
    assert load_config(tmp_path, mock=True, env={"WIKIMEM_MOCK": "0"}).mock is True


def test_invalid_mock_env_is_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as info:
        load_config(tmp_path, env={"WIKIMEM_MOCK": "maybe"})
    assert info.value.code == "config_invalid"
    assert info.value.exit_code == 2


def test_mock_flag_skips_invalid_mock_env(tmp_path: Path) -> None:
    assert load_config(tmp_path, mock=True, env={"WIKIMEM_MOCK": "maybe"}).mock is True


def test_effective_status_config_has_exactly_seven_keys(tmp_path: Path) -> None:
    real = load_config(tmp_path, env={})
    echoed = effective_status_config(real)
    assert list(echoed) == [
        "cache.l0_budget_tokens",
        "cache.l1_budget_tokens",
        "cache.l1_max_pages",
        "cache.zero_hop_min_matches",
        "cache.zero_hop_min_cover",
        "llm.mode",
        "llm.prompt_cache",
    ]
    assert echoed["llm.mode"] == "real"
    assert echoed["llm.prompt_cache"] == "auto"

    mocked = load_config(tmp_path, mock=True, env={})
    echoed_mock = effective_status_config(mocked)
    assert echoed_mock["llm.mode"] == "mock"
    assert echoed_mock["llm.prompt_cache"] == "off"


def test_env_base_url_strips_userinfo_and_trailing_slash() -> None:
    assert env_base_url({}) == "https://api.openai.com/v1"
    assert env_base_url({"OPENAI_BASE_URL": "https://host/v1/"}) == "https://host/v1"
    assert (
        env_base_url({"OPENAI_BASE_URL": "https://user:pass@host/v1"})
        == "https://host/v1"
    )
