"""Configuration loading, fixed constants, and path conventions.

``{workspace}/wikimem.yaml`` is the only configuration file.  It uses nested
mappings whose dotted paths form the key table below; literal dotted keys are
rejected.  Secrets are never read from YAML: credentials come from environment
variables only.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import yaml

from .errors import ConfigError
from .models import (
    AgentConfig,
    CacheConfig,
    Config,
    EmbeddingConfig,
    GraphConfig,
    IngestConfig,
    LintConfig,
    LLMConfig,
    PPRConfig,
    RawConfig,
    ReadConfig,
    RetrievalConfig,
    TraceConfig,
)

# ---------------------------------------------------------------------------
# Fixed constants (single source of truth for paths and versions)
# ---------------------------------------------------------------------------

CONFIG_FILE = "wikimem.yaml"
WIKI_DIR = "wiki"
RAW_DIR = "raw"
META_DIR = ".wikimem"
METRICS_FILE = ".wikimem/graph_metrics.json"
EMBEDDINGS_FILE = ".wikimem/embeddings.npz"
TRACES_DIR = ".wikimem/traces"
TRACE_FILE = ".wikimem/traces/query.jsonl"

SCHEMA_VERSION = 1
TOKENIZER_VERSION = "mix-v1"
ESTIMATOR_VERSION = "charclass-v1"
ZERO_HOP_VERSION = "zhg1"
DEFAULT_PROMPT_CACHE = "auto"

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"

CONFIG_SECTIONS: tuple[str, ...] = (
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
)

_SECTION_CLASSES: dict[str, type[Any]] = {
    "llm": LLMConfig,
    "cache": CacheConfig,
    "retrieval": RetrievalConfig,
    "agent": AgentConfig,
    "read": ReadConfig,
    "raw": RawConfig,
    "embedding": EmbeddingConfig,
    "ppr": PPRConfig,
    "graph": GraphConfig,
    "ingest": IngestConfig,
    "lint": LintConfig,
    "trace": TraceConfig,
}


@dataclass(frozen=True)
class _ConfigSpec:
    default: Any
    kind: str
    choices: tuple[Any, ...] | None = None


def _spec(
    kind: str, default: Any, choices: tuple[Any, ...] | None = None
) -> _ConfigSpec:
    return _ConfigSpec(default=default, kind=kind, choices=choices)


#: Authoritative config key table: dotted path -> default/type/choices.
CONFIG_KEYS: Mapping[str, _ConfigSpec] = MappingProxyType(
    {
        "llm.mode": _spec("str", "real", ("real", "mock")),
        "llm.prompt_cache": _spec("str", "auto", ("auto", "explicit", "off")),
        "llm.cache_min_prefix_tokens": _spec("int", 1024),
        "llm.timeout_s": _spec("int", 60),
        "llm.max_retries": _spec("int", 2),
        "cache.l0_budget_tokens": _spec("int", 4000),
        "cache.l1_budget_tokens": _spec("int", 12000),
        "cache.l1_max_pages": _spec("int", 8),
        "cache.l0_title_max_chars": _spec("int", 60),
        "cache.l0_summary_max_chars": _spec("int", 100),
        "cache.zero_hop_min_matches": _spec("int", 3),
        "cache.zero_hop_min_cover": _spec("float", 0.6),
        "retrieval.top_k_candidates": _spec("int", 15),
        "retrieval.bm25_k1": _spec("float", 1.5),
        "retrieval.bm25_b": _spec("float", 0.75),
        "retrieval.bm25_epsilon": _spec("float", 0.25),
        "retrieval.bm25_title_repeat": _spec("int", 3),
        "retrieval.bm25_summary_repeat": _spec("int", 2),
        "retrieval.bm25_body_repeat": _spec("int", 1),
        "retrieval.bm25_top_n": _spec("int", 20),
        "retrieval.vector_top_n": _spec("int", 20),
        "retrieval.rrf_k": _spec("int", 60),
        "retrieval.top_k_seeds": _spec("int", 5),
        "agent.max_prefetch_calls": _spec("int", 1),
        "agent.max_read_rounds": _spec("int", 2),
        "agent.first_read_min": _spec("int", 3),
        "agent.first_read_max": _spec("int", 5),
        "agent.second_read_max": _spec("int", 2),
        "agent.max_tool_attempts": _spec("int", 6),
        "agent.deadline_s": _spec("int", 120),
        "agent.final_grace_s": _spec("int", 30),
        "read.page_max_chars": _spec("int", 16000),
        "read.total_max_chars": _spec("int", 80000),
        "raw.max_bytes": _spec("int", 1048576),
        "raw.max_chars": _spec("int", 20000),
        "embedding.model": _spec("str", "text-embedding-3-small"),
        "embedding.dim": _spec("int", 1536),
        "embedding.batch_size": _spec("int", 64),
        "embedding.timeout_s": _spec("int", 30),
        "embedding.max_retries": _spec("int", 2),
        "ppr.alpha": _spec("float", 0.20),
        "ppr.beta": _spec("float", 1.0),
        "graph.pagerank_alpha": _spec("float", 0.15),
        "ingest.max_content_writes": _spec("int", 2),
        "ingest.max_new_pages": _spec("int", 1),
        "ingest.max_moc_writes": _spec("int", 2),
        "lint.top_n": _spec("int", 20),
        "trace.enabled": _spec("bool", True),
        "trace.path": _spec("str", ".wikimem/traces/query.jsonl"),
    }
)

_DEFAULTS: dict[str, Any] = {key: spec.default for key, spec in CONFIG_KEYS.items()}

_RANGE_CHECKS = {
    "cache.zero_hop_min_matches": lambda value: value >= 1,
    "cache.zero_hop_min_cover": lambda value: 0.0 < value <= 1.0,
    "ppr.alpha": lambda value: 0.1 <= value <= 0.5,
    "ppr.beta": lambda value: 0.0 <= value <= 2.0,
    "graph.pagerank_alpha": lambda value: value == 0.15,
}

_FORBIDDEN_LEAVES = frozenset(
    {
        "api_key",
        "apikey",
        "base_url",
        "baseurl",
        "secret",
        "token",
        "password",
        "authorization",
    }
)

_TRACE_PATH_DRIVE_RE = re.compile(r"^[A-Za-z]:")

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def _unknown_key(key: str) -> ConfigError:
    return ConfigError(
        f"unknown configuration key: {key}",
        code="config_unknown_key",
        hint="use nested keys from the configuration table; keys are never dotted literals",
    )


def _invalid_value(key: str) -> ConfigError:
    return ConfigError(
        f"invalid value for configuration key: {key}", code="config_invalid"
    )


def _invalid_path(key: str) -> ConfigError:
    return ConfigError(
        f"invalid path for configuration key: {key}", code="config_invalid_path"
    )


def _check_trace_path(value: str) -> str:
    if not value or value != value.strip():
        raise _invalid_path("trace.path")
    if "\\" in value or value.startswith("/") or _TRACE_PATH_DRIVE_RE.match(value):
        raise _invalid_path("trace.path")
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise _invalid_path("trace.path")
    return value


def _coerce(key: str, value: Any) -> Any:
    spec = CONFIG_KEYS[key]
    if spec.kind == "bool":
        if not isinstance(value, bool):
            raise _invalid_value(key)
    elif spec.kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise _invalid_value(key)
    elif spec.kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _invalid_value(key)
        value = float(value)
    elif spec.kind == "str" and not isinstance(value, str):
        raise _invalid_value(key)

    if spec.choices is not None and value not in spec.choices:
        raise _invalid_value(key)

    checker = _RANGE_CHECKS.get(key)
    if checker is not None and not checker(value):
        raise _invalid_value(key)

    if key == "trace.path":
        return _check_trace_path(str(value))
    return value


def _flatten(document: Mapping[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for top_key, section in document.items():
        if not isinstance(top_key, str):
            raise _unknown_key(repr(top_key))
        if "." in top_key:
            raise _unknown_key(top_key)
        if top_key not in _SECTION_CLASSES:
            raise _unknown_key(top_key)
        if section is None:
            continue
        if not isinstance(section, Mapping):
            raise _invalid_value(top_key)
        for leaf_key, value in section.items():
            if not isinstance(leaf_key, str):
                raise _unknown_key(f"{top_key}.{leaf_key!r}")
            if "." in leaf_key:
                raise _unknown_key(f"{top_key}.{leaf_key}")
            full_key = f"{top_key}.{leaf_key}"
            if leaf_key in _FORBIDDEN_LEAVES:
                raise ConfigError(
                    "credentials and endpoint settings must come from environment variables",
                    code="config_unknown_key",
                    hint="set OPENAI_API_KEY, OPENAI_BASE_URL, and MODEL_NAME instead",
                )
            if full_key not in CONFIG_KEYS:
                raise _unknown_key(full_key)
            flat[full_key] = value
    return flat


def _read_yaml(path: Path) -> Mapping[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError:
        raise ConfigError(
            f"cannot read {CONFIG_FILE}", code="config_file_error"
        ) from None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ConfigError(
            f"{CONFIG_FILE} is not valid UTF-8", code="config_file_error"
        ) from None
    try:
        document = yaml.safe_load(text)
    except yaml.YAMLError:
        raise ConfigError(
            f"{CONFIG_FILE} is not valid YAML", code="config_file_error"
        ) from None
    if document is None:
        return {}
    if not isinstance(document, Mapping):
        raise ConfigError(
            f"{CONFIG_FILE} must contain a mapping", code="config_invalid"
        )
    return document


def _build_config(values: Mapping[str, Any], mock: bool) -> Config:
    sections: dict[str, Any] = {}
    for section, cls in _SECTION_CLASSES.items():
        prefix = section + "."
        kwargs = {
            key[len(prefix) :]: values[key] for key in values if key.startswith(prefix)
        }
        sections[section] = cls(**kwargs)
    return Config(mock=mock, **sections)


def parse_mock_env(value: str) -> bool:
    """Parse ``WIKIMEM_MOCK``; invalid values are a configuration error."""

    normalized = value.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ConfigError(
        "WIKIMEM_MOCK must be one of 1/true/yes/on/0/false/no/off",
        code="config_invalid",
    )


def resolve_mode(
    cli_mock: bool,
    config: Config,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Resolve mock mode: ``--mock`` > ``WIKIMEM_MOCK`` > ``llm.mode`` > real."""

    if cli_mock:
        return True
    environment = os.environ if env is None else env
    raw = environment.get("WIKIMEM_MOCK")
    if raw is not None:
        return parse_mock_env(raw)
    return config.llm.mode == "mock"


def load_config(
    workspace: Path,
    *,
    mock: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> Config:
    """Load defaults < ``wikimem.yaml`` < environment, then resolve mode."""

    environment = os.environ if env is None else env
    path = Path(workspace) / CONFIG_FILE
    flat: dict[str, Any] = {}
    if path.exists():
        if not path.is_file():
            raise ConfigError(
                f"{CONFIG_FILE} is not a regular file", code="config_file_error"
            )
        flat = _flatten(_read_yaml(path))

    values = dict(_DEFAULTS)
    for key, value in flat.items():
        values[key] = _coerce(key, value)

    config = _build_config(values, mock=False)
    resolved_mock = resolve_mode(bool(mock), config, environment)
    return replace(config, mock=resolved_mock)


def effective_status_config(config: Config) -> dict[str, Any]:
    """The fixed seven-key ``status.config`` echo of effective values."""

    return {
        "cache.l0_budget_tokens": config.cache.l0_budget_tokens,
        "cache.l1_budget_tokens": config.cache.l1_budget_tokens,
        "cache.l1_max_pages": config.cache.l1_max_pages,
        "cache.zero_hop_min_matches": config.cache.zero_hop_min_matches,
        "cache.zero_hop_min_cover": config.cache.zero_hop_min_cover,
        "llm.mode": "mock" if config.mock else config.llm.mode,
        "llm.prompt_cache": "off" if config.mock else config.llm.prompt_cache,
    }


def env_api_key(env: Mapping[str, str] | None = None) -> str | None:
    """Return ``OPENAI_API_KEY`` from the environment only."""

    environment = os.environ if env is None else env
    value = environment.get("OPENAI_API_KEY")
    return value or None


def env_model_name(env: Mapping[str, str] | None = None) -> str | None:
    """Return the mandatory real-mode model name from the environment."""

    environment = os.environ if env is None else env
    value = environment.get("MODEL_NAME")
    return value.strip() or None if value is not None else None


def _strip_userinfo(url: str) -> str:
    parts = urlsplit(url)
    if parts.username is None and parts.password is None:
        return url
    try:
        port = parts.port
    except ValueError:
        port = None
    host = parts.hostname or ""
    netloc = f"{host}:{port}" if port is not None else host
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def env_base_url(env: Mapping[str, str] | None = None) -> str:
    """Return the endpoint base URL with trailing slash and userinfo removed."""

    environment = os.environ if env is None else env
    value = environment.get("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL
    return _strip_userinfo(value.strip()).rstrip("/")


def config_path(workspace: Path) -> Path:
    """The single legal location of the configuration file."""

    return Path(workspace) / CONFIG_FILE


def wiki_path(workspace: Path) -> Path:
    return Path(workspace) / WIKI_DIR


def raw_path(workspace: Path) -> Path:
    return Path(workspace) / RAW_DIR


def metrics_path(workspace: Path) -> Path:
    return Path(workspace) / METRICS_FILE


def embeddings_path(workspace: Path) -> Path:
    return Path(workspace) / EMBEDDINGS_FILE


def trace_path(workspace: Path, config: Config | None = None) -> Path:
    relative = config.trace.path if config is not None else TRACE_FILE
    return Path(workspace) / relative
