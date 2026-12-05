"""OpenAI-compatible chat/embedding adapter for real mode.

Importing this module never touches the network and never constructs a client:
``openai`` is imported lazily inside :meth:`OpenAIAdapter._client`.  Mock mode
must not reach any of that, so callers import this module only inside real-mode
branches.

Retry policy (section 8.6): ``llm.timeout_s=60`` with ``max_retries=2`` (three
attempts total), backoff 1s/2s, ``Retry-After`` capped at 10s; only 408/429/5xx,
connection errors, and timeouts are retried.  400/401/403/404/422 are terminal.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import numpy as np

from .config import (
    DEFAULT_OPENAI_BASE_URL,
    env_api_key,
    env_base_url,
    env_model_name,
)
from .errors import (
    LLMAuthError,
    LLMError,
    LLMRequestError,
    MissingCredentialError,
    register_secret,
)
from .models import Config
from .tokenizer import one_line

_LOGGER = logging.getLogger("wikimem.llm")

#: ``extra_body`` key used for the optional prompt-cache marker.  The marker is
#: adapter metadata only: it never enters ``prefix.text`` or ``messages``.
PROMPT_CACHE_MARKER_KEY = "prompt_cache"

_RETRYABLE_STATUS = frozenset({408, 429})
_AUTH_STATUS = frozenset({401, 403})
_RETRY_AFTER_CAP_S = 10.0

_CODE_FENCE_RE = re.compile(r"^```[A-Za-z0-9_-]*\s*|\s*```$")


class ApiKey:
    """An API key that never renders its value through ``repr``/``str``."""

    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        self._value = value
        register_secret(value)

    def reveal(self) -> str:
        """Return the raw key for the client constructor only."""

        return self._value

    def __repr__(self) -> str:
        return "***"

    def __str__(self) -> str:
        return "***"

    def __format__(self, spec: str) -> str:
        return format("***", spec)

    def __bool__(self) -> bool:
        return bool(self._value)


@dataclass(frozen=True)
class PromptCacheMetadata:
    """Prompt-cache state reported in ``trace.cache`` (section 5.5)."""

    mode: str = "auto"
    explicit: bool = False
    degraded: bool = False
    hit: bool | None = None
    skipped: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "explicit": self.explicit,
            "degraded": self.degraded,
            "hit": self.hit,
            "skipped": self.skipped,
        }


@dataclass(frozen=True)
class ChatResult:
    """One chat completion plus its prompt-cache metadata."""

    text: str
    prompt_cache: PromptCacheMetadata


# ---------------------------------------------------------------------------
# URL/header helpers
# ---------------------------------------------------------------------------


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


def _status_code(exc: BaseException) -> int | None:
    value = getattr(exc, "status_code", None)
    if value is None:
        response = getattr(exc, "response", None)
        value = getattr(response, "status_code", None)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _is_connection_error(exc: BaseException) -> bool:
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    name = type(exc).__name__.lower()
    return "timeout" in name or "connection" in name


def _is_retryable(exc: BaseException) -> bool:
    status = _status_code(exc)
    if status is not None:
        return status in _RETRYABLE_STATUS or 500 <= status <= 599
    return _is_connection_error(exc)


def _retry_after_seconds(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    try:
        raw = headers.get("retry-after")
        if raw is None:
            raw = headers.get("Retry-After")
    except Exception:  # noqa: BLE001 - unusual header containers are ignorable
        return None
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        return None
    if math.isnan(seconds) or seconds < 0.0:
        return 0.0
    return min(seconds, _RETRY_AFTER_CAP_S)


def _error_for_status(status: int | None, attempts: int) -> LLMError:
    if status in _RETRYABLE_STATUS or (status is not None and 500 <= status <= 599):
        error: LLMError = LLMError(
            f"LLM request failed after {attempts} attempt(s) (status={status})",
            retryable=True,
        )
    elif status in _AUTH_STATUS:
        error = LLMAuthError(
            f"LLM endpoint rejected credentials (status={status})",
            hint="check OPENAI_API_KEY and OPENAI_BASE_URL",
        )
    elif status is not None and 400 <= status < 500:
        error = LLMRequestError(
            f"LLM endpoint rejected the request (status={status})",
        )
    else:
        error = LLMError(
            f"LLM request failed after {attempts} attempt(s)",
            retryable=False,
        )
    error.__dict__["status_code"] = status
    return error


def _cached_tokens(response: Any) -> int | None:
    """Best-effort ``usage.prompt_tokens_details.cached_tokens``; never raises."""

    try:
        usage = getattr(response, "usage", None)
        details = getattr(usage, "prompt_tokens_details", None)
        value = getattr(details, "cached_tokens", None)
    except Exception:  # noqa: BLE001 - cache introspection must never fail a query
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _response_text(response: Any) -> str:
    try:
        choices = getattr(response, "choices", None) or []
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
    except Exception:  # noqa: BLE001 - malformed responses become LLMError
        content = None
    if not isinstance(content, str):
        raise LLMError("LLM response contained no text", retryable=False)
    return content


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


ClientFactory = Callable[..., Any]


class OpenAIAdapter:
    """Thin lazy client around the ``openai`` SDK.

    ``client_factory`` and ``sleep`` are injection seams for unit tests; the
    default factory imports :mod:`openai` only when the first request is made.
    """

    def __init__(
        self,
        *,
        api_key: str | ApiKey,
        chat_model: str,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        embedding_model: str = "text-embedding-3-small",
        embedding_dim: int = 1536,
        batch_size: int = 64,
        chat_timeout_s: float = 60.0,
        embedding_timeout_s: float = 30.0,
        chat_max_retries: int = 2,
        embedding_max_retries: int = 2,
        prompt_cache: str = "auto",
        cache_min_prefix_tokens: int = 1024,
        client_factory: ClientFactory | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._key = api_key if isinstance(api_key, ApiKey) else ApiKey(api_key)
        self.chat_model = chat_model
        self.base_url = _strip_userinfo(base_url).rstrip("/")
        self.embedding_model = embedding_model
        self.embedding_dim = int(embedding_dim)
        self.batch_size = max(1, int(batch_size))
        self.chat_timeout_s = float(chat_timeout_s)
        self.embedding_timeout_s = float(embedding_timeout_s)
        self.chat_max_retries = max(0, int(chat_max_retries))
        self.embedding_max_retries = max(0, int(embedding_max_retries))
        self.prompt_cache = (
            prompt_cache if prompt_cache in ("auto", "explicit", "off") else "auto"
        )
        self.cache_min_prefix_tokens = int(cache_min_prefix_tokens)
        self._client_factory = client_factory
        self._sleep = sleep or time.sleep
        self._client_instance: Any | None = None

    @property
    def api_key(self) -> ApiKey:
        return self._key

    def __repr__(self) -> str:
        return (
            f"OpenAIAdapter(chat_model={self.chat_model!r}, "
            f"base_url={self.base_url!r}, prompt_cache={self.prompt_cache!r})"
        )

    def _client(self) -> Any:
        if self._client_instance is None:
            key = self._key.reveal()
            if self._client_factory is not None:
                self._client_instance = self._client_factory(
                    api_key=key,
                    base_url=self.base_url,
                    timeout=self.chat_timeout_s,
                    max_retries=0,
                )
            else:
                from openai import OpenAI  # imported lazily on purpose

                self._client_instance = OpenAI(
                    api_key=key,
                    base_url=self.base_url,
                    timeout=self.chat_timeout_s,
                    max_retries=0,
                )
        return self._client_instance

    # -- retry loop ---------------------------------------------------------

    def _with_retries(
        self,
        call: Callable[[], Any],
        *,
        max_retries: int,
        component: str,
    ) -> Any:
        attempts = max_retries + 1
        for attempt in range(1, attempts + 1):
            try:
                return call()
            except Exception as exc:  # noqa: BLE001 - mapped to LLM errors
                status = _status_code(exc)
                if not _is_retryable(exc):
                    raise _error_for_status(status, attempt) from None
                if attempt >= attempts:
                    raise _error_for_status(status, attempt) from None
                delay = _retry_after_seconds(exc)
                if delay is None:
                    delay = float(2 ** (attempt - 1))
                _LOGGER.debug(
                    "%s retry attempt=%d status=%s delay_s=%.1f",
                    component,
                    attempt,
                    status if status is not None else "connection",
                    delay,
                )
                self._sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    # -- chat ---------------------------------------------------------------

    def _cache_plan(
        self, prefix_tokens_est: int | None
    ) -> tuple[str, bool, bool, str | None]:
        mode = self.prompt_cache
        explicit = False
        degraded = False
        skipped: str | None = None
        if mode == "explicit":
            if (
                prefix_tokens_est is not None
                and prefix_tokens_est < self.cache_min_prefix_tokens
            ):
                skipped = "below_min"
            else:
                explicit = True
        return mode, explicit, degraded, skipped

    def _chat_once(self, messages: list[dict[str, str]], with_marker: bool) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.chat_model,
            "messages": messages,
            "timeout": self.chat_timeout_s,
        }
        if with_marker:
            kwargs["extra_body"] = {PROMPT_CACHE_MARKER_KEY: {"type": "explicit"}}
        client = self._client()
        return client.chat.completions.create(**kwargs)

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        prefix_tokens_est: int | None = None,
    ) -> ChatResult:
        """Run one non-streaming completion and report prompt-cache state."""

        payload = [
            {
                "role": str(message.get("role", "user")),
                "content": str(message.get("content", "")),
            }
            for message in messages
        ]
        mode, explicit, degraded, skipped = self._cache_plan(prefix_tokens_est)
        marker = mode == "explicit" and explicit

        def call(with_marker: bool) -> Any:
            return self._with_retries(
                lambda: self._chat_once(payload, with_marker),
                max_retries=self.chat_max_retries,
                component="chat",
            )

        try:
            response = call(marker)
        except LLMRequestError as exc:
            status = getattr(exc, "status_code", None)
            if marker and status in (400, 422):
                _LOGGER.warning(
                    "prompt cache marker rejected (status=%s); degrading to auto",
                    status,
                )
                response = call(False)
                mode, explicit, degraded = "auto", False, True
                skipped = None
            else:
                raise

        hit: bool | None = None
        if mode != "off":
            cached = _cached_tokens(response)
            if cached is not None:
                hit = cached > 0
        return ChatResult(
            text=_response_text(response),
            prompt_cache=PromptCacheMetadata(
                mode=mode,
                explicit=explicit,
                degraded=degraded,
                hit=hit,
                skipped=skipped,
            ),
        )

    # -- embeddings ---------------------------------------------------------

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Embed ``texts`` in batches; rows are L2-normalized and index-ordered."""

        items = list(texts)
        matrix = np.zeros((len(items), self.embedding_dim), dtype=np.float64)
        for start in range(0, len(items), self.batch_size):
            batch = items[start : start + self.batch_size]
            client = self._client()
            response = self._with_retries(
                lambda batch=batch, client=client: client.embeddings.create(
                    model=self.embedding_model,
                    input=batch,
                    timeout=self.embedding_timeout_s,
                ),
                max_retries=self.embedding_max_retries,
                component="embedding",
            )
            data = list(getattr(response, "data", None) or [])
            if len(data) != len(batch):
                raise LLMError(
                    "embedding response returned the wrong number of rows",
                    retryable=False,
                )
            seen: set[int] = set()
            for item in data:
                index = getattr(item, "index", None)
                if (
                    isinstance(index, bool)
                    or not isinstance(index, int)
                    or index < 0
                    or index >= len(batch)
                    or index in seen
                ):
                    raise LLMError(
                        "embedding response has an invalid index",
                        retryable=False,
                    )
                seen.add(index)
                vector = np.asarray(
                    getattr(item, "embedding", None), dtype=np.float64
                ).reshape(-1)
                if vector.shape[0] != self.embedding_dim:
                    raise LLMError(
                        "embedding response dimension does not match embedding.dim",
                        retryable=False,
                    )
                norm = math.sqrt(float(np.dot(vector, vector)))
                matrix[start + index] = vector / norm if norm > 0.0 else vector
        return matrix


# ---------------------------------------------------------------------------
# Construction and semantic-audit helper
# ---------------------------------------------------------------------------


def create_adapter(
    config: Config,
    *,
    require_model: bool = True,
    client_factory: ClientFactory | None = None,
    sleep: Callable[[float], None] | None = None,
    env: Mapping[str, str] | None = None,
) -> OpenAIAdapter:
    """Build the adapter from environment credentials (never from YAML)."""

    key = env_api_key(env)
    if key is None:
        raise MissingCredentialError(
            "OPENAI_API_KEY is required for real mode",
            code="missing_api_key",
            hint="set OPENAI_API_KEY or pass --mock",
        )
    model = env_model_name(env) or ""
    if require_model and not model:
        raise MissingCredentialError(
            "MODEL_NAME is required for real mode",
            code="missing_model",
            hint="set MODEL_NAME or pass --mock",
        )
    return OpenAIAdapter(
        api_key=key,
        chat_model=model,
        base_url=env_base_url(env),
        embedding_model=config.embedding.model,
        embedding_dim=config.embedding.dim,
        batch_size=config.embedding.batch_size,
        chat_timeout_s=config.llm.timeout_s,
        embedding_timeout_s=config.embedding.timeout_s,
        chat_max_retries=config.llm.max_retries,
        embedding_max_retries=config.embedding.max_retries,
        prompt_cache=config.llm.prompt_cache,
        cache_min_prefix_tokens=config.llm.cache_min_prefix_tokens,
        client_factory=client_factory,
        sleep=sleep,
    )


_SEMANTIC_SYSTEM_PROMPT = (
    "你是 WikiMem 的语义审计器。只输出一个 JSON 数组，不要输出任何其他文本。"
    '数组元素只允许 {"code","claim","source_path","lines","quote","rationale"} 六个键。'
    "code 只能是 semantic_drift、unsupported_claim、source_conflict 之一。"
    "claim 必须逐字出现在页面正文中；quote 必须逐字出现在对应来源文本中；"
    "source_path 必须是页面 sources 中列出的路径。若没有发现问题，输出 []。"
)


def _extract_json_findings(text: str) -> list[Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = _CODE_FENCE_RE.sub("", stripped).strip()
    payload: Any
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("[")
        end = stripped.rfind("]")
        if start < 0 or end <= start:
            raise ValueError("semantic auditor returned invalid JSON") from None
        try:
            payload = json.loads(stripped[start : end + 1])
        except json.JSONDecodeError:
            raise ValueError("semantic auditor returned invalid JSON") from None
    if isinstance(payload, Mapping):
        findings = payload.get("findings")
        if isinstance(findings, list):
            return findings
        raise ValueError("semantic auditor returned a non-list payload")
    if isinstance(payload, list):
        return payload
    raise ValueError("semantic auditor returned a non-list payload")


_INGEST_SYSTEM_PROMPT = (
    "你是 WikiMem 的离线编译器。仅根据用户提供的 raw 文本抽取一个 wiki 页面。"
    '严格输出 JSON 对象 {"title": str, "summary": str, "points": [str, ...]}：'
    "title 不超过 80 字符；summary 单行、不超过 120 字符；points 0 至 3 条，"
    "每条不超过 80 字符。不得输出 Markdown 代码围栏、解释或额外键。"
)


def _extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = _CODE_FENCE_RE.sub("", stripped).strip()
    try:
        payload: Any = json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("ingest extractor returned invalid JSON") from None
        try:
            payload = json.loads(stripped[start : end + 1])
        except json.JSONDecodeError:
            raise ValueError("ingest extractor returned invalid JSON") from None
    if not isinstance(payload, Mapping):
        raise ValueError("ingest extractor returned a non-object payload")
    return dict(payload)


def build_ingest_extractor(adapter: OpenAIAdapter):
    """Return ``(text, stem) -> (title, summary, points)`` for real ingest.

    The adapter response is validated here; any malformed or failed extraction
    becomes an :class:`LLMError` (exit 4), never a partially written page.
    """

    def extractor(text: str, stem: str) -> tuple[str, str, list[str]]:
        request = json.dumps(
            {"filename": stem, "text": text},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        result = adapter.chat(
            [
                {"role": "system", "content": _INGEST_SYSTEM_PROMPT},
                {"role": "user", "content": request},
            ],
            prefix_tokens_est=0,
        )
        try:
            payload = _extract_json_object(result.text)
        except ValueError:
            raise LLMError(
                "ingest extraction returned invalid JSON", retryable=False
            ) from None
        title = payload.get("title")
        summary = payload.get("summary")
        points = payload.get("points")
        if not isinstance(title, str) or not one_line(title):
            raise LLMError("ingest extraction has no usable title", retryable=False)
        if not isinstance(summary, str) or not one_line(summary):
            raise LLMError("ingest extraction has no usable summary", retryable=False)
        if not isinstance(points, list) or any(
            not isinstance(point, str) for point in points
        ):
            raise LLMError(
                "ingest extraction points must be a list of strings",
                retryable=False,
            )
        normalized = [one_line(point) for point in points]
        return one_line(title), one_line(summary), [
            point for point in normalized if point
        ]

    return extractor


def build_semantic_auditor(adapter: OpenAIAdapter):
    """Return ``(page, contexts) -> raw findings`` for ``lint --semantic``."""

    def auditor(page: Any, contexts: list[dict[str, Any]]) -> list[Any]:
        request = {
            "page": {
                "id": page.id,
                "title": page.title,
                "body": page.body,
                "sources": [source.path for source in page.sources],
            },
            "source_texts": contexts,
        }
        result = adapter.chat(
            [
                {"role": "system", "content": _SEMANTIC_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        request,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                },
            ],
            prefix_tokens_est=0,
        )
        return _extract_json_findings(result.text)

    return auditor


__all__ = [
    "ApiKey",
    "ChatResult",
    "OpenAIAdapter",
    "PROMPT_CACHE_MARKER_KEY",
    "PromptCacheMetadata",
    "build_ingest_extractor",
    "build_semantic_auditor",
    "create_adapter",
]
