from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import wikimem.llm as llm_module
from wikimem.config import load_config
from wikimem.errors import (
    ExitCode,
    LLMAuthError,
    LLMError,
    LLMRequestError,
    MissingCredentialError,
    clear_secrets,
    redact,
)
from wikimem.llm import (
    OpenAIAdapter,
    PROMPT_CACHE_MARKER_KEY,
    create_adapter,
)

SECRET = "sk-canary-0123456789"


@pytest.fixture(autouse=True)
def _clear_secret_registry():
    clear_secrets()
    yield
    clear_secrets()


class HttpError(Exception):
    def __init__(self, status: int, retry_after: str | None = None) -> None:
        super().__init__(f"http {status}")
        self.status_code = status
        headers = {} if retry_after is None else {"retry-after": retry_after}
        self.response = SimpleNamespace(status_code=status, headers=headers)


def chat_response(text: str = "answer", cached: int | None = None) -> Any:
    if cached is None:
        usage = SimpleNamespace()
    else:
        usage = SimpleNamespace(
            prompt_tokens_details=SimpleNamespace(cached_tokens=cached)
        )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=usage,
    )


def embedding_response(vectors: list[tuple[int, list[float]]]) -> Any:
    return SimpleNamespace(
        data=[
            SimpleNamespace(index=index, embedding=vector) for index, vector in vectors
        ]
    )


class FakeCompletions:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FakeEmbeddings:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FakeClient:
    def __init__(
        self,
        chat_outcomes: list[Any] | None = None,
        embedding_outcomes: list[Any] | None = None,
    ) -> None:
        self.completions = FakeCompletions(chat_outcomes or [])
        self.chat = SimpleNamespace(completions=self.completions)
        self.embeddings = FakeEmbeddings(embedding_outcomes or [])


def make_adapter(
    chat_outcomes: list[Any] | None = None,
    embedding_outcomes: list[Any] | None = None,
    **overrides: Any,
) -> tuple[OpenAIAdapter, FakeClient, list[float]]:
    client = FakeClient(chat_outcomes, embedding_outcomes)
    sleeps: list[float] = []
    params: dict[str, Any] = {
        "api_key": SECRET,
        "chat_model": "test-model",
        "base_url": "https://api.test/v1",
        "embedding_model": "text-embedding-3-small",
        "embedding_dim": 4,
        "batch_size": 2,
        "client_factory": lambda **kwargs: client,
        "sleep": sleeps.append,
        "prompt_cache": "auto",
    }
    params.update(overrides)
    return OpenAIAdapter(**params), client, sleeps


def messages() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "STATIC PREFIX"},
        {"role": "user", "content": "question"},
    ]


# ---------------------------------------------------------------------------
# Requests and retries
# ---------------------------------------------------------------------------


def test_chat_maps_model_messages_timeout() -> None:
    adapter, client, sleeps = make_adapter([chat_response("hello")])

    result = adapter.chat(messages())

    assert result.text == "hello"
    assert result.prompt_cache.hit is None
    call = client.completions.calls[0]
    assert call["model"] == "test-model"
    assert call["messages"] == messages()
    assert call["timeout"] == 60.0
    assert PROMPT_CACHE_MARKER_KEY not in call
    assert sleeps == []


def test_chat_retries_429_then_succeeds() -> None:
    adapter, client, sleeps = make_adapter([HttpError(429), chat_response("ok")])

    result = adapter.chat(messages())

    assert result.text == "ok"
    assert len(client.completions.calls) == 2
    assert sleeps == [1.0]


def test_chat_retries_5xx_then_succeeds() -> None:
    adapter, client, sleeps = make_adapter([HttpError(503), chat_response("ok")])

    assert adapter.chat(messages()).text == "ok"
    assert len(client.completions.calls) == 2
    assert sleeps == [1.0]


@pytest.mark.parametrize("error", [ConnectionError("down"), TimeoutError("slow")])
def test_chat_retries_connection_and_timeout(error: BaseException) -> None:
    adapter, client, sleeps = make_adapter([error, chat_response("ok")])

    assert adapter.chat(messages()).text == "ok"
    assert len(client.completions.calls) == 2
    assert sleeps == [1.0]


def test_chat_backoff_is_one_then_two_seconds() -> None:
    adapter, client, sleeps = make_adapter(
        [HttpError(500), HttpError(502), chat_response("ok")]
    )

    assert adapter.chat(messages()).text == "ok"
    assert len(client.completions.calls) == 3
    assert sleeps == [1.0, 2.0]


def test_retry_after_is_honored_and_capped() -> None:
    adapter, _client, sleeps = make_adapter(
        [HttpError(429, retry_after="4"), chat_response("ok")]
    )
    adapter.chat(messages())
    assert sleeps == [4.0]

    capped, _client2, sleeps2 = make_adapter(
        [HttpError(429, retry_after="99"), chat_response("ok")]
    )
    capped.chat(messages())
    assert sleeps2 == [10.0]


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (400, LLMRequestError),
        (401, LLMAuthError),
        (403, LLMAuthError),
        (404, LLMRequestError),
        (422, LLMRequestError),
    ],
)
def test_terminal_statuses_are_not_retried(
    status: int, error_type: type[LLMError]
) -> None:
    adapter, client, sleeps = make_adapter([HttpError(status)])

    with pytest.raises(error_type) as error:
        adapter.chat(messages())

    assert error.value.code == (
        "auth_failed" if error_type is LLMAuthError else "llm_bad_request"
    )
    assert error.value.exit_code == ExitCode.USAGE
    assert error.value.retryable is False
    assert len(client.completions.calls) == 1
    assert sleeps == []


@pytest.mark.parametrize("status", [500, 503, 429])
def test_exhausted_retries_raise_llm_unavailable(status: int) -> None:
    adapter, client, sleeps = make_adapter([HttpError(status)] * 3)

    with pytest.raises(LLMError) as error:
        adapter.chat(messages())

    assert type(error.value) is LLMError
    assert error.value.code == "llm_unavailable"
    assert error.value.exit_code == ExitCode.INTERNAL
    assert error.value.retryable is True
    assert len(client.completions.calls) == 3
    assert sleeps == [1.0, 2.0]


def test_exhausted_connection_error_is_retryable() -> None:
    adapter, client, sleeps = make_adapter([ConnectionError("down")] * 3)

    with pytest.raises(LLMError) as error:
        adapter.chat(messages())

    assert error.value.code == "llm_unavailable"
    assert len(client.completions.calls) == 3
    assert sleeps == [1.0, 2.0]


def test_max_retries_zero_means_one_attempt() -> None:
    adapter, client, sleeps = make_adapter([HttpError(500)], chat_max_retries=0)

    with pytest.raises(LLMError):
        adapter.chat(messages())

    assert len(client.completions.calls) == 1
    assert sleeps == []


# ---------------------------------------------------------------------------
# Prompt cache metadata
# ---------------------------------------------------------------------------


def test_explicit_marker_is_metadata_not_prefix_text() -> None:
    adapter, client, _sleeps = make_adapter(
        [chat_response("ok", cached=12)],
        prompt_cache="explicit",
        cache_min_prefix_tokens=1024,
    )

    result = adapter.chat(messages(), prefix_tokens_est=2048)

    call = client.completions.calls[0]
    assert call["extra_body"] == {PROMPT_CACHE_MARKER_KEY: {"type": "explicit"}}
    assert "prompt_cache" not in call["messages"][0]["content"]
    assert call["messages"] == messages()
    metadata = result.prompt_cache
    assert (metadata.mode, metadata.explicit, metadata.degraded) == (
        "explicit",
        True,
        False,
    )
    assert metadata.hit is True
    assert metadata.skipped is None


def test_explicit_below_min_prefix_is_skipped() -> None:
    adapter, client, _sleeps = make_adapter(
        [chat_response("ok", cached=3)],
        prompt_cache="explicit",
    )

    result = adapter.chat(messages(), prefix_tokens_est=1023)

    assert "extra_body" not in client.completions.calls[0]
    metadata = result.prompt_cache
    assert metadata.mode == "explicit"
    assert metadata.explicit is False
    assert metadata.skipped == "below_min"
    assert metadata.hit is True


@pytest.mark.parametrize("status", [400, 422])
def test_marker_rejection_degrades_to_auto_once(
    status: int, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm_module._LOGGER, "propagate", True)
    monkeypatch.setattr(llm_module._LOGGER.parent, "propagate", True)
    adapter, client, sleeps = make_adapter(
        [HttpError(status), chat_response("ok", cached=0)],
        prompt_cache="explicit",
    )

    with caplog.at_level(logging.WARNING, logger="wikimem.llm"):
        result = adapter.chat(messages(), prefix_tokens_est=4096)

    assert len(client.completions.calls) == 2
    assert "extra_body" in client.completions.calls[0]
    assert "extra_body" not in client.completions.calls[1]
    assert sleeps == []
    metadata = result.prompt_cache
    assert (metadata.mode, metadata.explicit, metadata.degraded) == (
        "auto",
        False,
        True,
    )
    assert metadata.hit is False
    warnings = [
        record for record in caplog.records if record.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert "prompt cache marker rejected" in warnings[0].getMessage()


def test_marker_rejection_retry_failure_propagates() -> None:
    adapter, client, _sleeps = make_adapter(
        [HttpError(400), HttpError(422)],
        prompt_cache="explicit",
    )

    with pytest.raises(LLMRequestError):
        adapter.chat(messages(), prefix_tokens_est=4096)

    assert len(client.completions.calls) == 2


def test_auto_reports_hit_from_cached_tokens() -> None:
    adapter, client, _sleeps = make_adapter([chat_response("ok", cached=7)])

    metadata = adapter.chat(messages()).prompt_cache

    assert metadata.mode == "auto"
    assert metadata.explicit is False
    assert metadata.hit is True
    assert "extra_body" not in client.completions.calls[0]


def test_auto_without_cache_usage_reports_hit_null() -> None:
    adapter, _client, _sleeps = make_adapter([chat_response("ok")])

    assert adapter.chat(messages()).prompt_cache.hit is None


def test_off_ignores_cache_usage() -> None:
    adapter, _client, _sleeps = make_adapter(
        [chat_response("ok", cached=9)], prompt_cache="off"
    )

    metadata = adapter.chat(messages()).prompt_cache

    assert metadata.mode == "off"
    assert metadata.hit is None
    assert metadata.skipped is None


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


def test_embed_reorders_by_index_and_l2_normalizes() -> None:
    adapter, client, _sleeps = make_adapter(
        embedding_outcomes=[
            embedding_response([(1, [3.0, 0.0, 0.0, 4.0]), (0, [1.0, 0.0, 0.0, 0.0])])
        ]
    )

    matrix = adapter.embed(["a", "b"])

    np.testing.assert_allclose(matrix[0], [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(matrix[1], [0.6, 0.0, 0.0, 0.8])
    call = client.embeddings.calls[0]
    assert call["model"] == "text-embedding-3-small"
    assert call["input"] == ["a", "b"]
    assert call["timeout"] == 30.0


def test_embed_batches_by_configured_size() -> None:
    first = [(index, [1.0, 0.0, 0.0, 0.0]) for index in range(2)]
    second = [(0, [0.0, 1.0, 0.0, 0.0])]
    adapter, client, _sleeps = make_adapter(
        embedding_outcomes=[embedding_response(first), embedding_response(second)]
    )

    matrix = adapter.embed([str(index) for index in range(3)])

    assert matrix.shape == (3, 4)
    assert [len(call["input"]) for call in client.embeddings.calls] == [2, 1]


def test_embed_rejects_wrong_dimension() -> None:
    adapter, _client, _sleeps = make_adapter(
        embedding_outcomes=[embedding_response([(0, [1.0, 0.0])])]
    )

    with pytest.raises(LLMError) as error:
        adapter.embed(["a"])

    assert error.value.retryable is False
    assert "dimension" in str(error.value)


def test_embed_empty_input_makes_no_call() -> None:
    adapter, client, _sleeps = make_adapter()

    matrix = adapter.embed([])

    assert matrix.shape == (0, 4)
    assert client.embeddings.calls == []


# ---------------------------------------------------------------------------
# Credentials and redaction
# ---------------------------------------------------------------------------


def test_missing_key_and_model_codes(tmp_path) -> None:
    config = load_config(tmp_path, env={})

    with pytest.raises(MissingCredentialError) as missing_key:
        create_adapter(config, env={})
    assert missing_key.value.code == "missing_api_key"
    assert missing_key.value.exit_code == ExitCode.USAGE

    with pytest.raises(MissingCredentialError) as missing_model:
        create_adapter(config, env={"OPENAI_API_KEY": SECRET})
    assert missing_model.value.code == "missing_model"


def test_create_adapter_strips_base_url_userinfo_and_slash(tmp_path) -> None:
    config = load_config(tmp_path, env={})
    adapter = create_adapter(
        config,
        env={
            "OPENAI_API_KEY": SECRET,
            "MODEL_NAME": "m",
            "OPENAI_BASE_URL": "https://user:pass@api.test/v1/",
        },
    )

    assert adapter.base_url == "https://api.test/v1"
    assert "user" not in repr(adapter)
    assert "pass" not in repr(adapter)


def test_key_never_appears_in_repr_logs_json_or_exceptions(
    caplog: pytest.LogCaptureFixture,
) -> None:
    adapter, _client, _sleeps = make_adapter([HttpError(500), chat_response("ok")])
    assert repr(adapter.api_key) == "***"
    assert str(adapter.api_key) == "***"
    assert SECRET not in repr(adapter)
    assert SECRET not in repr(adapter.api_key)
    payload = json.dumps({"adapter": repr(adapter)})
    assert SECRET not in payload

    with caplog.at_level(logging.DEBUG, logger="wikimem.llm"):
        adapter.chat(messages())
    assert SECRET not in "\n".join(record.getMessage() for record in caplog.records)

    failing, _client2, _sleeps2 = make_adapter([HttpError(401)])
    with pytest.raises(LLMAuthError) as error:
        failing.chat(messages())
    assert SECRET not in str(error.value)
    assert SECRET not in repr(error.value)
    assert SECRET not in redact(str(error.value))


def test_error_messages_are_generic_even_for_chatty_sdk_errors() -> None:
    adapter, _client, _sleeps = make_adapter([HttpError(400, None)])
    with pytest.raises(LLMRequestError) as error:
        adapter.chat(messages())
    assert "http 400" not in str(error.value)


def test_terminal_sdk_message_with_authorization_never_leaks() -> None:
    class LeakyError(Exception):
        status_code = 400

        def __init__(self) -> None:
            super().__init__(
                f"Bad request: Authorization: Bearer {SECRET} for {SECRET}"
            )

    adapter, _client, _sleeps = make_adapter([LeakyError()])

    with pytest.raises(LLMRequestError) as error:
        adapter.chat(messages())

    rendered = str(error.value) + repr(error.value)
    assert SECRET not in rendered
    assert "Bearer" not in rendered
    assert "Authorization" not in rendered
