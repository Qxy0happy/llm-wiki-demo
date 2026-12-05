from __future__ import annotations

from wikimem.errors import (
    ConfigError,
    DataError,
    DuplicateIdError,
    ExitCode,
    InputError,
    InternalError,
    LLMAuthError,
    LLMError,
    LLMRequestError,
    MissingCredentialError,
    StaleMetricsError,
    ToolError,
    UsageError,
    clear_secrets,
    redact,
    register_secret,
)


def test_exit_codes_and_retryability() -> None:
    assert UsageError.exit_code == ExitCode.USAGE
    assert ConfigError.exit_code == ExitCode.USAGE
    assert InputError.exit_code == ExitCode.USAGE
    assert MissingCredentialError.code == "missing_api_key"
    assert issubclass(InputError, UsageError)
    assert issubclass(MissingCredentialError, ConfigError)
    assert DataError.exit_code == ExitCode.DATA
    assert DuplicateIdError.code == "duplicate_id"
    assert StaleMetricsError.code == "stale_index"
    assert LLMError.exit_code == ExitCode.INTERNAL
    assert LLMError.retryable is True
    assert LLMAuthError.exit_code == ExitCode.USAGE
    assert LLMAuthError.code == "auth_failed"
    assert LLMAuthError.retryable is False
    assert LLMRequestError.code == "llm_bad_request"
    assert InternalError.code == "internal"


def test_per_instance_code_and_hint_override() -> None:
    error = ConfigError("bad", code="config_unknown_key", hint="fix it")
    assert error.code == "config_unknown_key"
    assert str(error) == "bad"
    assert error.hint == "fix it"
    assert error.retryable is False


def test_tool_error_is_a_value_object() -> None:
    error = ToolError("invalid_arguments", "missing doc_ids")
    assert not isinstance(error, Exception)
    assert error.to_dict() == {
        "code": "invalid_arguments",
        "message": "missing doc_ids",
        "retryable": False,
    }


def test_tool_error_repr_and_str_never_leak_secrets() -> None:
    clear_secrets()
    detailed = ToolError("internal", "boom Authorization: Bearer abc123")
    assert "abc123" not in repr(detailed)
    assert "abc123" not in str(detailed)
    assert "abc123" not in repr(detailed.to_dict())


def test_redact_registered_secret_url_userinfo_and_bearer() -> None:
    clear_secrets()
    register_secret("canary-value-777")
    text = (
        "key=canary-value-777 url=https://user:pass@host/v1 "
        "header=Bearer topsecret sk-live-abcdef"
    )
    cleaned = redact(text)
    for leaked in ("canary-value-777", "user:pass", "topsecret", "sk-live-abcdef"):
        assert leaked not in cleaned
    assert "***" in cleaned
    clear_secrets()


def test_message_redaction_in_exception_str() -> None:
    register_secret("canary-value-888")
    error = InternalError("context canary-value-888")
    assert "canary-value-888" not in str(error)
    clear_secrets()
