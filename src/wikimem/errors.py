"""Error hierarchy, exit codes, and redaction helpers.

Every user-facing failure is a :class:`WikimemError` subclass carrying a stable
``code``, an ``exit_code`` and a ``retryable`` flag.  Tool failures from the
agent harness are **values** (:class:`ToolError`), never exceptions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum
from typing import Any


class ExitCode(IntEnum):
    """Process exit codes shared by every subcommand."""

    OK = 0
    FAILURE = 1
    USAGE = 2
    DATA = 3
    INTERNAL = 4


_SECRET_VALUES: set[str] = set()

_USERINFO_RE = re.compile(
    r"(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*://)(?P<userinfo>[^/@\s]+)@"
)
_BEARER_RE = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]+")
_AUTH_RE = re.compile(r"(?i)\b(authorization\s*[:=]\s*)([^\s,;]+)")
_SK_RE = re.compile(r"\bsk-[A-Za-z0-9._-]{3,}")


def register_secret(value: str | None) -> None:
    """Remember a secret so every later redaction removes it verbatim."""

    if value:
        _SECRET_VALUES.add(value)


def clear_secrets() -> None:
    """Forget registered secrets (used by tests)."""

    _SECRET_VALUES.clear()


def redact(text: Any) -> str:
    """Return ``text`` with credentials and URL userinfo replaced by ``***``."""

    value = "" if text is None else str(text)
    for secret in sorted(_SECRET_VALUES, key=len, reverse=True):
        value = value.replace(secret, "***")
    value = _USERINFO_RE.sub(lambda m: m.group("scheme") + "***@", value)
    value = _BEARER_RE.sub(lambda m: m.group(1) + "***", value)
    value = _AUTH_RE.sub(lambda m: m.group(1) + "***", value)
    value = _SK_RE.sub("***", value)
    return value


def redact_object(value: Any) -> Any:
    """Recursively redact strings inside mappings and sequences."""

    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {key: redact_object(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_object(item) for item in value]
    return value


class WikimemError(Exception):
    """Base class for every expected WikiMem failure."""

    exit_code: ExitCode = ExitCode.INTERNAL
    code: str = "internal"
    retryable: bool = False

    def __init__(
        self,
        message: str = "",
        *,
        code: str | None = None,
        hint: str | None = None,
        retryable: bool | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.message = message or type(self).code
        super().__init__(self.message)
        if code is not None:
            self.code = code
        self.hint = hint
        if retryable is not None:
            self.retryable = retryable
        self.details = details

    def __str__(self) -> str:
        return redact(self.message)


class UsageError(WikimemError):
    """Bad CLI invocation: unknown command, option, or argument."""

    exit_code = ExitCode.USAGE
    code = "invalid_option"


class InputError(WikimemError):
    """Bad user input such as a missing workspace or raw file."""

    exit_code = ExitCode.USAGE
    code = "invalid_input"


class ConfigError(WikimemError):
    """Invalid or unreadable ``wikimem.yaml``."""

    exit_code = ExitCode.USAGE
    code = "config_invalid"


class MissingCredentialError(WikimemError):
    """A real-mode command needs an API key or model name."""

    exit_code = ExitCode.USAGE
    code = "missing_api_key"


class DataError(WikimemError):
    """Corrupt or inconsistent wiki data."""

    exit_code = ExitCode.DATA
    code = "data_error"


class DuplicateIdError(DataError):
    """Two pages resolve to the same node id."""

    code = "duplicate_id"


class StaleMetricsError(DataError):
    """Cached graph metrics do not match the current pages."""

    code = "stale_index"


class LLMError(WikimemError):
    """Transient LLM/network failure; retryable by policy."""

    exit_code = ExitCode.INTERNAL
    code = "llm_unavailable"
    retryable = True


class LLMAuthError(LLMError):
    """The endpoint rejected credentials."""

    exit_code = ExitCode.USAGE
    code = "auth_failed"
    retryable = False


class LLMRequestError(LLMError):
    """Non-retryable request rejection (400/404/422)."""

    exit_code = ExitCode.USAGE
    code = "llm_bad_request"
    retryable = False


class InternalError(WikimemError):
    """Unhandled internal failure or write failure."""

    exit_code = ExitCode.INTERNAL
    code = "internal"


@dataclass(frozen=True)
class ToolError:
    """A failed tool invocation reported to the model (a value, not an exception)."""

    code: str
    message: str = ""
    retryable: bool = False
    details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "message": redact(self.message),
            "retryable": bool(self.retryable),
        }
        if self.details is not None:
            payload["details"] = redact_object(self.details)
        return payload

    def __str__(self) -> str:
        return redact(f"{self.code}: {self.message}")

    def __repr__(self) -> str:
        return f"ToolError(code={self.code!r}, retryable={self.retryable!r})"
