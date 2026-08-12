"""Helpers for keeping machine-local metadata out of remote loggers."""

from __future__ import annotations

import os
from collections.abc import Mapping


_SENSITIVE_KEYS = {"api_key", "password", "secret", "secret_key", "token"}


def sanitize_metadata(value, key: str = ""):
    """Recursively redact credentials and absolute paths from a config object."""
    if key.lower() in _SENSITIVE_KEYS:
        return "<redacted>"
    if isinstance(value, Mapping):
        return {str(k): sanitize_metadata(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_metadata(item, key) for item in value]
    if isinstance(value, str) and os.path.isabs(os.path.expanduser(value)):
        return f"<local-path>/{os.path.basename(value)}"
    return value
