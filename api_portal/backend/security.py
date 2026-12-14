from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import urlsplit


SECRET_KEY = re.compile(
    r"(authorization|cookie|token|secret|password|api[-_]?key|credential|signature|sas[_-]?token"
    r"|(?:^|[_-])sig(?:$|[_-]))",
    re.I,
)
BEARER = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/-]+=*")
URL_QUERY = re.compile(r"(?i)(https?://[^\s?#\"'<>]+)\?[^\s#\"'<>]*")
ASSIGNMENT = re.compile(
    r"(?i)\b(authorization|cookie|access_token|refresh_token|password|client_secret|api_key)"
    r"(\s*[:=]\s*)(\"?)[^,\s\"}]+"
)


def redact(value: Any, *, parent_key: str = "") -> Any:
    if SECRET_KEY.search(parent_key):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {str(k): redact(v, parent_key=str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    if isinstance(value, str):
        text = BEARER.sub(r"\1 [REDACTED]", value)
        text = URL_QUERY.sub(r"\1?[REDACTED_QUERY]", text)
        return ASSIGNMENT.sub(r"\1\2[REDACTED]", text)[:4000]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)[:1000]


def safe_origin(url: str) -> str | None:
    try:
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username:
            return None
        return f"{parts.scheme.lower()}://{parts.netloc.lower()}"
    except ValueError:
        return None


def json_for_history(value: Any) -> str:
    try:
        encoded = json.dumps(redact(value), ensure_ascii=False, separators=(",", ":"))
        if len(encoded) <= 12000:
            return encoded
        return json.dumps({"_truncated": True, "preview": encoded[:11000]},
                          ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return '"{}"'
