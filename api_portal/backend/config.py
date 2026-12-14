from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[2]
PORTAL_ROOT = Path(__file__).resolve().parents[1]


def _origins_from_env() -> tuple[str, ...]:
    raw = os.getenv("PORTAL_BACKEND_ALLOWLIST", "http://127.0.0.1:8010")
    origins: list[str] = []
    for item in raw.split(","):
        value = item.strip().rstrip("/")
        if not value:
            continue
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(f"Invalid origin in PORTAL_BACKEND_ALLOWLIST: {value!r}")
        origins.append(f"{parsed.scheme.lower()}://{parsed.netloc.lower()}")
    if not origins:
        raise ValueError("PORTAL_BACKEND_ALLOWLIST must contain at least one origin")
    return tuple(dict.fromkeys(origins))


@dataclass(frozen=True)
class Settings:
    backend_origins: tuple[str, ...]
    backend_base_url: str
    identity_header: str
    role_header: str
    viewer_role: str
    operator_role: str
    admin_role: str
    database_path: Path
    request_timeout_seconds: float = 30.0
    classifier_timeout_seconds: float = 6 * 60 * 60
    max_upload_bytes: int = 25 * 1024 * 1024
    max_response_bytes: int = 5 * 1024 * 1024
    test_output_limit: int = 64 * 1024

    @classmethod
    def from_env(cls) -> "Settings":
        origins = _origins_from_env()
        base = os.getenv("PORTAL_BACKEND_BASE_URL", "http://127.0.0.1:8010").rstrip("/")
        parsed = urlsplit(base)
        origin = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or origin not in origins
        ):
            raise ValueError("PORTAL_BACKEND_BASE_URL must use an allowed HTTP(S) origin")
        try:
            timeout = float(os.getenv("PORTAL_REQUEST_TIMEOUT_SECONDS", "30"))
            classifier_timeout = float(os.getenv("PORTAL_CLASSIFIER_TIMEOUT_SECONDS", "21600"))
            max_upload = int(os.getenv("PORTAL_MAX_UPLOAD_BYTES", str(25 * 1024 * 1024)))
        except ValueError as exc:
            raise ValueError("Invalid portal timeout or upload limit") from exc
        if (
            not 1 <= timeout <= 120
            or not 1 <= classifier_timeout <= 6 * 60 * 60
            or not 1 <= max_upload <= 100 * 1024 * 1024
        ):
            raise ValueError("Portal timeout or upload limit is outside safe bounds")
        return cls(
            backend_origins=origins,
            backend_base_url=base,
            identity_header=os.getenv("PORTAL_IDENTITY_HEADER", "").strip().lower(),
            role_header=os.getenv("PORTAL_ROLE_HEADER", "").strip().lower(),
            viewer_role=os.getenv("PORTAL_ROLE_VIEWER", "").strip(),
            operator_role=os.getenv("PORTAL_ROLE_OPERATOR", "").strip(),
            admin_role=os.getenv("PORTAL_ROLE_ADMIN", "").strip(),
            database_path=Path(os.getenv(
                "PORTAL_DATABASE_PATH",
                str(PORTAL_ROOT / "data" / "portal.sqlite3"),
            )).expanduser(),
            request_timeout_seconds=timeout,
            classifier_timeout_seconds=classifier_timeout,
            max_upload_bytes=max_upload,
        )

    @property
    def auth_configured(self) -> bool:
        names = {self.identity_header, self.role_header}
        return (
            bool(self.identity_header and self.role_header)
            and self.identity_header != self.role_header
            and all(_valid_header_name(name) for name in names)
            and bool(self.viewer_role and self.operator_role and self.admin_role)
            and len({self.viewer_role, self.operator_role, self.admin_role}) == 3
        )


def _valid_header_name(value: str) -> bool:
    if not value:
        return False
    allowed = set("abcdefghijklmnopqrstuvwxyz0123456789-")
    return all(char in allowed for char in value)


settings = Settings.from_env()
