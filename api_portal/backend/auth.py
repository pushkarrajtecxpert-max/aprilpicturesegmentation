from __future__ import annotations

import hmac
import re
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Request

from .config import Settings, settings


ROLE_LEVELS = {"viewer": 1, "operator": 2, "admin": 3}
IDENTITY_PATTERN = re.compile(r"^[A-Za-z0-9@._:-]{1,160}$")


@dataclass(frozen=True)
class Principal:
    user_id: str
    role: str


def principal_from_request(request: Request, config: Settings) -> Principal:
    if not config.auth_configured:
        raise HTTPException(503, "Trusted proxy identity is not configured")
    identity = request.headers.get(config.identity_header, "").strip()
    role_value = request.headers.get(config.role_header, "").strip()
    if not identity or not IDENTITY_PATTERN.fullmatch(identity) or not role_value:
        raise HTTPException(401, "Trusted proxy identity is required")
    roles = {
        config.viewer_role: "viewer",
        config.operator_role: "operator",
        config.admin_role: "admin",
    }
    role = next(
        (name for value, name in roles.items() if hmac.compare_digest(role_value, value)),
        None,
    )
    if role is None:
        raise HTTPException(403, "Trusted proxy role is not permitted")
    return Principal(identity, role)


def current_principal(request: Request) -> Principal:
    return principal_from_request(request, settings)


def require_role(required: str):
    def dependency(
        principal: Annotated[Principal, Depends(current_principal)],
    ) -> Principal:
        if ROLE_LEVELS[principal.role] < ROLE_LEVELS[required]:
            raise HTTPException(403, f"{required.title()} role is required")
        return principal
    return dependency


Viewer = Annotated[Principal, Depends(require_role("viewer"))]
Operator = Annotated[Principal, Depends(require_role("operator"))]
Admin = Annotated[Principal, Depends(require_role("admin"))]
