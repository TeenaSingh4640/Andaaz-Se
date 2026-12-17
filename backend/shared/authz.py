"""Embedded open-source Cedar policy evaluator using cedarpy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cedarpy import Decision, is_authorized

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "policies" / "family_access.cedar"


@dataclass(frozen=True)
class AuthPrincipal:
    """Normalized principal extracted from Cognito JWT or guest demo session."""

    principal_type: str  # "FamilyMember" | "Guest"
    principal_id: str
    authenticated: bool

    @property
    def cedar_uid(self) -> str:
        return f'AndaazSe::{self.principal_type}::"{self.principal_id}"'


@dataclass(frozen=True)
class AuthDecision:
    """Structured Cedar authorization result."""

    allowed: bool
    reasons: list[str]
    errors: list[str]


class CedarAuthorizer:
    """Evaluates policies/family_access.cedar locally and inside AWS Lambda."""

    def __init__(self, policy_path: Path | None = None) -> None:
        path = policy_path or DEFAULT_POLICY_PATH
        self._policies = path.read_text(encoding="utf-8")

    def authorize(
        self,
        principal: AuthPrincipal,
        action: str,
        resource_type: str,
        resource_id: str,
        resource_attrs: dict[str, Any],
    ) -> AuthDecision:
        resource_uid = f'AndaazSe::{resource_type}::"{resource_id}"'
        entities = [
            {
                "uid": {"type": f"AndaazSe::{principal.principal_type}", "id": principal.principal_id},
                "attrs": {
                    "id": principal.principal_id,
                    "authenticated": principal.authenticated,
                },
                "parents": [],
            },
            {
                "uid": {"type": f"AndaazSe::{resource_type}", "id": resource_id},
                "attrs": resource_attrs,
                "parents": [],
            },
        ]
        request = {
            "principal": principal.cedar_uid,
            "action": f'AndaazSe::Action::"{action}"',
            "resource": resource_uid,
            "context": {},
        }
        result = is_authorized(request=request, policies=self._policies, entities=entities)
        allowed = result.decision == Decision.Allow
        reasons = list(getattr(result.diagnostics, "reasons", []) or [])
        errors = [str(e) for e in (getattr(result.diagnostics, "errors", []) or [])]
        return AuthDecision(allowed=allowed, reasons=reasons, errors=errors)


def guest_principal() -> AuthPrincipal:
    return AuthPrincipal(principal_type="Guest", principal_id="anonymous", authenticated=False)


def family_principal(user_id: str) -> AuthPrincipal:
    return AuthPrincipal(principal_type="FamilyMember", principal_id=user_id, authenticated=True)
