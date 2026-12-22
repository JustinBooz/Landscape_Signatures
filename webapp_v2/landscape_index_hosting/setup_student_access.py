#!/usr/bin/env python3
"""Prepare or apply the Landscape Index Cloudflare Access gate.

The default mode prints the intended configuration and performs no network calls.
``--apply`` creates only missing Access resources using either the existing
Wrangler OAuth token or ``--token-file``. It never prints tokens or raw API
responses. A token file must be a regular, singly-linked file owned by the
current user with permissions exactly 0600.

Pages ``*.pages.dev`` preview protection is a separate dashboard setting; see
https://developers.cloudflare.com/pages/platform/known-issues/.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import sys
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


API_ROOT = "https://api.cloudflare.com/client/v4/accounts"
WRANGLER_CONFIG = Path.home() / ".config/.wrangler/config/default.toml"
POLICY_NAME = "Landscape Index approved university email"
APP_NAME = "Landscape Index analysis"
APP_DOMAIN = "landscape-signatures.com/api/*"
DESTINATIONS = (
    "landscape-signatures.com/api/*",
    "landscape-signatures.com/uploads/*",
    "landscape-signatures.com/photos/*",
    "landscape-signatures.com/seed-photos/*",
)
EMAIL_DOMAINS = ("usi.ch", "ethz.ch")


class SetupError(Exception):
    """A safe-to-display setup error with no response body or credential."""


def oauth_token() -> str:
    try:
        with WRANGLER_CONFIG.open("rb") as fh:
            token = tomllib.load(fh)["oauth_token"]
    except (OSError, KeyError, tomllib.TOMLDecodeError) as exc:
        raise SetupError("Wrangler OAuth token unavailable; sign in with Wrangler first") from exc
    if not isinstance(token, str) or not token:
        raise SetupError("Wrangler OAuth token unavailable")
    return token


def token_from_file(path: Path) -> str:
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise SetupError("Token file cannot be opened securely") from None
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_nlink != 1
        ):
            raise SetupError("Token file must be an owner-owned regular file with mode 0600")
        data = os.read(fd, 4097)
        if len(data) > 4096:
            raise SetupError("Token file is unexpectedly large")
    finally:
        os.close(fd)
    try:
        token = data.decode("ascii")
    except UnicodeDecodeError:
        raise SetupError("Token file contains invalid characters") from None
    if not token or any(char.isspace() for char in token):
        raise SetupError("Token file must contain exactly one token without whitespace")
    return token


class Cloudflare:
    def __init__(self, account_id: str, token: str):
        self.base = f"{API_ROOT}/{account_id}/access"
        self.token = token

    def request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            self.base + path,
            data=data,
            method=method,
            headers={
                "Authorization": "Bearer " + self.token,
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            # A raw Cloudflare error can echo request data. Display only bounded
            # validation text after removing the credential and line breaks.
            try:
                errors = json.load(exc).get("errors", [])
                codes = [item.get("code") for item in errors]
                details = [str(item.get("message", "")) for item in errors]
            except (ValueError, AttributeError):
                codes = []
                details = []
            detail = "; ".join(details).replace(self.token, "[redacted]")
            detail = re.sub(r"[\x00-\x1f\x7f]", " ", detail)[:240]
            raise SetupError(f"Cloudflare {method} {path} returned HTTP {exc.code}; error codes {codes}; {detail}") from None
        except (OSError, ValueError) as exc:
            raise SetupError(f"Cloudflare {method} {path} could not complete ({type(exc).__name__})") from None
        if not result.get("success"):
            codes = [item.get("code") for item in result.get("errors", [])]
            raise SetupError(f"Cloudflare {method} {path} failed; error codes {codes}")
        return result.get("result")

    def list_all(self, path: str) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        page = 1
        while True:
            chunk = self.request("GET", f"{path}?page={page}&per_page=1000")
            if not isinstance(chunk, list):
                raise SetupError(f"Unexpected Cloudflare list response for {path}")
            result.extend(chunk)
            if len(chunk) < 1000:
                return result
            page += 1


def one_named(rows: list[dict[str, Any]], name: str, label: str) -> dict[str, Any] | None:
    matches = [row for row in rows if row.get("name") == name]
    if len(matches) > 1:
        raise SetupError(f"Multiple {label} resources named {name!r}; inspect manually")
    return matches[0] if matches else None


def policy_payload(otp_id: str, owner_email: str | None) -> dict[str, Any]:
    include = [{"email_domain": {"domain": domain}} for domain in EMAIL_DOMAINS]
    if owner_email:
        include.append({"email": {"email": owner_email}})
    return {
        "name": POLICY_NAME,
        "decision": "allow",
        "include": include,
        "require": [{"login_method": {"id": otp_id}}],
    }


def exact_rules(rules: Any) -> list[str]:
    """Compare the complete selectors, including unknown selectors and duplicates.

    Access ORs Include selectors. Ignoring an unfamiliar Include rule here could
    silently reuse a broad policy such as ``everyone``.
    """
    if not isinstance(rules, list) or not all(isinstance(rule, dict) for rule in rules):
        raise SetupError("Existing Access policy has invalid selectors")
    return sorted(json.dumps(rule, sort_keys=True, separators=(",", ":")) for rule in rules)


def verify_policy(existing: dict[str, Any], desired: dict[str, Any]) -> None:
    if (existing.get("decision") != "allow"
        or exact_rules(existing.get("include")) != exact_rules(desired["include"])
        or exact_rules(existing.get("require")) != exact_rules(desired["require"])
        or exact_rules(existing.get("exclude") or []) != []):
        raise SetupError("Existing named policy differs from the requested two-domain OTP policy")


def app_payload(otp_id: str, policy_id: str) -> dict[str, Any]:
    return {
        "type": "self_hosted",
        "name": APP_NAME,
        "domain": APP_DOMAIN,
        "destinations": [{"type": "public", "uri": uri} for uri in DESTINATIONS],
        "allowed_idps": [otp_id],
        "auto_redirect_to_identity": True,
        "app_launcher_visible": False,
        "session_duration": "8h",
        "policies": [{"id": policy_id, "precedence": 1}],
    }


def verify_app(existing: dict[str, Any], desired: dict[str, Any]) -> None:
    destinations = existing.get("destinations") or []
    if not isinstance(destinations, list) or any(
        not isinstance(row, dict) or row.get("type") != "public"
        or not isinstance(row.get("uri"), str) or row.get("overrides")
        for row in destinations
    ):
        raise SetupError("Existing named application has unexpected or public-bypass destinations")
    actual_destinations = [row.get("uri") for row in destinations]
    expected_destinations = [row["uri"] for row in desired["destinations"]]
    linked = {row.get("id") for row in existing.get("policies") or [] if isinstance(row, dict)}
    if (
        existing.get("type") != "self_hosted"
        or existing.get("domain") != desired["domain"]
        or sorted(actual_destinations) != sorted(expected_destinations)
        or len(actual_destinations) != len(expected_destinations)
        or set(existing.get("allowed_idps") or []) != set(desired["allowed_idps"])
        or linked != {desired["policies"][0]["id"]}
        or len(existing.get("policies") or []) != 1
        or existing.get("session_duration") != desired["session_duration"]
        or existing.get("auto_redirect_to_identity") is not True
    ):
        raise SetupError("Existing named application differs from requested destinations, OTP, or policy")


def configure(client: Cloudflare, owner_email: str | None) -> dict[str, Any]:
    organization = client.request("GET", "/organizations")
    if not isinstance(organization, dict) or not organization.get("auth_domain"):
        raise SetupError("Zero Trust organization has no auth domain")
    auth_domain = organization["auth_domain"]

    idps = client.list_all("/identity_providers")
    otp = one_named(idps, "One-time PIN login", "identity provider")
    if otp is None:
        other_otps = [row for row in idps if row.get("type") == "onetimepin"]
        if len(other_otps) == 1:
            otp = other_otps[0]
        elif len(other_otps) > 1:
            raise SetupError("Multiple One-time PIN identity providers exist; inspect manually")
    if otp is None:
        otp = client.request("POST", "/identity_providers", {
            "name": "One-time PIN login", "type": "onetimepin", "config": {},
        })
    if otp.get("type") != "onetimepin" or not otp.get("id"):
        raise SetupError("One-time PIN identity provider has unexpected type or no ID")
    otp_id = otp["id"]

    desired_policy = policy_payload(otp_id, owner_email)
    policies = client.list_all("/policies")
    policy = one_named(policies, POLICY_NAME, "policy")
    if policy is None:
        policy = client.request("POST", "/policies", desired_policy)
    verify_policy(policy, desired_policy)
    policy_id = policy.get("id")
    if not policy_id:
        raise SetupError("Access policy has no ID")

    desired_app = app_payload(otp_id, policy_id)
    apps = client.list_all("/apps")
    app = one_named(apps, APP_NAME, "application")
    for other in apps:
        if other is app:
            continue
        uris = {row.get("uri") for row in other.get("destinations") or [] if isinstance(row, dict)}
        if uris & set(DESTINATIONS):
            raise SetupError("An existing Access application already protects a requested path")
    if app is None:
        app = client.request("POST", "/apps", desired_app)
    verify_app(app, desired_app)
    if not app.get("id") or not app.get("aud"):
        raise SetupError("Access application has no ID or audience")

    # Independent read-back after a successful mutation or reuse.
    checked = client.request("GET", f"/apps/{urllib.parse.quote(app['id'])}")
    verify_app(checked, desired_app)
    return {
        "app_name": APP_NAME,
        "app_id": checked["id"],
        "audience": checked["aud"],
        "auth_domain": auth_domain,
        "otp_id": otp_id,
        "policy_id": policy_id,
        "destinations": list(DESTINATIONS),
        "email_domains": list(EMAIL_DOMAINS),
        "owner_email_included": bool(owner_email),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account-id", required=True, help="Cloudflare account ID")
    parser.add_argument("--owner-email", help="Optional exact owner address to allow")
    parser.add_argument("--token-file", type=Path, help="Owner-owned mode-0600 Cloudflare API token file")
    parser.add_argument("--apply", action="store_true", help="Create missing resources")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-fA-F0-9]{32}", args.account_id):
        parser.error("--account-id must be 32 hexadecimal characters")
    if args.owner_email and not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", args.owner_email):
        parser.error("--owner-email must be an email address")
    if not args.apply:
        print(json.dumps({
            "mode": "dry-run", "account_id": args.account_id,
            "email_domains": EMAIL_DOMAINS,
            "owner_email_included": bool(args.owner_email),
            "credential_source": "token-file" if args.token_file else "wrangler-oauth",
            "destinations": DESTINATIONS,
            "session_duration": "8h",
            "note": "No network calls or mutations; pass --apply after review",
        }, indent=2))
        return 0
    try:
        token = token_from_file(args.token_file) if args.token_file else oauth_token()
        print(json.dumps(configure(Cloudflare(args.account_id, token), args.owner_email), indent=2))
    except SetupError as exc:
        print(f"Access setup stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
