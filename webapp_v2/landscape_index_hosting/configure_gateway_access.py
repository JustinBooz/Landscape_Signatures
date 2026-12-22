#!/usr/bin/env python3
"""Install reviewed Cloudflare Access settings in the private gateway env file.

Reads the JSON receipt produced by ``setup_student_access.py --apply``. This
updates only the three Access variables, preserves the origin key verbatim,
writes atomically with mode 0600, and never restarts the gateway or prints
credentials. The receipt must be an owner-owned regular file that others
cannot modify.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import stat
import sys
import tempfile
from pathlib import Path

from gateway import AccessVerifier
from setup_student_access import APP_NAME, DESTINATIONS, EMAIL_DOMAINS

ENV_PATH = Path.home() / ".config/landscape-index/gateway.env"
ACCESS_KEYS = frozenset((
    "LANDSCAPE_ACCESS_TEAM_DOMAIN", "LANDSCAPE_ACCESS_AUD", "LANDSCAPE_ACCESS_OWNER_EMAILS",
))
OWNER_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


class ConfigError(Exception):
    """Safe-to-display configuration error with no secret contents."""


def _read_private(path: Path, *, strict_mode: bool) -> bytes:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    except OSError:
        raise ConfigError("Cannot securely open the configuration or receipt file") from None
    try:
        info = os.fstat(fd)
        mode = stat.S_IMODE(info.st_mode)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or info.st_nlink != 1 or (strict_mode and mode != 0o600)
                or (not strict_mode and mode & 0o022)):
            raise ConfigError("Configuration or receipt file has unsafe ownership or permissions")
        raw = os.read(fd, 65_537)
        if len(raw) > 65_536:
            raise ConfigError("Configuration or receipt file is unexpectedly large")
        return raw
    finally:
        os.close(fd)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON property")
        result[key] = value
    return result


def load_receipt(path: Path) -> dict:
    try:
        value = json.loads(_read_private(path, strict_mode=False), object_pairs_hook=_unique_object)
    except (UnicodeError, ValueError):
        raise ConfigError("Access app receipt is not valid JSON") from None
    if not isinstance(value, dict):
        raise ConfigError("Access app receipt must be a JSON object")
    return value


def access_values(receipt: dict, owner_email: str | None) -> tuple[str, str, str | None]:
    if (receipt.get("app_name") != APP_NAME
            or receipt.get("destinations") != list(DESTINATIONS)
            or receipt.get("email_domains") != list(EMAIL_DOMAINS)
            or type(receipt.get("owner_email_included")) is not bool):
        raise ConfigError("Access app receipt does not describe the approved analysis application")
    included = receipt["owner_email_included"]
    if included != bool(owner_email):
        raise ConfigError("--owner-email must match whether the Access policy includes an owner address")
    if owner_email is not None and not OWNER_EMAIL.fullmatch(owner_email):
        raise ConfigError("--owner-email must be one exact email address")
    domain = receipt.get("auth_domain")
    audience = receipt.get("audience")
    if not isinstance(domain, str) or not isinstance(audience, str):
        raise ConfigError("Access app receipt has no team domain or audience")
    domain = domain if domain.startswith("https://") else "https://" + domain
    try:
        # Constructor validates the exact issuer/AUD format without fetching keys.
        verifier = AccessVerifier(domain, audience, owner_emails=owner_email or "")
    except ValueError:
        raise ConfigError("Access app receipt has an invalid team domain or audience") from None
    return verifier.issuer, verifier.audience, owner_email.lower() if owner_email else None


def configure(env_path: Path, receipt: dict, owner_email: str | None = None) -> bool:
    team_domain, audience, owner = access_values(receipt, owner_email)
    raw = _read_private(env_path, strict_mode=True)
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ConfigError("Gateway environment file is not UTF-8") from None
    lines = content.splitlines(keepends=True)
    origin_keys = sum(line.startswith("LANDSCAPE_INDEX_ORIGIN_KEY=") for line in lines)
    if origin_keys != 1:
        raise ConfigError("Gateway environment file must contain exactly one origin key")
    retained = []
    for line in lines:
        key = line.split("=", 1)[0]
        if key in ACCESS_KEYS:
            continue
        if re.fullmatch(r"\s*(?:export\s+)?LANDSCAPE_ACCESS_(?:TEAM_DOMAIN|AUD|OWNER_EMAILS)\s*", key):
            raise ConfigError("Gateway environment file has a malformed Access setting")
        retained.append(line)
    updated = "".join(retained)
    if updated and not updated.endswith("\n"):
        updated += "\n"
    updated += f"LANDSCAPE_ACCESS_TEAM_DOMAIN={team_domain}\nLANDSCAPE_ACCESS_AUD={audience}\n"
    if owner:
        updated += f"LANDSCAPE_ACCESS_OWNER_EMAILS={owner}\n"
    data = updated.encode("utf-8")
    if data == raw:
        return False
    parent = env_path.parent
    try:
        parent_info = parent.lstat()
        if (not stat.S_ISDIR(parent_info.st_mode) or parent_info.st_uid != os.geteuid()
                or stat.S_IMODE(parent_info.st_mode) & 0o022):
            raise ConfigError("Gateway configuration directory is unsafe")
        fd, tmp_name = tempfile.mkstemp(prefix=".gateway.env.", dir=parent)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as output:
                output.write(data)
                output.flush()
                os.fsync(output.fileno())
            os.replace(tmp_name, env_path)
            directory_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
    except OSError:
        raise ConfigError("Could not atomically update the gateway environment file") from None
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True, help="JSON output of setup_student_access.py --apply")
    parser.add_argument("--owner-email", help="Exact owner address, only if included in the Access app policy")
    args = parser.parse_args()
    try:
        changed = configure(ENV_PATH, load_receipt(args.receipt), args.owner_email)
    except ConfigError as exc:
        print(f"Gateway Access configuration stopped: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"gateway_access_configured": True, "updated": changed,
                      "gateway_restart_required": changed}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
