"""The Access rollout helper must preserve private gateway state atomically."""
from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

import configure_gateway_access as helper
from setup_student_access import APP_NAME, DESTINATIONS, EMAIL_DOMAINS


def receipt(*, owner=False):
    return {"app_name": APP_NAME, "destinations": list(DESTINATIONS),
            "email_domains": list(EMAIL_DOMAINS), "owner_email_included": owner,
            "auth_domain": "test.cloudflareaccess.com", "audience": "a" * 64}


def private_env(path: Path, content: str = "LANDSCAPE_INDEX_ORIGIN_KEY=fixture-secret-never-print\n"):
    path.write_text(content)
    path.chmod(0o600)


def test_atomic_update_preserves_origin_secret_and_is_idempotent(tmp_path):
    env = tmp_path / "gateway.env"
    private_env(env, "# gateway\nLANDSCAPE_INDEX_ORIGIN_KEY=fixture-secret-never-print\nOTHER=unchanged\n")
    assert helper.configure(env, receipt()) is True
    expected = ("# gateway\nLANDSCAPE_INDEX_ORIGIN_KEY=fixture-secret-never-print\nOTHER=unchanged\n"
                "LANDSCAPE_ACCESS_TEAM_DOMAIN=https://test.cloudflareaccess.com\n"
                "LANDSCAPE_ACCESS_AUD=" + "a" * 64 + "\n")
    assert env.read_text() == expected
    assert stat.S_IMODE(env.stat().st_mode) == 0o600
    first = env.stat()
    assert helper.configure(env, receipt()) is False
    assert env.stat().st_ino == first.st_ino
    assert env.read_text() == expected


def test_owner_address_must_match_receipt_intent_and_old_setting_is_replaced(tmp_path):
    env = tmp_path / "gateway.env"
    private_env(env, "LANDSCAPE_INDEX_ORIGIN_KEY=fixture-secret-never-print\n"
                     "LANDSCAPE_ACCESS_OWNER_EMAILS=old@example.org\n")
    with pytest.raises(helper.ConfigError):
        helper.configure(env, receipt(owner=True))
    with pytest.raises(helper.ConfigError):
        helper.configure(env, receipt(), "owner@example.org")
    assert helper.configure(env, receipt(owner=True), "Owner@Example.org") is True
    assert "LANDSCAPE_ACCESS_OWNER_EMAILS=owner@example.org\n" in env.read_text()
    assert helper.configure(env, receipt()) is True
    assert "LANDSCAPE_ACCESS_OWNER_EMAILS" not in env.read_text()


def test_rejects_unsafe_files_without_mutation(tmp_path):
    env = tmp_path / "gateway.env"
    private_env(env)
    env.chmod(0o644)
    original = env.read_bytes()
    with pytest.raises(helper.ConfigError):
        helper.configure(env, receipt())
    assert env.read_bytes() == original
    env.chmod(0o600)
    alias = tmp_path / "alias.env"
    alias.symlink_to(env)
    with pytest.raises(helper.ConfigError):
        helper.configure(alias, receipt())
    assert env.read_bytes() == original


def test_cli_reads_receipt_and_never_prints_origin_key(tmp_path, monkeypatch, capsys):
    env = tmp_path / "gateway.env"
    private_env(env)
    saved = tmp_path / "access.json"
    saved.write_text(json.dumps(receipt()))
    saved.chmod(0o644)  # The receipt is not a secret, but must not be writable by others.
    monkeypatch.setattr(helper, "ENV_PATH", env)
    monkeypatch.setattr(sys, "argv", ["configure_gateway_access.py", "--receipt", str(saved)])
    assert helper.main() == 0
    output = capsys.readouterr().out
    assert json.loads(output)["updated"] is True
    assert "fixture-secret" not in output
    assert os.stat(env).st_mode & 0o777 == 0o600
