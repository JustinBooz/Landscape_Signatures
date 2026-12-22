"""Fail closed when a named Cloudflare Access resource is reused."""

import copy

import pytest

from webapp_v2.landscape_index_hosting.setup_student_access import (
    SetupError,
    app_payload,
    policy_payload,
    verify_app,
    verify_policy,
)


def test_reused_policy_cannot_add_an_everyone_selector():
    desired = policy_payload("otp-id", None)
    existing = copy.deepcopy(desired)
    existing["include"].append({"everyone": {}})
    with pytest.raises(SetupError):
        verify_policy(existing, desired)


def test_reused_app_cannot_make_an_analysis_path_public():
    desired = app_payload("otp-id", "policy-id")
    existing = copy.deepcopy(desired)
    existing["destinations"][0]["overrides"] = [
        {"behavior": "public", "path_pattern": "/api/*"}
    ]
    with pytest.raises(SetupError):
        verify_app(existing, desired)
