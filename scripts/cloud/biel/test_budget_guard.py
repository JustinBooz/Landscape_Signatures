"""Mocked watchdog tests only. Parent runs these through the repository gate.

No network, provider credentials, subprocesses, training, or GPU imports.
"""

from copy import deepcopy
from datetime import timedelta
import io
import json
from pathlib import Path
from unittest.mock import Mock
import urllib.error
import urllib.request

import pytest

import budget_guard as bg


NOW = bg.utc_time("2026-10-13T12:00:00Z")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("a mocked watchdog test attempted a real network request")
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", forbidden)


@pytest.fixture
def run():
    return {
        "pod_id": "biel-pod", "createdAt": "2026-10-13T10:00:00Z",
        "name": "biel-authorized-preparation", "max_total_usd": 100,
        "stop_at_usd": 90, "prior_spend_usd": 5,
        "pod_hourly_rate_ceiling_usd": 4, "storage_hourly_rate_usd": 0.02,
        "storage_started_at": "2026-10-12T10:00:00Z",
        "controller_started_at": "2026-10-13T11:59:00Z",
        "controller_deadline_at": "2026-10-14T06:00:00Z",
        "expected_volume_id": "biel-volume",
    }


def pod(run, status="RUNNING", cost=3):
    return {
        "id": run["pod_id"], "name": run["name"], "createdAt": run["createdAt"],
        "status": status, "cost": cost,
        "mounts": {"network": [{"volumeId": run["expected_volume_id"], "path": "/workspace"}]},
        # These fields MUST NOT replace createdAt in elapsed billing.
        "startedAt": "2026-10-13T11:59:58Z", "runtime": {"uptime": 2},
        "env": {"SECRET": "must-never-reach-receipt"},
    }


class Clock:
    def __init__(self, now=NOW):
        self.now = now
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        assert 0 < seconds <= 30
        self.sleeps.append(seconds)
        self.now += timedelta(seconds=seconds)


class FakeAPI:
    def __init__(self, reads, stop_error=None):
        self.reads = list(reads)
        self.stop_error = stop_error
        self.calls = []

    def get_pod(self, pod_id):
        self.calls.append(("GET", pod_id))
        item = self.reads.pop(0) if len(self.reads) > 1 else self.reads[0]
        if isinstance(item, Exception):
            raise item
        return deepcopy(item)

    def stop_pod(self, pod_id):
        self.calls.append(("STOP", pod_id))
        if self.stop_error:
            raise self.stop_error
        # A successful POST cannot be used as evidence of a stopped pod.
        return {"status": "EXITED", "cost": 0}


def guard_for(run, tmp_path, api, clock=None, **kwargs):
    clock = clock or Clock()
    return bg.BudgetGuard(run, tmp_path / "receipt.json", api,
                          clock=clock, sleep=clock.sleep, **kwargs)


def receipt(tmp_path):
    return json.loads((tmp_path / "receipt.json").read_text())


def test_plan_charges_creation_not_controller_start_and_includes_staging(run):
    plan = bg.plan_budget(run, NOW, observed_hourly_rate_usd=3)
    assert plan["pod_elapsed_hours"] == 2
    assert plan["estimated_pod_usd"] == 8  # ceiling, not the lower current rate
    assert plan["storage_elapsed_hours"] == 26
    assert plan["estimated_storage_usd"] == pytest.approx(0.52)
    assert plan["estimated_total_usd"] == pytest.approx(13.52)
    assert plan["deadline_at"] == "2026-10-14T06:00:00Z"
    assert not plan["should_stop"]


def test_budget_deadline_is_absolute_and_combines_pod_storage_and_prior(run):
    run.update(prior_spend_usd=10, pod_hourly_rate_ceiling_usd=3,
               storage_hourly_rate_usd=1, controller_deadline_at="2026-10-20T00:00:00Z")
    # At creation: $10 prior + 24 storage hours. Remaining $56 / $4/h = 14h.
    first = bg.plan_budget(run, NOW)
    later = bg.plan_budget(run, NOW + timedelta(hours=4))
    assert first["deadline_at"] == later["deadline_at"] == "2026-10-14T00:00:00Z"
    exact = bg.plan_budget(run, bg.utc_time(first["deadline_at"]))
    assert exact["estimated_total_usd"] == 90
    assert exact["should_stop"] and set(exact["reasons"]) == {"deadline", "spend_threshold"}


def test_expired_controller_deadline_stops_below_spend_threshold(run, tmp_path):
    run["controller_deadline_at"] = bg.iso(NOW)
    api = FakeAPI([pod(run), pod(run, "EXITED", 0)])
    guard = guard_for(run, tmp_path, api)
    assert guard.execute(watch=True) == 0
    saved = receipt(tmp_path)
    assert saved["stop_verified"] and saved["plan"]["estimated_total_usd"] < 90
    assert "deadline" in saved["stop_reasons"]
    assert api.calls == [("GET", "biel-pod"), ("STOP", "biel-pod"), ("GET", "biel-pod")]


def test_default_check_is_read_only_even_when_spend_already_exceeded(run, tmp_path):
    run["prior_spend_usd"] = 100
    api = FakeAPI([pod(run)])
    guard = guard_for(run, tmp_path, api)
    assert guard.execute() == 2
    assert api.calls == [("GET", "biel-pod")]
    assert receipt(tmp_path)["status"] == "stop_required"
    assert not receipt(tmp_path)["stop_verified"]


def test_poll_window_stops_early_and_polls_at_most_thirty_seconds(run, tmp_path):
    run["controller_deadline_at"] = bg.iso(NOW + timedelta(seconds=60))
    clock = Clock()
    api = FakeAPI([pod(run), pod(run), pod(run, "EXITED", 0)])
    assert guard_for(run, tmp_path, api, clock).execute(watch=True) == 0
    assert clock.sleeps == [30]
    assert clock.now < bg.utc_time(run["controller_deadline_at"])
    assert "deadline_within_poll_window" in receipt(tmp_path)["stop_reasons"]


def test_resume_does_not_reset_deadline_spend_or_controller_epoch(run, tmp_path):
    first = guard_for(run, tmp_path, FakeAPI([pod(run)]))
    assert first.execute() == 0
    original = receipt(tmp_path)
    second = guard_for(run, tmp_path, FakeAPI([pod(run)]), Clock(NOW + timedelta(hours=1)))
    assert second.execute() == 0
    resumed = receipt(tmp_path)
    assert resumed["deadline_at"] == original["deadline_at"]
    assert resumed["first_observed_at"] == original["first_observed_at"]
    assert resumed["binding"]["controller_started_at"] == original["binding"]["controller_started_at"]
    assert resumed["plan"]["pod_elapsed_hours"] == 3
    assert resumed["max_estimated_total_usd"] > original["max_estimated_total_usd"]


@pytest.mark.parametrize("field,value", [
    ("controller_started_at", "2026-10-13T12:00:00Z"),
    ("controller_deadline_at", "2026-10-15T06:00:00Z"),
    ("createdAt", "2026-10-13T11:00:00Z"),
    ("prior_spend_usd", 0), ("pod_id", "someone-elses-pod"),
])
def test_changed_binding_refused_without_api_or_receipt_overwrite(run, tmp_path, field, value):
    assert guard_for(run, tmp_path, FakeAPI([pod(run)])).execute() == 0
    original_bytes = (tmp_path / "receipt.json").read_bytes()
    changed = dict(run, **{field: value})
    api = FakeAPI([pod(changed)])
    with pytest.raises(bg.GuardError, match="binding/schema"):
        guard_for(changed, tmp_path, api)
    assert not api.calls
    assert (tmp_path / "receipt.json").read_bytes() == original_bytes


@pytest.mark.parametrize("change", [
    {"id": "unrelated-pod"}, {"name": "other-work"},
    {"createdAt": "2026-10-13T10:00:01Z"}, {"createdAt": None},
    {"mounts": {"network": [{"volumeId": "unrelated-volume", "path": "/workspace"}]}},
    {"mounts": {"network": [{"volumeId": "biel-volume", "path": "/different"}]}},
    {"mounts": {"network": []}}, {"cluster": {"id": "shared-cluster"}},
])
def test_wrong_identity_refuses_even_over_budget(run, tmp_path, change):
    run["prior_spend_usd"] = 95
    wrong = dict(pod(run), **change)
    api = FakeAPI([wrong])
    assert guard_for(run, tmp_path, api).execute(watch=True) == 1
    assert api.calls == [("GET", "biel-pod")]
    assert receipt(tmp_path)["status"] == "identity_refused"
    assert not receipt(tmp_path)["stop_verified"]


def test_wrong_identity_during_verification_prevents_further_stops(run, tmp_path):
    run["prior_spend_usd"] = 90
    api = FakeAPI([pod(run), dict(pod(run), id="other-pod")])
    assert guard_for(run, tmp_path, api).execute(watch=True) == 1
    assert len(api.calls) == 3
    assert receipt(tmp_path)["status"] == "identity_refused"


@pytest.mark.parametrize("post_error", [None, bg.APIError("SECRET not to be logged")])
def test_acknowledged_or_failing_stop_never_means_success(run, tmp_path, post_error):
    run["prior_spend_usd"] = 90
    api = FakeAPI([pod(run)], post_error)
    assert guard_for(run, tmp_path, api).execute(watch=True) == 1
    assert api.calls.count(("STOP", "biel-pod")) == bg.STOP_ATTEMPTS
    assert api.calls.count(("GET", "biel-pod")) == 1 + bg.STOP_ATTEMPTS * bg.VERIFICATIONS_PER_ATTEMPT
    saved = receipt(tmp_path)
    assert saved["status"] == "stop_unverified" and not saved["stop_verified"]
    assert saved["had_errors"]
    assert "SECRET" not in (tmp_path / "receipt.json").read_text()


@pytest.mark.parametrize("status,cost", [("EXITED", 0.01), ("RUNNING", 0), ("ERROR", 0)])
def test_verification_requires_terminal_state_and_exact_zero_cost(run, tmp_path, status, cost):
    run["prior_spend_usd"] = 90
    api = FakeAPI([pod(run), pod(run, status, cost)])
    assert guard_for(run, tmp_path, api).execute(watch=True) == 1
    assert receipt(tmp_path)["status"] == "stop_unverified"


@pytest.mark.parametrize("status", ["EXITED", "TERMINATED"])
def test_already_exited_is_idempotent_but_resume_requires_fresh_get(run, tmp_path, status):
    api = FakeAPI([pod(run, status, 0)])
    assert guard_for(run, tmp_path, api).execute(watch=True) == 0
    assert guard_for(run, tmp_path, api).execute(watch=True) == 0
    assert api.calls == [("GET", "biel-pod"), ("GET", "biel-pod")]
    saved = receipt(tmp_path)
    assert saved["stop_verified"]
    assert saved["plan"]["estimated_storage_usd"] > 0
    assert saved["plan"]["estimated_pod_usd"] == 8  # zero current rate never erases history


def test_verified_stop_after_post_error_preserves_error_and_nonzero_exit(run, tmp_path):
    run["prior_spend_usd"] = 90
    api = FakeAPI([pod(run), pod(run, "EXITED", 0)], bg.APIError("lost POST response"))
    assert guard_for(run, tmp_path, api).execute(watch=True) == 1
    saved = receipt(tmp_path)
    assert saved["stop_verified"] and saved["had_errors"]
    assert saved["status"] == "stopped_verified_with_errors"
    assert "stop_api_failed" in saved["errors"]


def test_read_failure_stops_only_bound_pod_and_retains_existing_receipt_history(run, tmp_path):
    first = guard_for(run, tmp_path, FakeAPI([pod(run)]))
    assert first.execute() == 0
    original = receipt(tmp_path)
    api = FakeAPI([bg.APIError("SECRET timeout"), pod(run, "EXITED", 0)])
    assert guard_for(run, tmp_path, api, Clock(NOW + timedelta(hours=1))).execute(watch=True) == 1
    saved = receipt(tmp_path)
    assert api.calls == [("GET", "biel-pod"), ("STOP", "biel-pod"), ("GET", "biel-pod")]
    assert saved["binding"] == original["binding"] and saved["deadline_at"] == original["deadline_at"]
    assert saved["max_estimated_total_usd"] >= original["max_estimated_total_usd"]
    assert "api_read_failed" in saved["errors"] and saved["stop_verified"]
    assert "SECRET" not in (tmp_path / "receipt.json").read_text()
    # Restart must not launder the failure indication.
    assert guard_for(run, tmp_path, FakeAPI([pod(run, "EXITED", 0)])).execute() == 1
    assert receipt(tmp_path)["had_errors"]


def test_first_read_failure_emergency_stop_and_404_never_verify_success(run, tmp_path):
    api = FakeAPI([bg.APIError("HTTP 404")])
    assert guard_for(run, tmp_path, api).execute(watch=True) == 1
    assert api.calls.count(("STOP", "biel-pod")) == bg.STOP_ATTEMPTS
    assert receipt(tmp_path)["status"] == "stop_unverified"


def test_check_read_failure_is_read_only(run, tmp_path):
    api = FakeAPI([bg.APIError("cannot read")])
    assert guard_for(run, tmp_path, api).execute() == 1
    assert api.calls == [("GET", "biel-pod")]
    assert receipt(tmp_path)["status"] == "api_read_failed"


def test_high_observed_rate_stops_and_high_water_survives_restart(run, tmp_path):
    api = FakeAPI([pod(run, cost=8), pod(run, "EXITED", 0)])
    assert guard_for(run, tmp_path, api).execute(watch=True) == 0
    saved = receipt(tmp_path)
    assert "hourly_rate_above_ceiling" in saved["stop_reasons"]
    assert saved["plan"]["estimated_pod_usd"] == 16
    deadline = saved["deadline_at"]
    resumed = FakeAPI([pod(run, cost=1), pod(run, "EXITED", 0)])
    assert guard_for(run, tmp_path, resumed).execute(watch=True) == 0
    assert ("STOP", "biel-pod") in resumed.calls
    assert receipt(tmp_path)["deadline_at"] == deadline
    assert receipt(tmp_path)["highest_observed_hourly_rate_usd"] == 8


@pytest.mark.parametrize("filename,reason", [
    ("training_complete.json", "training_complete"), ("budget_stop.trigger", "trigger_file"),
])
def test_workspace_marker_stops_early(run, tmp_path, filename, reason):
    run["workspace_root"] = str(tmp_path)
    (tmp_path / filename).write_text("{}")
    api = FakeAPI([pod(run), pod(run, "EXITED", 0)])
    assert guard_for(run, tmp_path, api).execute(watch=True) == 0
    assert reason in receipt(tmp_path)["stop_reasons"]


def test_marker_outside_workspace_is_not_consulted(run, tmp_path):
    root = tmp_path / "owned"
    root.mkdir()
    run["workspace_root"] = str(root)
    (tmp_path / "training_complete.json").write_text("{}")
    api = FakeAPI([pod(run)])
    assert guard_for(run, tmp_path, api).execute() == 0
    assert not receipt(tmp_path)["current_stop_reasons"]


def test_escaping_marker_symlink_fails_closed_without_reading_contents(run, tmp_path):
    root = tmp_path / "owned"
    root.mkdir()
    run["workspace_root"] = str(root)
    secret = tmp_path / "secret"
    secret.write_text("do-not-read")
    (root / "training_complete.json").symlink_to(secret)
    api = FakeAPI([pod(run), pod(run, "EXITED", 0)])
    assert guard_for(run, tmp_path, api).execute(watch=True) == 1
    assert "marker_read_failed" in receipt(tmp_path)["errors"]
    assert "do-not-read" not in (tmp_path / "receipt.json").read_text()


def test_shared_unrelated_resources_are_untouched(run, tmp_path):
    run["prior_spend_usd"] = 90
    resources = {"biel-pod": pod(run), "other-pod": dict(pod(run), id="other-pod"),
                 "biel-volume": {"retained": True}, "other-volume": {"retained": True}}
    before = deepcopy(resources)
    class ResourceAPI:
        def __init__(self):
            self.calls = []

        def get_pod(self, pod_id):
            self.calls.append(("GET", pod_id))
            return deepcopy(resources[pod_id])

        def stop_pod(self, pod_id):
            self.calls.append(("STOP", pod_id))
            resources[pod_id].update(status="EXITED", cost=0)

    api = ResourceAPI()
    assert guard_for(run, tmp_path, api).execute(watch=True) == 0
    assert all(resource == "biel-pod" for _, resource in api.calls)
    assert {method for method, _ in api.calls} == {"GET", "STOP"}
    assert resources["biel-pod"]["status"] == "EXITED"
    for resource in ("other-pod", "biel-volume", "other-volume"):
        assert resources[resource] == before[resource]


def test_clock_rollback_never_decreases_spend_or_extends_deadline(run, tmp_path):
    assert guard_for(run, tmp_path, FakeAPI([pod(run)]), Clock(NOW + timedelta(hours=2))).execute() == 0
    old = receipt(tmp_path)
    api = FakeAPI([pod(run), pod(run, "EXITED", 0)])
    assert guard_for(run, tmp_path, api).execute(watch=True) == 1
    saved = receipt(tmp_path)
    assert saved["max_estimated_total_usd"] >= old["max_estimated_total_usd"]
    assert saved["deadline_at"] == old["deadline_at"]
    assert "clock_regressed" in saved["errors"]


def test_atomic_write_failure_preserves_saved_receipt(run, tmp_path, monkeypatch):
    assert guard_for(run, tmp_path, FakeAPI([pod(run)])).execute() == 0
    before = (tmp_path / "receipt.json").read_bytes()
    monkeypatch.setattr(bg.os, "replace", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError):
        bg.atomic_receipt(tmp_path / "receipt.json", {"new": "incomplete"})
    assert (tmp_path / "receipt.json").read_bytes() == before


@pytest.mark.parametrize("bad_contents", ["{truncated", "{}", '{"version":1,"version":2}'])
def test_corrupt_receipt_is_preserved_and_no_api_access(run, tmp_path, bad_contents):
    path = tmp_path / "receipt.json"
    path.write_text(bad_contents)
    api = FakeAPI([pod(run)])
    with pytest.raises(bg.GuardError):
        guard_for(run, tmp_path, api)
    assert path.read_text() == bad_contents
    assert not api.calls


def test_stop_request_is_persisted_before_post(run, tmp_path):
    run["prior_spend_usd"] = 90
    api = FakeAPI([pod(run), pod(run, "EXITED", 0)])
    def check_latch(pod_id):
        saved = receipt(tmp_path)
        assert pod_id == run["pod_id"]
        assert saved["stop_requested"] and not saved["stop_verified"]
        assert saved["status"] == "stop_pending_verification"
    api.stop_pod = Mock(side_effect=check_latch)
    assert guard_for(run, tmp_path, api).execute(watch=True) == 0
    api.stop_pod.assert_called_once_with(run["pod_id"])


def test_receipt_cannot_overwrite_marker(run, tmp_path):
    run.update(workspace_root=str(tmp_path), trigger_file="receipt.json")
    with pytest.raises(bg.GuardError, match="overwrite"):
        guard_for(run, tmp_path, FakeAPI([pod(run)]))


def test_receipt_failure_does_not_prevent_bound_emergency_stop(run, tmp_path, monkeypatch):
    assert guard_for(run, tmp_path, FakeAPI([pod(run)])).execute() == 0
    before = (tmp_path / "receipt.json").read_bytes()
    api = FakeAPI([pod(run), pod(run, "EXITED", 0)])
    guard = guard_for(run, tmp_path, api)
    monkeypatch.setattr(bg, "atomic_receipt", Mock(side_effect=OSError("disk full")))
    assert guard.execute(watch=True) == 1
    assert ("STOP", "biel-pod") in api.calls
    assert guard.state["status"] == "stopped_verified_with_errors"
    assert (tmp_path / "receipt.json").read_bytes() == before


@pytest.mark.parametrize("cost", [None, "0", -1, float("nan"), float("inf"), True])
def test_invalid_live_cost_fails_closed(run, tmp_path, cost):
    api = FakeAPI([pod(run, cost=cost), pod(run, "EXITED", 0)])
    assert guard_for(run, tmp_path, api).execute(watch=True) == 1
    assert "api_read_failed" in receipt(tmp_path)["errors"]
    assert receipt(tmp_path)["stop_verified"]


@pytest.mark.parametrize("change", [
    {"max_total_usd": 101}, {"stop_at_usd": 91}, {"stop_at_usd": 100},
    {"prior_spend_usd": -1}, {"prior_spend_usd": float("nan")},
    {"storage_hourly_rate_usd": float("inf")}, {"pod_hourly_rate_ceiling_usd": 0},
    {"pod_id": "../unrelated"}, {"createdAt": "2026-10-13T10:00:00"},
    {"training_complete_file": "../outside"}, {"api_key": "must not be copied"},
])
def test_invalid_binding_refused(run, change):
    with pytest.raises(bg.GuardError):
        bg.validate_run(dict(run, **change))


@pytest.mark.parametrize("poll", [0, -1, 30.01, float("nan"), float("inf")])
def test_invalid_poll_interval_refused(run, tmp_path, poll):
    api = FakeAPI([pod(run)])
    with pytest.raises(bg.GuardError):
        guard_for(run, tmp_path, api, poll_seconds=poll)
    assert not api.calls


def test_secure_key_file_never_echoes_contents(tmp_path):
    keyfile = tmp_path / "key"
    keyfile.write_text("sensitive-test-key\n")
    keyfile.chmod(0o600)
    assert bg.read_api_key(keyfile) == "sensitive-test-key"
    keyfile.chmod(0o644)
    with pytest.raises(bg.GuardError, match="mode 0600") as error:
        bg.read_api_key(keyfile)
    assert "sensitive-test-key" not in str(error.value)
    keyfile.chmod(0o600)
    link = tmp_path / "key-link"
    link.symlink_to(keyfile)
    with pytest.raises(bg.GuardError):
        bg.read_api_key(link)


class Response(io.BytesIO):
    status = 200


@pytest.mark.parametrize("wrapped", [False, True])
def test_rest_v2_direct_and_wrapped_pod_and_exact_stop_method(run, wrapped):
    data = pod(run)
    client = bg.RunpodAPI("test-secret-key")
    client._opener = Mock()
    client._opener.open.side_effect = [Response(json.dumps({"pod": data} if wrapped else data).encode()), Response(b"")]
    assert client.get_pod("biel-pod") == data
    assert client.stop_pod("biel-pod") is None
    get_request, stop_request = [call.args[0] for call in client._opener.open.call_args_list]
    assert get_request.full_url == "https://api.runpod.io/v2/pods/biel-pod"
    assert get_request.method == "GET" and get_request.data is None
    assert stop_request.full_url == "https://api.runpod.io/v2/pods/biel-pod/action"
    assert stop_request.method == "POST" and json.loads(stop_request.data) == {"action": "stop"}
    assert all(call.kwargs["timeout"] == bg.API_TIMEOUT_SECONDS for call in client._opener.open.call_args_list)


def test_http_error_and_redirects_do_not_expose_key():
    client = bg.RunpodAPI("test-secret-key")
    client._opener = Mock()
    client._opener.open.side_effect = urllib.error.HTTPError(
        "https://api.runpod.io/v2/pods/biel-pod", 403, "test-secret-key", {}, None)
    with pytest.raises(bg.APIError) as error:
        client.get_pod("biel-pod")
    assert str(error.value) == "HTTP 403"
    assert bg.NoRedirect().redirect_request(None, None, 302, "", {}, "https://elsewhere") is None


def test_no_secret_api_fields_in_receipt(run, tmp_path):
    api = FakeAPI([pod(run)])
    assert guard_for(run, tmp_path, api).execute() == 0
    raw = (tmp_path / "receipt.json").read_text()
    assert "must-never-reach-receipt" not in raw
    assert '"env"' not in raw and '"Authorization"' not in raw and '"api_key"' not in raw


def test_cli_plan_needs_no_key_or_api_or_receipt(run, tmp_path, monkeypatch, capsys):
    run_file = tmp_path / "run.json"
    run_file.write_text(json.dumps(run))
    monkeypatch.setattr(bg, "utc_now", lambda: NOW)
    monkeypatch.setattr(bg, "read_api_key", Mock(side_effect=AssertionError("offline plan loaded a key")))
    monkeypatch.setattr(bg, "RunpodAPI", Mock(side_effect=AssertionError("offline plan constructed API")))
    assert bg.main(["--run", str(run_file), "--plan"]) == 0
    assert json.loads(capsys.readouterr().out)["estimated_total_usd"] == pytest.approx(13.52)
    assert not (tmp_path / "receipt.json").exists()


def test_cli_defaults_to_check_and_does_not_stop(run, tmp_path, monkeypatch):
    run["prior_spend_usd"] = 90
    run_file, keyfile = tmp_path / "run.json", tmp_path / "key"
    run_file.write_text(json.dumps(run))
    keyfile.write_text("test-secret-key")
    keyfile.chmod(0o600)
    # BudgetGuard's default clock is bound at definition time; inject the clock
    # through a factory rather than depending on the wall time of the test run.
    original = bg.BudgetGuard
    monkeypatch.setattr(bg, "BudgetGuard", lambda *args: original(*args, clock=Clock(), sleep=lambda _: None))
    api = FakeAPI([pod(run)])
    monkeypatch.setattr(bg, "RunpodAPI", lambda key: api)
    assert bg.main(["--run", str(run_file), "--receipt", str(tmp_path / "receipt.json"),
                    "--api-key-file", str(keyfile)]) == 2
    assert api.calls == [("GET", "biel-pod")]
    assert "test-secret-key" not in (tmp_path / "receipt.json").read_text()
