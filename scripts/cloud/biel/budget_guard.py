"""Independent, stdlib-only Biel Runpod spending watchdog. No provisioning.

Run binding (JSON; never put credentials here)::

    {
      "pod_id": "explicit-pod-id",
      "createdAt": "2026-10-13T10:00:00Z",
      "name": "biel-authorized-preparation",
      "max_total_usd": 100,
      "stop_at_usd": 90,
      "prior_spend_usd": 5,
      "pod_hourly_rate_ceiling_usd": 4,
      "storage_hourly_rate_usd": 0.02,
      "storage_started_at": "2026-10-12T10:00:00Z",
      "controller_started_at": "2026-10-13T10:05:00Z",
      "controller_deadline_at": "2026-10-14T06:00:00Z",
      "expected_volume_id": "explicit-volume-id",
      "expected_volume_mount_path": "/workspace",
      "workspace_root": "/workspace/biel",
      "training_complete_file": "training_complete.json",
      "trigger_file": "budget_stop.trigger"
    }

All fields through expected_volume_id are required. Remaining fields are
optional (mount path defaults to /workspace; the marker names default as above).
workspace_root must be an existing absolute directory visible to THIS guard.
Omit it when running locally without the on-pod workspace mounted/synchronized;
markers are then unavailable, but cost/time monitoring still works. Marker paths
are relative to that root and cannot escape it. Marker existence requests stop.

prior_spend_usd includes ALL other campaign costs, including staging compute and
previous pods. storage_hourly_rate_usd is the TOTAL storage rate, not per GB.
Storage is counted independently from storage_started_at; do not omit staging
storage (overlap with prior spend is conservative). No downtime is subtracted.
The ceiling, or a higher observed rate, is charged from POD CREATED time, never
from startedAt, runtime.uptime, or this controller's start. Keep the same run
binding and receipt on resumes; changing a binding is refused before API access.

--plan is offline and needs neither a key nor receipt. --check (the default)
reads only the bound pod and writes a local receipt; it NEVER stops anything.
Only explicit --watch permits POST {action: stop} on that pod. There are no list,
create, restart, delete, volume mutation, SSH, or training calls. Exit codes:
0 = healthy check / independently verified stop without errors; 1 = any failure
(including a verified stop after an API error); 2 = check says stop is required.

Receipts are atomically replaced, retain failure evidence and rate/spend high
water marks, and contain no API payloads or credentials. A directory advisory
lock prevents two processes using this receipt directory concurrently. A fresh
GET is required to verify EXITED/TERMINATED and cost == 0; 404 is NOT proof.
Storage can remain billable after stopping compute. All spending is an estimate,
not provider-side absolute budget enforcement. An external supervisor should
keep --watch alive; a guard on the stopped pod cannot monitor retained storage.

API schema checked 2026-10-13: https://api.runpod.io/v2/openapi.json
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import sys
import tempfile
import time
import urllib.error
import urllib.request


API_BASE = "https://api.runpod.io/v2"
API_TIMEOUT_SECONDS = 10
STOP_ATTEMPTS = 3
VERIFICATIONS_PER_ATTEMPT = 2
VERIFY_DELAY_SECONDS = 2
MAX_JSON_BYTES = 64 * 1024
TERMINAL_STATUSES = {"EXITED", "TERMINATED"}
POD_STATUSES = TERMINAL_STATUSES | {"RUNNING", "PROVISIONING", "STARTING", "ERROR"}
REQUIRED_FIELDS = {
    "pod_id", "createdAt", "name", "max_total_usd", "stop_at_usd",
    "prior_spend_usd", "pod_hourly_rate_ceiling_usd", "storage_hourly_rate_usd",
    "storage_started_at", "controller_started_at", "controller_deadline_at",
    "expected_volume_id",
}
OPTIONAL_FIELDS = {
    "expected_volume_mount_path", "workspace_root", "training_complete_file",
    "trigger_file",
}
ESTIMATE_NOTICE = (
    "Conservative elapsed-cost estimate, not provider-side absolute budget "
    "enforcement. Retained storage remains potentially billable after pod stop."
)


class GuardError(ValueError):
    """A local contract failure; messages must never include secret input."""


class IdentityError(GuardError):
    """The API returned a resource outside the immutable run binding."""


class APIError(Exception):
    """Sanitized API failure; never includes response bodies or headers."""


def utc_now():
    return datetime.now(timezone.utc)


def utc_time(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError):
        raise GuardError("timestamps must be ISO-8601 UTC") from None
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise GuardError("timestamps must include UTC Z or +00:00")
    return parsed.astimezone(timezone.utc)


def iso(value):
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GuardError("costs and intervals must be finite nonnegative numbers")
    try:
        result = float(value)
    except (ValueError, OverflowError):
        raise GuardError("costs and intervals must be finite nonnegative numbers") from None
    if not math.isfinite(result) or result < 0:
        raise GuardError("costs and intervals must be finite nonnegative numbers")
    return result


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value):
        raise GuardError("resource IDs must be explicit, single path components")
    return value


def validate_run(raw):
    """Canonical, credential-free binding. Pure: no files or API reads."""
    if not isinstance(raw, dict) or not REQUIRED_FIELDS <= raw.keys():
        raise GuardError("run JSON is missing required binding fields; see module help")
    if raw.keys() - REQUIRED_FIELDS - OPTIONAL_FIELDS:
        raise GuardError("run JSON contains unknown fields; never include credentials")
    run = dict(raw)
    for field in ("pod_id", "expected_volume_id"):
        run[field] = identifier(run[field])
    if (not isinstance(run["name"], str) or not run["name"].strip()
            or len(run["name"]) > 256 or any(ord(c) < 32 for c in run["name"])):
        raise GuardError("run name must be a nonempty printable string")
    for field in ("createdAt", "storage_started_at", "controller_started_at",
                  "controller_deadline_at"):
        run[field] = iso(utc_time(run[field]))
    for field in ("max_total_usd", "stop_at_usd", "prior_spend_usd",
                  "pod_hourly_rate_ceiling_usd", "storage_hourly_rate_usd"):
        run[field] = number(run[field])
    if not 0 < run["stop_at_usd"] <= 90 or not run["stop_at_usd"] < run["max_total_usd"] <= 100:
        raise GuardError("require 0 < stop_at_usd <= 90 and stop_at_usd < max_total_usd <= 100")
    if run["pod_hourly_rate_ceiling_usd"] <= 0:
        raise GuardError("pod hourly rate ceiling must be positive")
    if utc_time(run["storage_started_at"]) > utc_time(run["createdAt"]):
        raise GuardError("storage accounting must start no later than pod creation")
    if utc_time(run["controller_deadline_at"]) <= utc_time(run["controller_started_at"]):
        raise GuardError("controller deadline must follow its original start")
    mount = run.setdefault("expected_volume_mount_path", "/workspace")
    if not isinstance(mount, str) or not mount.startswith("/") or ".." in Path(mount).parts:
        raise GuardError("expected volume mount path must be absolute")
    root = run.setdefault("workspace_root", None)
    if root is not None and (not isinstance(root, str) or not Path(root).is_absolute()
                             or ".." in Path(root).parts):
        raise GuardError("workspace_root must be an absolute path")
    for field, default in (("training_complete_file", "training_complete.json"),
                           ("trigger_file", "budget_stop.trigger")):
        marker = run.setdefault(field, default)
        if (not isinstance(marker, str) or not marker or Path(marker).is_absolute()
                or ".." in Path(marker).parts or Path(marker) == Path(".")):
            raise GuardError("marker files must be relative paths inside workspace_root")
    return run


def plan_budget(run, now, observed_hourly_rate_usd=0):
    """Pure math: charge all elapsed time at max(ceiling, observed high water).

    The returned deadline is anchored to immutable creation/storage epochs. The
    caller can supply its persisted highest observed rate; a lower live rate
    never buys extra time. Future starts are errors, not zero-cost grace periods.
    """
    run = validate_run(run)
    now = utc_time(iso(now))
    created = utc_time(run["createdAt"])
    storage_start = utc_time(run["storage_started_at"])
    if max(created, storage_start, utc_time(run["controller_started_at"])) > now:
        raise GuardError("accounting/controller start is in the future")
    rate = max(run["pod_hourly_rate_ceiling_usd"], number(observed_hourly_rate_usd))
    storage_rate = run["storage_hourly_rate_usd"]
    pod_hours = (now - created).total_seconds() / 3600
    storage_hours = (now - storage_start).total_seconds() / 3600
    pod_cost, storage_cost = pod_hours * rate, storage_hours * storage_rate
    total = run["prior_spend_usd"] + pod_cost + storage_cost
    if not math.isfinite(total):
        raise GuardError("cost estimate overflow")
    already_at_creation = run["prior_spend_usd"] + (created - storage_start).total_seconds() / 3600 * storage_rate
    available = max(0.0, run["stop_at_usd"] - already_at_creation)
    # Cap at the explicitly authorized deadline before adding a timedelta, so
    # even a tiny positive hourly rate cannot overflow datetime.
    controller_deadline = utc_time(run["controller_deadline_at"])
    seconds = available / (rate + storage_rate) * 3600
    deadline = created + timedelta(seconds=min(seconds, max(0.0, (controller_deadline - created).total_seconds())))
    deadline = min(deadline, controller_deadline)
    reasons = []
    if total >= run["stop_at_usd"]:
        reasons.append("spend_threshold")
    if now >= deadline:
        reasons.append("deadline")
    if number(observed_hourly_rate_usd) > run["pod_hourly_rate_ceiling_usd"]:
        reasons.append("hourly_rate_above_ceiling")
    return {
        "estimated_total_usd": total, "estimated_pod_usd": pod_cost,
        "estimated_storage_usd": storage_cost, "prior_spend_usd": run["prior_spend_usd"],
        "pod_elapsed_hours": pod_hours, "storage_elapsed_hours": storage_hours,
        "accounting_hourly_rate_usd": rate, "deadline_at": iso(deadline),
        "should_stop": bool(reasons), "reasons": reasons, "notice": ESTIMATE_NOTICE,
    }


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise GuardError("duplicate JSON fields are not allowed")
            result[key] = value
        return result

    try:
        with Path(path).open("rb") as handle:
            data = handle.read(MAX_JSON_BYTES + 1)
        if len(data) > MAX_JSON_BYTES:
            raise GuardError("JSON file exceeds the small binding/receipt limit")
        return json.loads(data, object_pairs_hook=unique)
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise GuardError("cannot read valid binding/receipt JSON; existing file preserved") from None


def read_api_key(path):
    """Require an owned, regular, nonsymlink mode-0600 file. No env fallback."""
    fd = None
    try:
        fd = os.open(Path(path).expanduser(), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600 or info.st_uid != os.getuid():
            raise GuardError("API key file must be owned by this user, regular, and mode 0600")
        key = os.read(fd, 16385).decode("ascii").strip()
        if not key or len(key) > 16384 or any(not 33 <= ord(c) <= 126 for c in key):
            raise GuardError("API key file has invalid contents")
        return key
    except (OSError, UnicodeError):
        raise GuardError("cannot securely read API key file") from None
    finally:
        if fd is not None:
            os.close(fd)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward Authorization to a redirected host or endpoint.
        return None


class RunpodAPI:
    """Only the two operations permitted to this watchdog are exposed."""

    def __init__(self, api_key):
        self._key = api_key
        self._opener = urllib.request.build_opener(NoRedirect())

    def _request(self, pod_id, stop=False):
        path = "/pods/" + identifier(pod_id) + ("/action" if stop else "")
        request = urllib.request.Request(
            API_BASE + path, method="POST" if stop else "GET",
            data=b'{"action":"stop"}' if stop else None,
            headers={"Authorization": "Bearer " + self._key,
                     "Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with self._opener.open(request, timeout=API_TIMEOUT_SECONDS) as response:
                if not 200 <= response.status < 300:
                    raise APIError("unexpected HTTP status")
                if stop:
                    return None  # POST acknowledgement is never verification.
                data = response.read(1024 * 1024 + 1)
            if len(data) > 1024 * 1024:
                raise APIError("oversized pod response")
            pod = json.loads(data)
            if isinstance(pod, dict) and "pod" in pod:
                pod = pod["pod"]
            if not isinstance(pod, dict):
                raise APIError("invalid pod response")
            return pod
        except urllib.error.HTTPError as exc:
            raise APIError("HTTP " + str(exc.code)) from None
        except (OSError, ValueError, urllib.error.URLError):
            raise APIError("API transport or JSON failure") from None

    def get_pod(self, pod_id):
        return self._request(pod_id)

    def stop_pod(self, pod_id):
        return self._request(pod_id, stop=True)


def validate_identity(run, pod):
    """Refuse even the stop action when an observed identity does not match."""
    try:
        matches = (
            pod["id"] == run["pod_id"] and pod["name"] == run["name"]
            and utc_time(pod["createdAt"]) == utc_time(run["createdAt"])
        )
        mounts = pod["mounts"]
        network = mounts["network"]
        matches = matches and isinstance(network, list) and len(network) == 1
        matches = matches and network[0]["volumeId"] == run["expected_volume_id"]
        matches = matches and network[0]["path"] == run["expected_volume_mount_path"]
        matches = matches and not mounts.get("persistent") and not pod.get("cluster")
    except (KeyError, TypeError, IndexError, GuardError):
        matches = False
    if not matches:
        raise IdentityError("pod identity or volume does not match; no further actions permitted")


def pod_observation(run, pod):
    validate_identity(run, pod)
    if pod.get("status") not in POD_STATUSES:
        raise APIError("unrecognized pod status")
    try:
        cost = number(pod.get("cost"))
    except GuardError:
        raise APIError("missing or invalid current pod rate") from None
    # Deliberately do not retain env, SSH details, or any other API payload.
    return {"status": pod["status"], "cost_usd_per_hour": cost}


def stopped(observation):
    return observation["status"] in TERMINAL_STATUSES and observation["cost_usd_per_hour"] == 0


def marker_reasons(run):
    if run["workspace_root"] is None:
        return []
    root = Path(run["workspace_root"]).resolve(strict=True)
    if not root.is_dir():
        raise GuardError("marker workspace is not a directory")
    reasons = []
    for field, reason in (("training_complete_file", "training_complete"),
                          ("trigger_file", "trigger_file")):
        path = root / run[field]
        if not path.resolve().is_relative_to(root):
            raise GuardError("marker escaped the bound workspace")
        try:
            info = path.stat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(info.st_mode):
            raise GuardError("marker must be a regular file")
        reasons.append(reason)
    return reasons


def atomic_receipt(path, value):
    """On write failure the preceding complete receipt survives."""
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def receipt_lock(path):
    fd = os.open(Path(path).parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


class BudgetGuard:
    """Dependency-injected controller; importing this module does no IO."""

    def __init__(self, run, receipt, api, poll_seconds=30, clock=utc_now, sleep=time.sleep):
        self.run = validate_run(run)
        self.receipt = Path(receipt)
        self.api, self.clock, self.sleep = api, clock, sleep
        self.poll_seconds = number(poll_seconds)
        if not 0 < self.poll_seconds <= 30:
            raise GuardError("poll-seconds must be greater than zero and at most 30")
        now = clock()
        plan = plan_budget(self.run, now)
        self.state = {
            "version": 1, "binding": self.run, "first_observed_at": iso(now),
            "last_accounted_at": iso(now), "deadline_at": plan["deadline_at"],
            "highest_observed_hourly_rate_usd": 0.0, "max_estimated_total_usd": 0.0,
            "had_errors": False, "errors": {}, "stop_requested": False,
            "stop_verified": False, "stop_reasons": [], "stop_attempts": 0,
            "markers_available": self.run["workspace_root"] is not None,
            "notice": ESTIMATE_NOTICE, "status": "initialized",
        }
        if self.receipt.is_symlink():
            raise GuardError("receipt must not be a symlink")
        if self.run["workspace_root"] is not None:
            root = Path(self.run["workspace_root"])
            markers = {root / self.run[field] for field in ("training_complete_file", "trigger_file")}
            if self.receipt.resolve() in {path.resolve() for path in markers}:
                raise GuardError("receipt must not overwrite a completion or trigger marker")
        if self.receipt.exists():
            previous = read_json(self.receipt)
            # Never reset accounting, deadlines, a stop latch, or failure evidence.
            if (not isinstance(previous, dict) or previous.get("version") != 1
                    or previous.get("binding") != self.run
                    or not self.state.keys() <= previous.keys()):
                raise GuardError("receipt binding/schema differs; existing receipt preserved")
            try:
                number(previous["highest_observed_hourly_rate_usd"])
                number(previous["max_estimated_total_usd"])
                if utc_time(previous["first_observed_at"]) > utc_time(previous["last_accounted_at"]):
                    raise GuardError("invalid saved observation times")
                if utc_time(previous["deadline_at"]) > utc_time(plan["deadline_at"]):
                    raise GuardError("saved deadline would extend the authorized deadline")
                if (any(type(previous[field]) is not bool for field in
                        ("had_errors", "stop_requested", "stop_verified", "markers_available"))
                        or type(previous["stop_attempts"]) is not int or previous["stop_attempts"] < 0
                        or not isinstance(previous["errors"], dict)
                        or bool(previous["errors"]) != previous["had_errors"]
                        or not isinstance(previous["stop_reasons"], list)
                        or any(not isinstance(reason, str) for reason in previous["stop_reasons"])):
                    raise GuardError("invalid saved failure/stop evidence")
                for evidence in previous["errors"].values():
                    if (not isinstance(evidence, dict) or type(evidence["count"]) is not int
                            or evidence["count"] < 1
                            or utc_time(evidence["first_at"]) > utc_time(evidence["last_at"])):
                        raise GuardError("invalid saved error evidence")
            except (KeyError, TypeError):
                raise GuardError("invalid saved receipt; existing receipt preserved") from None
            self.state = previous
        # A stored verification is historical; every invocation needs a fresh GET.
        self.state["stop_verified"] = False

    def error(self, code):
        self.state["had_errors"] = True
        entry = self.state["errors"].setdefault(code, {"count": 0, "first_at": iso(self.clock())})
        entry["count"] += 1
        entry["last_at"] = iso(max(self.clock(), utc_time(entry.get("last_at", entry["first_at"]))))

    def save(self):
        try:
            atomic_receipt(self.receipt, self.state)
            return True
        except (OSError, ValueError):
            self.error("receipt_write_failed")
            # Never abandon an emergency stop because a local disk is full.
            print("budget guard: receipt write failed; prior receipt preserved", file=sys.stderr)
            return False

    def account(self, observation=None):
        now = self.clock()
        last = utc_time(self.state["last_accounted_at"])
        if now < last:
            self.error("clock_regressed")
            now = last
        self.state["last_accounted_at"] = iso(now)
        if observation is not None:
            self.state["observation"] = dict(observation, at=iso(now))
            self.state["highest_observed_hourly_rate_usd"] = max(
                self.state["highest_observed_hourly_rate_usd"], observation["cost_usd_per_hour"])
        plan = plan_budget(self.run, now, self.state["highest_observed_hourly_rate_usd"])
        self.state["deadline_at"] = iso(min(utc_time(self.state["deadline_at"]), utc_time(plan["deadline_at"])))
        self.state["max_estimated_total_usd"] = max(self.state["max_estimated_total_usd"], plan["estimated_total_usd"])
        plan["estimated_total_usd"] = self.state["max_estimated_total_usd"]
        plan["deadline_at"] = self.state["deadline_at"]
        if now >= utc_time(plan["deadline_at"]) and "deadline" not in plan["reasons"]:
            plan["reasons"].append("deadline")
        plan["should_stop"] = bool(plan["reasons"])
        self.state["plan"] = plan
        return plan

    def observe(self):
        return pod_observation(self.run, self.api.get_pod(self.run["pod_id"]))

    def finish_stopped(self):
        self.state["stop_verified"] = True
        self.state["status"] = "stopped_verified_with_errors" if self.state["had_errors"] else "stopped_verified"
        if not self.save():
            self.state["status"] = "stopped_verified_with_errors"
        return 1 if self.state["had_errors"] else 0

    def refuse_identity(self):
        self.error("identity_mismatch")
        self.state["stop_verified"] = False
        self.state["status"] = "identity_refused"
        self.save()
        return 1

    def stop_and_verify(self, reasons):
        self.state["stop_requested"] = True
        self.state["stop_verified"] = False
        self.state["stop_reasons"] = sorted(set(self.state["stop_reasons"] + reasons))
        for _ in range(STOP_ATTEMPTS):
            self.state["status"] = "stop_pending_verification"
            self.state["stop_attempts"] += 1
            self.save()  # persist the stop latch BEFORE the side effect
            try:
                self.api.stop_pod(self.run["pod_id"])
            except Exception:
                self.error("stop_api_failed")  # never serialize exception text
            for attempt in range(VERIFICATIONS_PER_ATTEMPT):
                if attempt:
                    self.sleep(VERIFY_DELAY_SECONDS)
                try:
                    observation = self.observe()
                except IdentityError:
                    return self.refuse_identity()
                except Exception:
                    self.error("verification_read_failed")
                    self.account()
                else:
                    self.account(observation)
                    if stopped(observation):
                        return self.finish_stopped()
                self.save()
            self.sleep(VERIFY_DELAY_SECONDS)
        self.error("stop_unverified")
        self.state["status"] = "stop_unverified"
        self.save()
        return 1

    def execute(self, watch=False):
        self.state["mode"] = "watch" if watch else "check"
        initial_save = self.save()
        try:
            while True:
                try:
                    observation = self.observe()
                except IdentityError:
                    return self.refuse_identity()
                except Exception:
                    self.error("api_read_failed")
                    self.account()
                    self.state["status"] = "api_read_failed"
                    self.save()
                    if watch:
                        # Identity is unavailable: the explicit immutable binding
                        # authorizes ONLY this pod's stop, never discovery/fallback.
                        return self.stop_and_verify(["api_read_failed"])
                    return 1
                plan = self.account(observation)
                if stopped(observation):
                    return self.finish_stopped()
                reasons = list(plan["reasons"])
                if self.state["stop_requested"]:
                    reasons.append("saved_stop_request")
                if self.state["had_errors"] or not initial_save:
                    reasons.append("guard_error")
                try:
                    reasons.extend(marker_reasons(self.run))
                except (OSError, GuardError, RuntimeError):
                    self.error("marker_read_failed")
                    reasons.append("marker_read_failed")
                remaining = (utc_time(self.state["deadline_at"]) - self.clock()).total_seconds()
                if remaining <= self.poll_seconds + API_TIMEOUT_SECONDS:
                    reasons.append("deadline_within_poll_window")
                self.state["current_stop_reasons"] = sorted(set(reasons))
                self.state["status"] = "stop_required" if reasons else "monitoring" if watch else "check_ok"
                if not self.save():
                    reasons.append("receipt_write_failed")
                if not watch:
                    return 1 if self.state["had_errors"] else 2 if reasons else 0
                if reasons:
                    return self.stop_and_verify(reasons)
                self.sleep(min(self.poll_seconds, max(0, remaining)))
        except KeyboardInterrupt:
            self.error("guard_interrupted")
            if watch:
                return self.stop_and_verify(["guard_interrupted"])
            self.state["status"] = "check_interrupted"
            self.save()
            return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--api-key-file", type=Path, default=Path("~/.config/runpod/biel_api_key"))
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--poll-seconds", type=float, default=30)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="one read-only API check (default)")
    mode.add_argument("--watch", action="store_true", help="monitor and stop ONLY the bound pod")
    mode.add_argument("--plan", action="store_true", help="offline cost/deadline calculation; no API or receipt writes")
    args = parser.parse_args(argv)
    previous_handler = None
    try:
        run = validate_run(read_json(args.run))
        if not 0 < number(args.poll_seconds) <= 30:
            raise GuardError("poll-seconds must be greater than zero and at most 30")
        if args.plan:
            print(json.dumps(plan_budget(run, utc_now()), indent=2, allow_nan=False))
            return 0
        if args.receipt is None:
            raise GuardError("--receipt is required for --check and --watch")
        protected = {args.run.resolve(), args.api_key_file.expanduser().resolve()}
        if args.receipt.resolve() in protected:
            raise GuardError("receipt must not overwrite the run binding or credential file")
        with receipt_lock(args.receipt):
            # Validate persisted binding BEFORE loading credentials or calling API.
            guard = BudgetGuard(run, args.receipt, None, args.poll_seconds)
            guard.api = RunpodAPI(read_api_key(args.api_key_file))
            if args.watch:
                def interrupted(signum, frame):
                    raise KeyboardInterrupt
                previous_handler = signal.signal(signal.SIGTERM, interrupted)
            code = guard.execute(watch=args.watch)
            print(json.dumps({"status": guard.state["status"], "stop_verified": guard.state["stop_verified"],
                              "had_errors": guard.state["had_errors"], "notice": ESTIMATE_NOTICE}))
            return code
    except GuardError as exc:
        print("budget guard: " + str(exc), file=sys.stderr)
        return 1
    except (OSError, KeyboardInterrupt):
        print("budget guard: local IO, lock or interruption failure; stop NOT verified", file=sys.stderr)
        return 1
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGTERM, previous_handler)


if __name__ == "__main__":
    sys.exit(main())
