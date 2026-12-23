"""Bounded passive resource observations; never a job-admission or launch service.

Five-minute samples miss shorter peaks. Idle samples are not guaranteed available
compute, and HTTP success alone does not certify correct application inference.
Duration is a soft loop deadline: a slow filesystem operation may extend it.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
import urllib.request

HEALTH = {
    "landscape_summary": "http://127.0.0.1:8770/api/summary",
    "biel_ready": "http://127.0.0.1:8786/api/biel/v1/ready",
    "predictor_status": "http://127.0.0.1:8773/api/predictor/status",
}
MAX_LOG_BYTES = 16 * 1024**2


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def mounted_disks(text):
    """Bind mounted data volumes, avoiding a missing mount's root filesystem."""
    out = []
    for line in text.splitlines():
        fields = line.split()
        mount = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4])
        if mount.startswith("/media/jubooz/"):
            out.append({"path": mount, "major_minor": fields[2]})
    return out


def disk_counters(text, volumes):
    wanted = {v["major_minor"] for v in volumes}
    out = {}
    for line in text.splitlines():
        f = line.split()
        key = f"{f[0]}:{f[1]}"
        if key in wanted:
            out[key] = {"device": f[2], "read_bytes": int(f[5]) * 512,
                        "write_bytes": int(f[9]) * 512, "io_ms": int(f[12]),
                        "weighted_io_ms": int(f[13])}
    return out


def cpu_ticks(text):
    first = text.splitlines()[0].split()
    if first[0] != "cpu" or len(first) < 9:
        raise ValueError("unrecognized aggregate CPU counters")
    fields = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")
    return dict(zip(fields, map(int, first[1:9])))  # guest already included in user/nice


def output_volume_matches(output, device, mount):
    """Do not continue writing through a missing or replaced output mount."""
    try:
        current = mounted_disks(Path("/proc/self/mountinfo").read_text())
        return mount in current and output.stat().st_dev == device
    except OSError:
        return False


def command_csv(args, fields):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=10)
        if p.returncode:
            return {"status": "unavailable", "exit_code": p.returncode}
        rows = list(csv.reader(io.StringIO(p.stdout), skipinitialspace=True))
        if any(len(r) != len(fields) for r in rows):
            return {"status": "invalid_columns"}
        return {"status": "observed", "rows": [dict(zip(fields, r)) for r in rows]}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"status": "unavailable", "error_type": type(e).__name__}


def snapshot(volumes):
    started = time.monotonic()
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        f = line.split()
        if f[0].rstrip(":") in {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}:
            mem[f[0].rstrip(":")] = int(f[1]) * 1024
    current = {x["path"]: x["major_minor"] for x in mounted_disks(Path("/proc/self/mountinfo").read_text())}
    disks = []
    for v in volumes:
        entry = dict(v)
        try:
            if current.get(v["path"]) != v["major_minor"]:
                raise ValueError("mount missing or device changed")
            fs = os.statvfs(v["path"])
            entry.update(status="observed", available_bytes=fs.f_bavail * fs.f_frsize,
                         total_bytes=fs.f_blocks * fs.f_frsize)
        except (OSError, ValueError) as e:
            entry.update(status="unavailable", error_type=type(e).__name__)
        disks.append(entry)
    fields = ["index", "uuid", "pci.bus_id", "name", "memory.total", "memory.used",
              "utilization.gpu", "temperature.gpu", "power.draw"]
    gpu = command_csv(["nvidia-smi", "--query-gpu=" + ",".join(fields),
                       "--format=csv,noheader,nounits"], fields)
    apps = command_csv(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
                        "--format=csv,noheader,nounits"], ["uuid", "pid", "memory_MiB"])
    health = {}
    for name, url in HEALTH.items():
        t = time.monotonic()
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                body = response.read(512 * 1024 + 1)
                health[name] = {"http_status": response.status, "body_bytes_read": len(body),
                                "body_complete": len(body) <= 512 * 1024}
        except Exception as e:
            health[name] = {"status": "unavailable", "error_type": type(e).__name__}
        health[name]["seconds"] = time.monotonic() - t
    return {"at": utc(), "monotonic_seconds": time.monotonic(), "memory_bytes": mem,
            "cpu_ticks": cpu_ticks(Path("/proc/stat").read_text()), "loadavg": os.getloadavg(),
            "volumes": disks, "disk_counters": disk_counters(Path("/proc/diskstats").read_text(), volumes),
            "gpu": gpu, "compute_apps": apps, "service_reachability": health,
            "snapshot_seconds": time.monotonic() - started}


def run(output, duration, interval, floor):
    if not 0 < duration <= 72 * 3600 or not 60 <= interval <= 3600:
        raise ValueError("duration must be <=72 hours; interval must be 60–3600 seconds")
    if not math.isfinite(floor) or floor < 40 * 1024**3:
        raise ValueError("output floor must be finite and at least 40 GiB")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "observer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "manifest.json").exists():
            raise ValueError("existing observation generation; use a new output directory")
        source = Path(__file__).resolve()
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        volumes = mounted_disks(Path("/proc/self/mountinfo").read_text())
        output_mounts = [v for v in volumes if output.resolve().is_relative_to(v["path"])]
        if not output_mounts:
            raise ValueError("observation output must be on a mounted data volume")
        output_mount = max(output_mounts, key=lambda v: len(v["path"]))
        output_device = output.stat().st_dev
        fs = os.statvfs(output)
        if fs.f_bavail * fs.f_frsize < floor:
            raise ValueError("output volume is below the available-space floor")
        manifest = {"schema": "qualification.resource_observation.v1", "started_at": utc(),
                    "pid": os.getpid(), "process_start_ticks": Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19],
                    "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                    "source": str(source), "source_sha256": source_hash, "duration_seconds": duration,
                    "interval_seconds": interval, "output_floor_bytes": floor,
                    "output_mount": output_mount, "output_device": output_device,
                    "volumes": volumes, "gpu_units": "memory MiB, utilization percent, temperature C, power W",
                    "limits": ["Passive snapshots miss peaks and are not admission or a reservation.",
                               "HTTP success is reachability, not functional inference correctness.",
                               "No computation is launched, stopped or reconfigured by this observer.",
                               "Duration is a soft loop deadline, including a possible final snapshot."]}
        atomic_json(output / "manifest.json", manifest)
        stop = threading.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())
        started = time.monotonic()
        n = 0
        state = "running"
        reason = None
        with (output / "samples.jsonl").open("x") as log:
            try:
                while True:
                    if not output_volume_matches(output, output_device, output_mount):
                        raise RuntimeError("output_mount_missing_or_changed")
                    fs = os.statvfs(output)
                    if fs.f_bavail * fs.f_frsize < floor:
                        state, reason = "stopped", "output_volume_floor"
                        break
                    if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
                        state, reason = "stopped", "observer_source_changed"
                        break
                    sample = snapshot(volumes)
                    if not output_volume_matches(output, output_device, output_mount):
                        raise RuntimeError("output_mount_changed_during_snapshot")
                    record = json.dumps(sample, allow_nan=False) + "\n"
                    if log.tell() + len(record.encode()) > MAX_LOG_BYTES:
                        state, reason = "stopped", "bounded_log_limit"
                        break
                    log.write(record)
                    log.flush()
                    os.fsync(log.fileno())
                    n += 1
                    atomic_json(output / "status.json", {"state": state, "samples": n,
                        "last_at": sample["at"], "elapsed_seconds": time.monotonic() - started,
                        "pid": os.getpid(), "next_sample_after_seconds": interval})
                    left = duration - (time.monotonic() - started)
                    if left <= 0:
                        state = "complete"
                        break
                    if stop.wait(min(interval, left)):
                        state, reason = "interrupted", "signal"
                        break
            except Exception as e:
                state, reason = "failed", type(e).__name__
                raise
            finally:
                if output_volume_matches(output, output_device, output_mount):
                    atomic_json(output / "status.json", {"state": state, "reason": reason,
                        "samples": n, "updated_at": utc(), "elapsed_seconds": time.monotonic() - started})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--hours", type=float, default=48)
    p.add_argument("--interval", type=float, default=300)
    p.add_argument("--floor-gib", type=float, default=40)
    a = p.parse_args()
    if a.floor_gib < 40:
        p.error("floor must be at least 40 GiB")
    run(a.output, a.hours * 3600, a.interval, a.floor_gib * 1024**3)


if __name__ == "__main__":
    main()
