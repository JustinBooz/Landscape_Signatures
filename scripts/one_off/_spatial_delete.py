#!/usr/bin/env python
"""_spatial_delete — the spatial leg's artifacts (user 2026-09-21 21:31: "lets remove the spatial arm artifacts for now both locally and from euler"), from the doubly verified manifest of workflow wf_4b25dd54-1b1. Same guards as _tier1_delete.py (allowed roots, protected patterns, kind/size/open-handle re-check). Derived from _tier1_delete.py.
manifest built by the execution-time re-check (workflow wf_4cdcf1e3-2b2): only entries that the expanding agent listed AND
the independent confirmer approved. Every entry is re-checked here, immediately before removal:
  * inside an allowed root, and matching none of the protected patterns;
  * lstat kind equals the manifest kind (a symlink is unlinked, never followed; a directory is never a symlink);
  * apparent size within 10 % (or 1 MB) of the manifest's bytes, else SKIPPED and reported;
  * no running process has a file under it open (scan of /proc/*/fd).
Logs every action to v2_data/logs/spatial_delete.log. Usage: python _tier1_delete.py MANIFEST.json [--dry-run]
"""
import json, os, shutil, sys, time

LOG = "/home/jubooz/landscape_signatures/v2_data/logs/spatial_delete.log"
ALLOWED = ("/home/jubooz/landscape_signatures/v2/spatial/", "/home/jubooz/landscape_signatures/v2_data/logs/", "/home/jubooz/landscape_signatures/graph_pipeline/outputs_synthetic/spatial_record_battery", "/media/jubooz/DISK_2/landscape_signatures/spatial", "/media/jubooz/DISK_3/v2_spatial")
PROTECTED = ("_conv/", "s0_conv", "hf_cache_main", "/Shards", "/v1/", "/webapp/", "/.git", "SPATIAL_ANALYSIS_DESIGN_DRAFT",
             "_hold_native", "training_data_v2_", "manifest.parquet", "42d4ae94d68d", "/regional_atoms/",
             "_random", "/models/weights", "/tools/", "/config/", "/scripts/", ".md", "MARKER", ".marker", "summary")


def say(m):
    line = f"[spatial-delete {time.strftime('%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def apparent_bytes(p):
    st = os.lstat(p)
    if not os.path.isdir(p) or os.path.islink(p):
        return st.st_size
    tot = 0
    for root, dirs, files in os.walk(p, followlinks=False):
        for n in files:
            try:
                tot += os.lstat(os.path.join(root, n)).st_size
            except FileNotFoundError:
                pass
    return tot


def open_by_process(p):
    real = os.path.realpath(p) if not os.path.islink(p) else os.path.abspath(p)
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        d = f"/proc/{pid}/fd"
        try:
            for fd in os.listdir(d):
                try:
                    t = os.readlink(os.path.join(d, fd))
                except OSError:
                    continue
                if t == real or t.startswith(real.rstrip("/") + "/"):
                    return f"pid {pid} holds {t}"
        except (PermissionError, FileNotFoundError):
            continue
    return None


def main():
    man = json.load(open(sys.argv[1])); dry = "--dry-run" in sys.argv
    say(f"=== start ({'DRY RUN' if dry else 'LIVE'}): {len(man)} entries from {sys.argv[1]} ===")
    freed = 0; skipped = []
    for e in man:
        p, kind, exp = e["path"], e["kind"], float(e["bytes"])
        if not p.startswith(ALLOWED):
            skipped.append((p, "outside allowed roots")); continue
        if any(x in p for x in PROTECTED):
            skipped.append((p, "matches a protected pattern")); continue
        if "conv_m" in p and "_seed1_" not in p and "_seed2_" not in p:   # converged seed-0 files are never deleted
            skipped.append((p, "converged seed-0 file")); continue
        if "embeddings_normed" in p and "/outputs_synthetic" not in p:   # corpus embeddings are never deleted (synthetic test data may be)
            skipped.append((p, "corpus embeddings")); continue
        if not os.path.lexists(p):
            skipped.append((p, "absent")); continue
        is_link = os.path.islink(p)
        actual_kind = "symlink" if is_link else ("dir" if os.path.isdir(p) else "file")
        if actual_kind != kind:
            skipped.append((p, f"kind {actual_kind} != manifest {kind}")); continue
        b = apparent_bytes(p)
        if kind != "symlink" and abs(b - exp) > max(0.10 * exp, 1e6):
            skipped.append((p, f"size {b:,} != manifest {exp:,.0f}")); continue
        holder = open_by_process(p)
        if holder:
            skipped.append((p, f"open: {holder}")); continue
        if dry:
            say(f"would remove {kind} {p} ({b / 1e9:.2f} GB)"); freed += b; continue
        if kind == "dir":
            shutil.rmtree(p)
        else:
            os.unlink(p)
        freed += b
        say(f"removed {kind} {p} ({b / 1e9:.2f} GB)")
    for p, why in skipped:
        say(f"SKIPPED {p}: {why}")
    say(f"=== done: {'would free' if dry else 'freed'} {freed / 1e9:,.1f} GB; {len(skipped)} skipped ===")


if __name__ == "__main__":
    main()
