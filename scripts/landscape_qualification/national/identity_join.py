"""Disk-backed city identity/protection ledger, metadata only and closed to features.

Default CLI mode is preflight (footers, stats and policy metadata only). `run`
requires a reviewed, source-bound admission JSON; it is never launched by tests.
No production Store is instantiated and no confirmation-opening function called.
"""
from __future__ import annotations

import argparse
import ast
from bisect import bisect_left
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sqlite3
import stat
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq
from scripts.landscape_qualification.national import identity_audit as A

VERSION = "qualification_identity_join_v3"
OUTPUT_CAP = 3 << 30
RECEIPT_RESERVE = 32 << 20
JOURNAL_OVERHEAD = 32 << 20
RECEIPT_LIMITS = {"preflight.json":1 << 20, "generation.json":4096, "summary.json":8 << 20, "failure.json":8 << 20}
OUTPUT_ROOT = Path("/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/C0_join")
OUTPUT_VOLUME = Path("/media/jubooz/EXTERNAL_2")
BLOCKS = ("capture_track_test", "geographic_challenge", "source_transfer", "language", "local_extensions")
POLICY_DIR = A.GP / "explanatory_axes/multilevel"
POLICY_FILES = tuple(POLICY_DIR / (n + ".py") for n in ("store", "identity", "schema", "config", "release_utils", "local", "local_fast", "territories", "naming")) + (A.REPO / "scripts/cloud/biel/capture_split.py",)
# These execute or define the interpretation of identities and must be reviewed
# before admission, not discovered for the first time by the admitted run.
HELPER_FILES = (Path(A.__file__), A.REPO / "scripts/landscape_qualification/__init__.py",
                A.REPO / "scripts/representation_catalog/catalog.py",
                A.REPO / "scripts/cloud/biel/collection.py", A.REPO / "scripts/cloud/biel/common.py",
                A.REPO / "scripts/one_off/prepare_landscape_capture_metadata.py")
CAPTURE_KEYS = {s: ("mapillary" if s.startswith("mapillary_") else s,
                   "mapillary_image_id" if s in ("mapillary_sequence", "mapillary_expansion") else "pano_id")
                for s in A.SOURCE_NAMES}
# Every field below is metadata. No arrays, model weights, photographs or outcomes.
COLUMNS = {
 "candidates": ["global_index", "image_uid", "city", "source"],
 "manifest": [*A.IDENTITY_FIELDS, "pano_id", "mapillary_image_id", "lv95_easting", "lv95_northing", "spatial_split"],
 "rows": ["global_index", "capture_id", "canonical_row", "row_role", "source_code", "view_slot", "pair_role", "retained_bits", "usable_bits", "n_usable", "support_status", "row_e", "row_n", "legacy_split"],
 "captures": ["capture_id", "capture_key", "source_code", "group_id", "identity_stratum", "sequence_id", "capture_track", "development_only", "capture_e", "capture_n", "coord_basis", "coord_version", "raw_e", "raw_n", "census_e", "census_n", "coord_discrepancy_m", "capture_supported", "date_resolution", "date_basis"],
 "groups": ["group_id", "group_key", "capture_track", "identity_stratum", "development_only", "n_captures", "n_sequences", "block5_x", "block5_y", "block10_x", "block10_y", "block20_x", "block20_y"],
 "views": ["global_index", "capture_id", "group_id", "capture_track", "usable_bits", "n_usable", "development_only"],
 "territory_capture": ["capture_id", "territory", "role"],
 "territory_group": ["group_id", "territory_mask", "all_in_train", "unknown_member_coordinate", "min_dist_reserved_m", "n_territories", "capture_track"],
 "biel": ["observation_id", "native_global_index", "global_index", "student_row_id", "provider", "camera_e", "camera_n", "pixel_sha256", "source_capture_group", "source_view_group", "recorded_sequence_group", "capture_component", "block", "split", "split_exclusion_reason", "sequence_known", "block_m"],
}
SIDECAR_COLUMNS = [*A.IDENTITY_FIELDS, "array_row", "status", "pixel_sha256", "E_bits_hex", "camera_json", "place"]


def block(e, n):
    if e is None or n is None or not math.isfinite(e) or not math.isfinite(n):
        return None
    return f"{math.floor(e / 500)}:{math.floor(n / 500)}"


def nonempty(value):
    return value if value not in (None, "", -1) else None


def capture_key(row):
    """R01's native key, distinct from the expanded-Biel source-group digest.

    Exact positive uint64 decimal IDs normalize leading zeros; all other raw
    provider IDs stay verbatim. Missing IDs use the producer's per-row fallback.
    """
    require(row["source"] in CAPTURE_KEYS, "unknown native manifest source")
    prefix, field = CAPTURE_KEYS[row["source"]]
    text = row[field]
    require(text is None or isinstance(text, str), "unknown_closed provider ID domain")
    if text is None or not text.strip():
        return f'{row["source"]}:row:{row["global_index"]}'
    stripped = text.lstrip("0") or "0"
    if all("0" <= c <= "9" for c in text) and len(stripped) <= 20 and 0 < int(stripped) < 1 << 64:
        text = str(int(stripped))
    return prefix + ":" + text


def require(ok, message):
    if not ok:
        raise ValueError(message + "; all feature access remains closed")


def mount_identity(path):
    """Bind Linux mount identity as well as device and directory inode."""
    path = Path(path).absolute()
    resolved = path.resolve(strict=True)
    st = path.stat()
    matches = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        fields = left.split()
        # mountinfo escapes whitespace/backslashes with octal escapes.
        point = fields[4]
        for encoded, decoded in (("\\040", " "), ("\\011", "\t"), ("\\012", "\n"), ("\\134", "\\")):
            point = point.replace(encoded, decoded)
        if resolved.is_relative_to(Path(point)):
            matches.append((len(point), fields[:4], point, right.split()[:2]))
    require(matches, "output mount identity unavailable")
    _, fields, point, fs = max(matches, key=lambda x: x[0])
    return dict(resolved=str(resolved), device=st.st_dev, inode=st.st_ino,
                mount_id=fields[0], parent_mount=fields[1], major_minor=fields[2],
                mount_root=fields[3], mountpoint=point, filesystem=fs)


def prepare_output(out):
    """For production, refuse a missing external mount before mkdir/lock writes."""
    out = Path(out).absolute()
    if out.is_relative_to(OUTPUT_ROOT):
        volume = OUTPUT_VOLUME
        expected = mount_identity(volume)
        require(expected["mountpoint"] == str(volume), "required external output mount absent")
        # Directory-relative creation stays anchored to this mount if detached.
        fd = os.open(volume, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for part in out.relative_to(volume).parts:
                require(mount_identity(volume) == expected, "output mount changed during preparation")
                try: os.mkdir(part, dir_fd=fd)
                except FileExistsError: pass
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                os.close(fd); fd = child
            require(mount_identity(volume) == expected, "output mount changed during preparation")
        finally:
            os.close(fd)
    else:
        # Only internal synthetic fixtures may use another output root.
        out.mkdir(parents=True, exist_ok=True)
    return out


def validate_row(table, row):
    """Reject missing mandatory identity/support evidence; optional provenance stays null."""
    A.validate_enums(row, table)
    def integer(key, low=0, high=(1 << 63)-1):
        value = row[key]
        require(type(value) is int and low <= value <= high,
                f"unknown_closed invalid {table}.{key}")
    for key in ("global_index", "capture_id", "group_id", "canonical_row", "student_row_id", "row_index_in_file", "array_row"):
        if key in row: integer(key)
    if "native_global_index" in row and row["native_global_index"] is not None:
        integer("native_global_index", -1)
    for key in ("development_only", "capture_supported", "sequence_known", "all_in_train", "unknown_member_coordinate"):
        if key in row:
            require(type(row[key]) is bool, f"unknown_closed invalid {table}.{key}")
    for key in ("image_uid", "observation_id", "capture_key", "group_key", "view_slot"):
        if key in row:
            require(isinstance(row[key], str) and bool(row[key]), f"unknown_closed invalid {table}.{key}")
    for key, high in (("pair_role", 2), ("support_status", 3), ("legacy_split", 3), ("date_resolution", 6), ("date_basis", 1)):
        if key in row: integer(key, 0, high)
    if "n_usable" in row:
        integer("n_usable", 1 if table == "views_native" else 0, 64)
        integer("usable_bits", 0, (1 << 64)-1)
        require(row["usable_bits"].bit_count() == row["n_usable"], "unknown_closed support bit count mismatch")
    if "retained_bits" in row:
        integer("retained_bits", 0, (1 << 64)-1)
        require(row["usable_bits"] & ~row["retained_bits"] == 0, "unknown_closed usable mask outside retained mask")
        require(row["support_status"] != 0 or row["n_usable"] > 0, "unknown_closed supported row has no usable cells")
        require(row["support_status"] != 1 or row["retained_bits"] == 0, "unknown_closed fully masked row retains cells")
        require(row["support_status"] != 3 or row["n_usable"] == 0, "unknown_closed zero-code row has usable cells")
        # no_patch_data takes precedence in the original producer; without its
        # invalid_bits column, do not infer that its retained/usable mask is zero.
    for key, low in (("n_captures", 1), ("n_sequences", 0)):
        if key in row: integer(key, low)
    if table == "territory_capture":
        integer("territory", -1, 4)
        require(row["role"] in ("train", "validation", "challenge", "unknown") and
                (row["role"] == "unknown") == (row["territory"] == -1), "unknown_closed invalid territory role")
    if table == "territory_group":
        integer("territory_mask", 0, 31); integer("n_territories", 0, 5)
        require(row["territory_mask"].bit_count() == row["n_territories"], "unknown_closed territory count/mask mismatch")
        # A group's metadata includes non-city captures. Preserve its full-source
        # flags; territory numbers do not imply train/validation/challenge roles.
        value = row["min_dist_reserved_m"]
        require(type(value) in (int, float) and not math.isnan(value) and value >= 0,
                "unknown_closed invalid reserved distance")
    if table == "biel":
        require(row["split"] in ("train", "val", "test", "excluded") and
                isinstance(row["split_exclusion_reason"], str), "unknown_closed invalid Biel split/reason")


def validate_policy_constants():
    """Read AST literals; importing the historical package could initialize stores."""
    expected = {
        POLICY_DIR / "store.py": {"CONFIRMATION_BLOCKS": BLOCKS},
        POLICY_DIR / "schema.py": {"SOURCES": A.SOURCE_NAMES, "STRATA": A.STRATA,
            "COORD_BASIS": A.COORD_BASES, "CAPTURE_TRACK": A.TRACKS, "ROW_ROLE": A.ROW_ROLES},
    }
    for path, wanted in expected.items():
        values = {}
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in wanted:
                        values[target.id] = tuple(ast.literal_eval(node.value))
        require(values == wanted, "historical enum/protection definitions changed: " + str(path))
    for node in ast.parse((POLICY_DIR / "identity.py").read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "IMPLEMENTED" for t in node.targets):
            actual = next(ast.literal_eval(k.value) for k in node.value.keywords if k.arg == "R01_capture_key")
            require(actual == {s:p+":{"+f+"}" for s,(p,f) in CAPTURE_KEYS.items()}, "native capture key rule changed")
            break
    else:
        require(False, "missing native capture key rule")


class JoinAudit(A.Audit):
    def __init__(self, out, batch_rows=4096, max_seconds=1800, output_cap=OUTPUT_CAP):
        super().__init__(out, batch_rows, max_seconds)
        self.output_cap = output_cap
        self.absent = set()
        self.progress_error = None
        self.db = None
        self.last_guard = 0
        self.output_identity = mount_identity(self.out)
        self.output_fd = os.open(self.out, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        self.integrity_costs = dict(table_passes=0, rows=0, canonical_bytes=0, seconds=0.)
        self.storage_highwater = dict(database=0, journal=0, total=0)
        self.completed_stages = []
        self.current_phase = None
        self.database_fd = None
        self.database_identity = None
        self.owner_depth = 0
        usage = resource.getrusage(resource.RUSAGE_SELF)
        self.cpu_before = (usage.ru_utime, usage.ru_stime)

    def __del__(self):
        if getattr(self, "database_fd", None) is not None:
            os.close(self.database_fd)
            self.database_fd = None
        if getattr(self, "output_fd", None) is not None:
            os.close(self.output_fd)
            self.output_fd = None

    def check_mount(self):
        try:
            current = mount_identity(self.out)
        except (OSError, ValueError) as exc:
            raise RuntimeError("output mount missing/changed; no output writes permitted") from exc
        if current != self.output_identity or os.fstat(self.output_fd).st_dev != current["device"]:
            raise RuntimeError("output mount/device/directory changed; no output writes permitted")

    @contextmanager
    def ownership(self):
        """Cooperating writers lock the pinned directory inode, not a replaceable name."""
        self.check_mount()
        if self.owner_depth == 0:
            fcntl.flock(self.output_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.owner_depth += 1
        try:
            self.check_mount()
            require(not any(n.endswith(".tmp") for n in os.listdir(self.output_fd)),
                    "stranded receipt temporary file; review before resume")
            yield
        finally:
            self.owner_depth -= 1
            if self.owner_depth == 0:
                fcntl.flock(self.output_fd, fcntl.LOCK_UN)

    def pin_database(self):
        self.check_mount()
        require(self.owner_depth > 0, "database requires directory ownership")
        if self.database_fd is not None:
            self.check_database(); return
        # A new version never adopts a previous-generation database, even when
        # its SQL schema happens to match. The marker is checked before SQLite.
        expected = dict(version=VERSION, instrument_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        try:
            fd = os.open("generation.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.output_fd)
        except FileNotFoundError:
            try: os.stat("identity.sqlite", dir_fd=self.output_fd, follow_symlinks=False)
            except FileNotFoundError: saved = None
            else: raise ValueError("existing database needs a fresh v3 output generation")
        else:
            try:
                require(stat.S_ISREG(os.fstat(fd).st_mode), "generation marker not regular")
                handle = os.fdopen(fd, "r"); fd = None
                with handle:
                    saved = json.loads(handle.read(4096))
                require(isinstance(saved, dict) and
                        {k:saved.get(k) for k in expected} == expected and
                        set(saved) == {*expected, "database_identity"},
                        "checkpoint generation/instrument changed; fresh output required")
            finally:
                if fd is not None: os.close(fd)
        # O_NONBLOCK prevents a hostile/nonregular replacement from hanging open.
        try:
            fd = os.open("identity.sqlite", os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=self.output_fd)
        except FileExistsError:
            fd = os.open("identity.sqlite", os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.output_fd)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            os.close(fd)
            raise RuntimeError("database is not a singly linked regular file")
        self.database_fd = fd
        self.database_identity = (st.st_dev, st.st_ino)
        self.check_database()
        if saved is None:
            self.write_json("generation.json", dict(expected, database_identity=self.database_identity))
        else:
            require(saved["database_identity"] == list(self.database_identity),
                    "persisted database regular-file identity changed")

    def check_database(self):
        if self.database_fd is None:
            return
        try:
            path = os.stat("identity.sqlite", dir_fd=self.output_fd, follow_symlinks=False)
            pinned = os.fstat(self.database_fd)
            valid = all(stat.S_ISREG(x.st_mode) and x.st_nlink == 1 and
                        (x.st_dev, x.st_ino) == self.database_identity for x in (path, pinned))
        except OSError as exc:
            raise RuntimeError("database file missing/replaced; no further output writes") from exc
        if not valid:
            raise RuntimeError("database regular-file identity changed; no further output writes")

    def cost_snapshot(self):
        usage = resource.getrusage(resource.RUSAGE_SELF)
        return dict(wall_seconds=time.monotonic()-self.started,
            cpu_user_seconds=usage.ru_utime-self.cpu_before[0],
            cpu_system_seconds=usage.ru_stime-self.cpu_before[1],
            peak_rss_bytes=usage.ru_maxrss*1024,
            process_io_delta={k:v-self.rchar_before.get(k,0) for k,v in self.io_counters().items()},
            full_hash_bytes=self.hash_bytes, full_hash_seconds=sum(x.get("hash_seconds",0) for x in self.files.values()),
            projected_reads=self.costs, checkpoint_integrity=dict(self.integrity_costs),
            storage_highwater_observed_bytes=dict(self.storage_highwater))

    def write_json(self, name, data):
        """Atomic receipt via the open original directory, never a fallback mount."""
        require(Path(name).name == name, "unsafe output receipt name")
        self.check_mount(); self.check_database()
        require(not any(n.endswith(".tmp") for n in os.listdir(self.output_fd)),
                "stranded receipt temporary file; preservation/review required")
        encoded = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
        require(len(encoded) <= RECEIPT_LIMITS.get(name, 8 << 20), "receipt exceeds bounded role allowance")
        tmp = name + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=self.output_fd)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded); handle.flush(); os.fsync(handle.fileno())
            self.check_mount(); self.check_database()
            os.replace(tmp, name, src_dir_fd=self.output_fd, dst_dir_fd=self.output_fd)
            os.fsync(self.output_fd)
        except BaseException:
            # Do not follow the path to a replacement volume even for cleanup.
            try: os.unlink(tmp, dir_fd=self.output_fd)
            except FileNotFoundError: pass
            raise

    def record_failure(self, exc):
        try:
            self.write_json("failure.json", dict(status="failed_closed", error=str(exc),
                            progress_guard=self.progress_error, source_bindings=self.files,
                            current_phase=self.current_phase, completed_stages=list(self.completed_stages),
                            costs=self.cost_snapshot(), limits=dict(limits(), output_cap_bytes=self.output_cap,
                            batch_rows=self.batch_rows, max_seconds=self.max_seconds),
                            output_database_identity=self.database_identity,
                            ownership_anchor=self.output_identity,
                            feature_access_authorized=False))
            return True
        except BaseException:
            # Reporting must never replace the original exception, including
            # serialization/counter failures. Never write to a fallback.
            return False

    def guard(self):
        self.check_mount(); self.check_database()
        if time.monotonic() - self.started > self.max_seconds:
            raise RuntimeError("30-minute metadata audit wall limit")
        mem = next(int(l.split()[1])*1024 for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:"))
        if mem < 24 << 30:
            raise RuntimeError("less than 24 GiB available host memory")
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > 4 << 30:
            raise RuntimeError("own process exceeded 4 GiB peak RSS")
        fs = os.fstatvfs(self.output_fd)
        if fs.f_bavail*fs.f_frsize < 40 << 30:
            raise RuntimeError("less than 40 GiB output volume headroom")
        # A flat, owned output directory only. SQLite temp files are disabled.
        entries = {name:os.stat(name, dir_fd=self.output_fd, follow_symlinks=False) for name in os.listdir(self.output_fd)}
        sizes = {name:s.st_size for name,s in entries.items() if stat.S_ISREG(s.st_mode)}
        require(sum(n.endswith(".tmp") for n in entries) <= 1, "multiple receipt temporary files")
        for name, limit in RECEIPT_LIMITS.items():
            require(sizes.get(name, 0) <= limit and sizes.get(name+".tmp", 0) <= limit,
                    "existing receipt exceeds role allowance")
        size = sum(sizes.values())
        for key, value in (("database",sizes.get("identity.sqlite",0)),("journal",sizes.get("identity.sqlite-journal",0)),("total",size)):
            self.storage_highwater[key] = max(self.storage_highwater[key],value)
        main_cap = max(4096, (self.output_cap-RECEIPT_RESERVE-JOURNAL_OVERHEAD)//2//4096*4096)
        if sizes.get("identity.sqlite-journal",0) > main_cap+JOURNAL_OVERHEAD:
            raise RuntimeError("rollback journal exceeds monitored allowance")
        if size > self.output_cap:
            raise RuntimeError(f"owned output exceeds {self.output_cap} byte cap")

    def progress(self):
        try:
            if time.monotonic() - self.last_guard >= 0.25:
                self.guard(); self.last_guard = time.monotonic()
            return 0
        except Exception as exc:
            self.progress_error = str(exc)
            return 1

    def close_bindings(self):
        for path, rec in self.files.items():
            require(A.stamp(path) == rec["stat"], "source changed: " + path)
        for path in self.absent:
            require(not Path(path).exists(), "previously absent protection/journal metadata appeared: " + path)

    def absence(self, path):
        path = str(Path(path).absolute())
        require(not Path(path).exists(), "expected absent metadata exists: " + path)
        self.absent.add(path)

    def batches(self, path, columns, key=None, values=None):
        """Projected reader preserving +inf distance sentinels from territories.

        The older panel's JSON normalization collapsed all nonfinite values to
        null. SQLite supports infinities; coordinate NaN still becomes null and
        is never admitted as a known coordinate.
        """
        self.guard(); before = A.stamp(path)
        require(str(Path(path).absolute()) in self.files and
                before == self.files[str(Path(path).absolute())]["stat"], "unbound/changed projected source")
        start = time.monotonic(); scanned = kept = compressed = groups = 0
        with pq.ParquetFile(path) as pf:
            require(set(columns) <= set(pf.schema_arrow.names), "missing projected columns")
            ordered = None if values is None else sorted(values)
            wanted = None if ordered is None else pa.array(ordered, type=pf.schema_arrow.field(key).type)
            key_index = pf.schema_arrow.get_field_index(key) if key else -1
            try:
                for rg in range(pf.metadata.num_row_groups):
                    self.guard()
                    if ordered is not None and not ordered: break
                    meta = pf.metadata.row_group(rg)
                    if ordered is not None:
                        stats = meta.column(key_index).statistics
                        if stats and stats.has_min_max:
                            index = bisect_left(ordered, stats.min)
                            if index == len(ordered) or ordered[index] > stats.max: continue
                    groups += 1
                    compressed += sum(meta.column(pf.schema_arrow.get_field_index(c)).total_compressed_size for c in columns)
                    for batch in pf.iter_batches(batch_size=self.batch_rows, row_groups=[rg], columns=columns, use_threads=False):
                        self.guard(); scanned += batch.num_rows
                        if wanted is not None:
                            batch = batch.filter(A.pc.is_in(batch.column(batch.schema.get_field_index(key)), value_set=wanted))
                        kept += batch.num_rows
                        yield batch.to_pylist()
            finally:
                self.costs.append(dict(path=str(path), columns=columns, row_groups_read=groups,
                    scanned_rows=scanned, returned_rows=kept, projected_compressed_bytes=compressed,
                    seconds=time.monotonic()-start))
        require(A.stamp(path) == before, "source changed during projected read")


@contextmanager
def catalogue_snapshot(audit, path):
    """A read transaction in DELETE mode; never hash a live WAL main file."""
    path = Path(path)
    for suffix in ("-wal", "-shm", "-journal"):
        audit.absence(str(path) + suffix)
    db = sqlite3.connect(path.as_uri()+"?mode=ro", uri=True, timeout=1)
    try:
        db.execute("PRAGMA query_only=ON"); db.execute("PRAGMA cache_size=-8192")
        require(db.execute("PRAGMA journal_mode").fetchone()[0] == "delete", "catalogue needs stable DELETE-journal generation")
        db.execute("BEGIN")
        db.execute("SELECT count(*) FROM meta").fetchone()  # shared read lock
        audit.bind(path)
        yield db
        audit.close_bindings()
        db.rollback()
    finally:
        db.close()


def policy_metadata(audit, release):
    validate_policy_constants()
    for path in (*POLICY_FILES, *HELPER_FILES, Path(__file__)):
        audit.bind(path)
    path = release / "receipts/production_fit.done.json"
    receipt = audit.read_json(path)
    freeze = receipt.get("extra", {}).get("claims_freeze_sha256")
    require(isinstance(freeze, str) and len(freeze) == 64, "missing claims freeze identity")
    # Bind bytes only, without parsing claims or any outcome contents.
    claim = release / "production/final.json"
    require(receipt["products"][str(claim.resolve())]["sha256"] == freeze, "claims receipt disagreement")
    audit.bind(claim, freeze)
    rows = []
    for name in BLOCKS:
        marker = release / "test_read" / (name + ".json")
        if marker.exists():
            m = audit.read_json(marker)
            prior = "recorded_same_claims_freeze" if m.get("claims_freeze_sha256") == freeze and m.get("block") == name else "recorded_mismatch_closed"
            marker_sha = audit.files[str(marker.absolute())]["sha256"]
        else:
            audit.absence(marker); prior = "no_marker"; marker_sha = None
        rows.append(dict(purpose=name, membership_rule="native_capture_track_test" if name=="capture_track_test" else "supported_test_in_challenge; selection/calibration_in_validation_reserved" if name=="geographic_challenge" else "unknown_closed",
                         prior_access=prior, marker_path=str(marker), marker_sha256=marker_sha,
                         claims_freeze_sha256=freeze, feature_access_authorized=False))
    return rows


class Ledger:
    def __init__(self, audit):
        self.a = audit
        self.ownership = audit.ownership()
        self.ownership.__enter__()
        try:
            self._open()
        except BaseException:
            try:
                if hasattr(self, "db"): self.db.close()
            except Exception: pass
            audit.db = None
            self.ownership.__exit__(None, None, None)
            raise

    def _open(self):
        self.a.check_mount(); self.a.pin_database()
        self.db = sqlite3.connect(f"/proc/self/fd/{self.a.output_fd}/identity.sqlite")
        self.a.check_database()
        self.a.db = self.db
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=DELETE")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA cache_size=-32768")
        # SQLite temporary sort structures stay in this process (4 GiB RSS bound),
        # preventing hidden /tmp writes outside the explicitly capped output.
        self.db.execute("PRAGMA temp_store=MEMORY")
        self.db.execute("PRAGMA threads=0")
        page_size = self.db.execute("PRAGMA page_size").fetchone()[0]
        self.db.execute(f"PRAGMA max_page_count={max(1,(self.a.output_cap-RECEIPT_RESERVE-JOURNAL_OVERHEAD)//2//page_size)}")
        self.db.set_progress_handler(self.a.progress, 20000)
        self.db.execute("CREATE TABLE IF NOT EXISTS stages(name TEXT PRIMARY KEY,binding TEXT NOT NULL,finished REAL NOT NULL,artifacts TEXT NOT NULL)")
        require([r[1] for r in self.db.execute("PRAGMA table_info(stages)")] ==
                ["name", "binding", "finished", "artifacts"], "checkpoint schema requires a new v3 output generation")
        self.db.commit()
        # Verify saved tables once on opening and once at closure. Per-sidecar
        # checkpoints create no tables and incur no full-ledger rehash.
        self.verify_integrity()
        self.a.completed_stages = [r[0] for r in self.db.execute("SELECT name FROM stages ORDER BY name")]

    def close(self):
        try:
            self.db.close()
        finally:
            self.a.db = None
            self.ownership.__exit__(None, None, None)

    def objects(self):
        return {r["name"]:dict(r) for r in self.db.execute(
            "SELECT type,name,tbl_name,sql FROM sqlite_master WHERE sql IS NOT NULL AND name!='stages' ORDER BY name")}

    def table_digest(self, name):
        require(name.replace("_", "").isalnum(), "unsafe checkpoint table name")
        start = time.monotonic()
        columns = list(self.db.execute(f"PRAGMA table_info({name})"))
        keys = [r["name"] for r in sorted(columns, key=lambda r:r["pk"]) if r["pk"]]
        # Summary tables have no PK; complete-column ordering is deterministic.
        order = keys or [r["name"] for r in columns]
        cursor = self.db.execute(f"SELECT * FROM {name} ORDER BY " + ",".join(order))
        digest = hashlib.sha256(); count = size = 0
        try:
            while rows := cursor.fetchmany(self.a.batch_rows):
                self.a.guard()
                for row in rows:
                    values = [dict(nonfinite_float=str(v)) if isinstance(v, float) and not math.isfinite(v) else v for v in row]
                    encoded = json.dumps(values, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode() + b"\n"
                    digest.update(encoded); count += 1; size += len(encoded)
        finally:
            costs = self.a.integrity_costs
            costs["table_passes"] += 1; costs["rows"] += count; costs["canonical_bytes"] += size
            costs["seconds"] += time.monotonic() - start
        return dict(rows=count, sha256=digest.hexdigest(), canonical_bytes=size)

    def verify_integrity(self):
        expected = {}
        for row in self.db.execute("SELECT name,artifacts FROM stages ORDER BY name"):
            artifacts = json.loads(row["artifacts"])
            require(set(artifacts) == {"objects", "tables"}, "invalid checkpoint integrity record")
            for name, spec in artifacts["objects"].items():
                require(name not in expected, "checkpoint object has multiple owners")
                expected[name] = spec
            require(set(artifacts["tables"]) == {n for n,s in artifacts["objects"].items() if s["type"] == "table"}, "checkpoint table inventory differs")
            for name, saved in artifacts["tables"].items():
                require(self.table_digest(name) == saved, "checkpoint table content changed: " + name)
        require(self.objects() == expected, "checkpoint schema/object inventory changed")

    def phase(self, name, binding, fn):
        self.a.check_mount(); self.a.check_database()
        self.a.current_phase = name
        saved = self.db.execute("SELECT binding FROM stages WHERE name=?", (name,)).fetchone()
        signature = A.digest(binding)
        if saved:
            require(saved[0] == signature, "checkpoint source/policy/code changed at " + name)
            return
        try:
            before = self.objects()
            self.db.execute("BEGIN IMMEDIATE")
            fn()
            self.a.guard()
            after = self.objects()
            require(all(after.get(k) == v for k,v in before.items()), "stage changed a prior checkpoint schema")
            created = {k:v for k,v in after.items() if k not in before}
            artifacts = dict(objects=created, tables={k:self.table_digest(k) for k,v in created.items() if v["type"] == "table"})
            self.db.execute("INSERT INTO stages VALUES (?,?,?,?)", (name, signature, time.time(), json.dumps(artifacts, sort_keys=True)))
            self.a.check_mount(); self.a.check_database()
            self.db.commit()
            self.a.completed_stages.append(name)
        except BaseException:
            try: self.db.rollback()
            except Exception: pass  # keep the original failure
            raise

    def sql(self, statement, params=()):
        self.a.check_mount(); self.a.check_database()
        return self.db.execute(statement, params)

    def put(self, table, rows, columns):
        self.a.check_mount(); self.a.check_database()
        if not rows:
            return
        # SQLite has signed integer storage; bit masks remain exact hex strings.
        def value(k, v):
            return format(v, "016x") if k.endswith("_bits") else v
        self.db.executemany(f"INSERT INTO {table} ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
                           [tuple(value(k, r[k]) for k in columns) for r in rows])

    def keys(self, query):
        return {r[0] for r in self.sql(query)}

    def none(self, query, message):
        require(self.sql(query + " LIMIT 1").fetchone() is None, message)


def schema_table(l, table, columns, key, source):
    with pq.ParquetFile(source) as pf:
        schema = pf.schema_arrow
        require(set(columns) <= set(schema.names), "missing metadata fields for " + table)
        defs = []
        for name in columns:
            typ = schema.field(name).type
            sqltype = "TEXT" if name.endswith("_bits") or pa.types.is_string(typ) or pa.types.is_large_string(typ) else "REAL" if pa.types.is_floating(typ) else "INTEGER"
            defs.append(name + " " + sqltype + (" PRIMARY KEY" if name == key else ""))
    l.sql(f"CREATE TABLE {table} ({','.join(defs)})")


def source_table(l, table, source, columns, key, wanted=None):
    schema_table(l, table, columns, key, source)
    for rows in l.a.batches(source, columns, key if wanted is not None else None, wanted):
        for row in rows:
            validate_row(table, row)
            require(isinstance(row[key], (int,str)) and not isinstance(row[key], bool) and (row[key] >= 0 if isinstance(row[key], int) else bool(row[key])), "unknown primary identity " + table)
        l.put(table, rows, columns)


def candidates(l, paths, sel):
    source_table(l, "candidates", paths["candidates"], COLUMNS["candidates"], "global_index")
    l.sql("CREATE UNIQUE INDEX candidate_uid ON candidates(image_uid)")
    actual = {(r[0], r[1]):r[2] for r in l.sql("SELECT city,source,count(*) FROM candidates GROUP BY city,source")}
    expected = {(c,s):n for c, spec in sel["cities"].items() for s,n in spec["sources"].items()}
    require(actual == expected and sum(actual.values()) == sel["selected"], "candidate cohort counts differ")
    require({c for c,s in actual} == {"biel","zurich"} and all(s in A.SOURCE_NAMES for c,s in actual), "unknown candidate city/source")


def catalogue(l, db, city):
    meta = dict(db.execute("SELECT key,value FROM meta"))
    require(meta == dict(schema="representation_catalog_v1", source=str(city.resolve()), identity_namespace="national_native_global_index"), "catalogue namespace/generation changed")
    l.sql("CREATE TABLE shards(stem TEXT PRIMARY KEY,sidecar_sha TEXT,receipt_sha TEXT,row_count INTEGER)")
    declared = {}
    for rec in db.execute("SELECT stem,sidecar_sha,receipt_sha,row_count FROM shards ORDER BY stem"):
        stem, sh, rh, count = rec
        require(Path(stem).name == stem and count > 0, "unsafe/empty shard")
        declared[stem] = count
        l.sql("INSERT INTO shards VALUES (?,?,?,?)", rec)
    actual_sides = {p.name.removesuffix(".sidecar.parquet") for p in (city/"store").glob("*.sidecar.parquet")}
    actual_receipts = {p.name.removesuffix(".receipt.json") for p in (city/"store").glob("*.receipt.json")}
    require(set(declared) == actual_sides == actual_receipts, "catalogue/source shard inventory differs")
    counted = {Path(r[0]).stem:r[1] for r in db.execute("SELECT embedding_file,count(*) FROM images GROUP BY embedding_file")}
    require(counted == declared, "catalogue shard counts differ")
    l.sql("CREATE TABLE observations(global_index INTEGER PRIMARY KEY,image_uid TEXT UNIQUE NOT NULL,embedding_file TEXT NOT NULL,row_index_in_file INTEGER,sample_key TEXT,image_type TEXT,source TEXT,array_row INTEGER,status TEXT,pixel_sha256 TEXT,E_bits_hex TEXT,camera_json TEXT,camera_sha256 TEXT,place INTEGER,source_capture_group TEXT,source_view_group TEXT,provider TEXT,source_identity_status TEXT,UNIQUE(embedding_file,array_row))")
    cols = [*A.IDENTITY_FIELDS,"array_row","status","pixel_sha256","E_bits_hex","camera_json","camera_sha256","place","source_capture_group","source_view_group","provider","source_identity_status"]
    cursor = db.execute("SELECT global_index,image_uid,embedding_file,array_row,source,payload FROM images ORDER BY global_index")
    while recs := cursor.fetchmany(l.a.batch_rows):
        l.a.guard(); result=[]
        for rec in recs:
            row=json.loads(rec[-1]); native=dict(zip(("global_index","image_uid","embedding_file","array_row","source"),rec[:-1]))
            validate_row("catalogue", row)
            require(all(row.get(k)==v for k,v in native.items()), "catalogue payload disagrees")
            require(row.get("identity_namespace")=="national_native_global_index", "payload namespace changed")
            name=Path(row["embedding_file"])
            require(name.name==row["embedding_file"] and name.suffix==".pt" and name.stem in declared, "unsafe catalogue shard name")
            hashes=l.sql("SELECT sidecar_sha,receipt_sha FROM shards WHERE stem=?",(name.stem,)).fetchone()
            require((row["source_sidecar_sha256"],row["source_receipt_sha256"])==tuple(hashes), "per-row shard binding differs")
            camera_text=row["camera_json"];camera=json.loads(camera_text)
            row["camera_sha256"]=hashlib.sha256(camera_text.encode()).hexdigest()
            row["camera_json"]=json.dumps({k:camera.get(k) for k in ("crop_hfov_deg","fov_src","gravity_source")},sort_keys=True)
            try:
                row.update(A.source_groups(row));row["source_identity_status"]="parsed_historical_source_key"
            except ValueError:
                row.update(source_capture_group=None,source_view_group=None,provider=None,source_identity_status="unknown_closed")
            result.append(row)
        l.put("observations",result,cols)
    l.none("SELECT 1 FROM candidates c LEFT JOIN observations o USING(global_index) WHERE o.global_index IS NULL OR c.image_uid IS NOT o.image_uid OR c.source IS NOT o.source", "candidate catalogue identity mismatch")
    l.none("SELECT 1 FROM observations o LEFT JOIN candidates c USING(global_index) WHERE c.global_index IS NULL", "catalogue has extra population")


def sidecar(l, city, shard):
    stem, side_sha, receipt_sha, count=tuple(shard)
    side=city/"store"/(stem+".sidecar.parquet")
    receipt=l.a.read_json(city/"store"/(stem+".receipt.json"),receipt_sha)
    l.a.bind(side,side_sha)
    require(receipt.get("complete") and receipt.get("schema")=="scene_graph_v2_20260928" and receipt.get("rows")==count and receipt.get("sidecar_sha256")==side_sha,"sidecar receipt mismatch")
    seen=0
    # Physical compact-row order is itself part of this bank's array_row contract.
    for rows in l.a.batches(side,SIDECAR_COLUMNS):
        for row in rows:
            validate_row("sidecar", row)
            require(row["embedding_file"] == stem + ".pt", "sidecar physical shard identity differs")
            require(row["array_row"]==seen, "sidecar compact row sequence differs")
            obs=l.sql("SELECT * FROM observations WHERE global_index=?",(row["global_index"],)).fetchone()
            require(obs is not None and all(obs[k]==row[k] for k in SIDECAR_COLUMNS if k!="camera_json") and obs["camera_sha256"]==hashlib.sha256(row["camera_json"].encode()).hexdigest(),"sidecar/candidate catalogue identity mismatch")
            seen+=1
    require(seen==count, "sidecar row count mismatch")


def native_rows(l, paths):
    ids=l.keys("SELECT global_index FROM observations")
    source_table(l,"native_rows",paths["rows"],COLUMNS["rows"],"global_index",ids)
    l.none("SELECT 1 FROM observations o LEFT JOIN native_rows r USING(global_index) WHERE r.global_index IS NULL", "missing native row")
    missing=l.keys("SELECT DISTINCT canonical_row FROM native_rows WHERE canonical_row NOT IN (SELECT global_index FROM native_rows)")
    # At most one additional projected pass for references outside both cities.
    if missing:
        for rows in l.a.batches(paths["rows"],COLUMNS["rows"],"global_index",missing):
            for row in rows:validate_row("canonical_target", row)
            l.put("native_rows",rows,COLUMNS["rows"])
    l.none("SELECT 1 FROM native_rows WHERE view_slot IS NULL OR view_slot='' OR canonical_row<0", "unknown canonical/view identity")
    l.none("SELECT 1 FROM native_rows r LEFT JOIN native_rows c ON c.global_index=r.canonical_row WHERE c.global_index IS NULL OR c.row_role IS NOT 0 OR c.canonical_row IS NOT c.global_index OR c.capture_id IS NOT r.capture_id OR c.view_slot IS NOT r.view_slot OR (r.row_role=0 AND r.canonical_row IS NOT r.global_index)","canonical reference not canonical/same capture/view")
    l.none("SELECT 1 FROM observations o JOIN native_rows r USING(global_index) WHERE lower(o.E_bits_hex) IS NOT r.retained_bits", "retained support mismatch")
    for r in l.sql("SELECT o.source,r.source_code FROM observations o JOIN native_rows r USING(global_index)"):
        require(r[0]==A.enum_value(r[1],A.SOURCE_NAMES,"source_code"),"native source code mismatch")


def native_dependence(l,paths):
    ids=l.keys("SELECT global_index FROM native_rows")
    source_table(l,"manifest",paths["manifest"],COLUMNS["manifest"],"global_index",ids)
    l.sql("CREATE UNIQUE INDEX manifest_uid ON manifest(image_uid)")
    fields=" OR ".join("o."+c+" IS NOT m."+c for c in A.IDENTITY_FIELDS)
    l.none("SELECT 1 FROM observations o LEFT JOIN manifest m USING(global_index) WHERE m.global_index IS NULL OR "+fields,"native manifest identity mismatch")
    l.none("SELECT 1 FROM native_rows r LEFT JOIN manifest m USING(global_index) WHERE m.global_index IS NULL OR m.image_uid IS NULL OR m.image_uid=''", "canonical target lacks native namespace identity")
    source_table(l,"captures",paths["captures"],COLUMNS["captures"],"capture_id",l.keys("SELECT DISTINCT capture_id FROM native_rows"))
    source_table(l,"groups_native",paths["groups"],COLUMNS["groups"],"group_id",l.keys("SELECT DISTINCT group_id FROM captures"))
    source_table(l,"views_native",paths["views"],COLUMNS["views"],"global_index",ids)
    l.none("SELECT 1 FROM native_rows r LEFT JOIN captures c USING(capture_id) WHERE c.capture_id IS NULL","missing capture")
    # cap.source_code records the first source in the capture, and can differ
    # from another export's cohort. Check each row against its manifest source
    # and exact normalized native capture key instead.
    for row in l.sql("SELECT m.*,r.source_code,c.capture_key FROM native_rows r JOIN manifest m USING(global_index) JOIN captures c USING(capture_id)"):
        require(row["source"] == A.enum_value(row["source_code"], A.SOURCE_NAMES, "source_code"), "native row/manifest source differs")
        require(capture_key(row) == row["capture_key"], "native normalized capture key differs")
    # One-way implication only: another view outside the selected cities may
    # make a capture supported even when this city's row has no usable cells.
    l.none("SELECT 1 FROM native_rows r JOIN captures c USING(capture_id) WHERE r.row_role=0 AND r.support_status=0 AND c.capture_supported IS NOT 1", "supported canonical view has unsupported capture")
    l.none("SELECT 1 FROM captures c LEFT JOIN groups_native g USING(group_id) WHERE g.group_id IS NULL OR c.capture_track IS NOT g.capture_track OR c.development_only IS NOT g.development_only","capture/group partition disagreement")
    l.none("SELECT 1 FROM native_rows r LEFT JOIN views_native v USING(global_index) LEFT JOIN captures c ON c.capture_id=r.capture_id WHERE (r.row_role=0 AND r.support_status=0 AND (v.global_index IS NULL OR v.capture_id IS NOT r.capture_id OR v.group_id IS NOT c.group_id OR v.capture_track IS NOT c.capture_track OR v.usable_bits IS NOT r.usable_bits OR v.n_usable IS NOT r.n_usable OR v.development_only IS NOT c.development_only)) OR ((r.row_role!=0 OR r.support_status!=0) AND v.global_index IS NOT NULL)","supported canonical view disagreement")
    l.sql("CREATE TABLE match_keys(global_index INTEGER PRIMARY KEY,canonical_global_index INTEGER,pixel_sha256 TEXT,source_capture_group TEXT,source_view_group TEXT,recorded_sequence_group TEXT,native_block TEXT,capture_block TEXT,raw_capture_block TEXT,census_block TEXT,coordinate_status TEXT)")
    cursor=l.sql("SELECT o.*,r.canonical_row,c.sequence_id,c.capture_e,c.capture_n,c.raw_e,c.raw_n,c.census_e,c.census_n,m.lv95_easting,m.lv95_northing FROM observations o JOIN native_rows r USING(global_index) JOIN captures c USING(capture_id) JOIN manifest m USING(global_index)")
    while rows:=cursor.fetchmany(l.a.batch_rows):
        l.a.guard();out=[]
        for r in rows:
            nb,cb,rb,eb=(block(r[e],r[n]) for e,n in [("lv95_easting","lv95_northing"),("capture_e","capture_n"),("raw_e","raw_n"),("census_e","census_n")])
            out.append((r["global_index"],r["canonical_row"],nonempty(r["pixel_sha256"]),r["source_capture_group"],r["source_view_group"],A.digest([r["provider"],r["sequence_id"]]) if r["provider"] and nonempty(r["sequence_id"]) else None,nb,cb,rb,eb,"unknown_closed" if nb is None or cb is None else "same_500m_block" if nb==cb else "different_500m_blocks_closed"))
        l.db.executemany("INSERT INTO match_keys VALUES (?,?,?,?,?,?,?,?,?,?,?)",out)


def biel_metadata(l,paths):
    source_table(l,"biel",paths["biel"],COLUMNS["biel"],"observation_id")
    l.sql("ALTER TABLE biel ADD COLUMN camera_block TEXT")
    l.sql("ALTER TABLE biel ADD COLUMN camera_block_status TEXT")
    l.sql("ALTER TABLE biel ADD COLUMN unit_id TEXT")
    cursor=l.sql("SELECT observation_id,camera_e,camera_n,block,block_m,split,global_index,student_row_id,capture_component FROM biel")
    while rows:=cursor.fetchmany(l.a.batch_rows):
        l.a.guard();out=[]
        for r in rows:
            require(r["split"] in ("train","val","test","excluded") and r["block_m"]==500 and r["global_index"]==r["student_row_id"] and r["global_index"]>=0,"Biel split/local identity semantics differ")
            camera=block(r["camera_e"],r["camera_n"])
            status="unknown_closed" if camera is None else "verified_camera_block" if camera==r["block"] else "camera_block_disagreement_closed"
            component=nonempty(r["capture_component"])
            unit=("component:"+component) if component else "unresolved_observation:"+r["observation_id"]
            out.append((camera,status,unit,r["observation_id"]))
        l.db.executemany("UPDATE biel SET camera_block=?,camera_block_status=?,unit_id=? WHERE observation_id=?",out)
    l.sql("CREATE UNIQUE INDEX biel_local_row ON biel(student_row_id)")
    for key in ("native_global_index","pixel_sha256","source_capture_group","source_view_group","recorded_sequence_group","unit_id","block","camera_block"):
        l.sql(f"CREATE INDEX biel_{key} ON biel({key})")
    # The unresolved-observation unit preserves exposure for missing components;
    # it is expressly not an independent capture or fabricated dependence group.
    l.sql("CREATE TABLE biel_units AS SELECT unit_id,CASE WHEN capture_component IS NULL OR capture_component='' THEN 'unknown_component_closed' ELSE 'recorded_component' END unit_kind,split,split_exclusion_reason,count(*) n FROM biel GROUP BY unit_id,unit_kind,split,split_exclusion_reason")
    l.sql("CREATE INDEX biel_units_key ON biel_units(unit_id)")
    l.sql("CREATE TABLE biel_block_splits AS SELECT block,camera_block,split,split_exclusion_reason,camera_block_status,count(*) n FROM biel GROUP BY block,camera_block,split,split_exclusion_reason,camera_block_status")
    l.sql("CREATE INDEX biel_block_splits_native ON biel_block_splits(block)")
    l.sql("CREATE INDEX biel_block_splits_camera ON biel_block_splits(camera_block)")


def exposures(l):
    l.sql("CREATE TABLE biel_links(global_index INTEGER,unit_id TEXT,match_field TEXT,PRIMARY KEY(global_index,unit_id,match_field)) WITHOUT ROWID")
    for key in ("native_global_index","pixel_sha256","source_capture_group","source_view_group","recorded_sequence_group"):
        left="global_index" if key=="native_global_index" else key
        l.sql(f"INSERT OR IGNORE INTO biel_links SELECT k.global_index,b.unit_id,? FROM match_keys k JOIN biel b ON b.{key}=k.{left} WHERE b.{key} IS NOT NULL AND b.{key}!='' AND b.{key}!=-1",(key,))
    l.sql("INSERT OR IGNORE INTO biel_links SELECT k.global_index,b.unit_id,'canonical_native_global_index' FROM match_keys k JOIN biel b ON b.native_global_index=k.canonical_global_index WHERE b.native_global_index>=0")
    l.sql("CREATE VIEW identity_exposures AS SELECT k.global_index,u.unit_kind,u.split,u.split_exclusion_reason,sum(u.n) n FROM (SELECT DISTINCT global_index,unit_id FROM biel_links) k JOIN biel_units u USING(unit_id) GROUP BY k.global_index,u.unit_kind,u.split,u.split_exclusion_reason")
    # Never merge geographic neighbors into capture components. Every coordinate
    # version is represented independently; disagreeing block memberships stay.
    l.sql("CREATE VIEW geographic_exposures AS "+" UNION ALL ".join(f"SELECT k.global_index,'{label}' coordinate_basis,b.block,b.camera_block,b.camera_block_status,b.split,b.split_exclusion_reason,b.n FROM match_keys k JOIN biel_block_splits b ON b.block=k.{key} OR b.camera_block=k.{key} WHERE k.{key} IS NOT NULL" for label,key in [("native_manifest","native_block"),("authoritative_capture","capture_block"),("capture_raw","raw_capture_block"),("capture_census","census_block")]))
    l.sql("CREATE VIEW biel_coordinate_correspondence AS SELECT o.global_index,b.observation_id,m.lv95_easting native_e,m.lv95_northing native_n,c.capture_e,c.capture_n,c.coord_basis,c.coord_version,c.raw_e,c.raw_n,c.census_e,c.census_n,b.camera_e,b.camera_n,b.block,b.camera_block,b.camera_block_status,k.native_block,k.capture_block,k.coordinate_status FROM observations o JOIN native_rows r USING(global_index) JOIN captures c USING(capture_id) JOIN manifest m USING(global_index) JOIN match_keys k USING(global_index) JOIN biel b ON b.native_global_index=o.global_index")
    l.sql("CREATE VIEW protected_memberships AS SELECT o.global_index,p.purpose,CASE WHEN p.purpose='capture_track_test' AND c.capture_track=3 THEN 'member_closed' WHEN p.purpose='capture_track_test' THEN 'not_member_no_access_grant' WHEN p.purpose='geographic_challenge' THEN gr.reservation ELSE 'unknown_closed' END membership,p.prior_access,p.claims_freeze_sha256,0 feature_access_authorized FROM observations o JOIN native_rows r USING(global_index) JOIN captures c USING(capture_id) JOIN geographic_reservations gr USING(global_index) CROSS JOIN policies p")


def territory_sources(audit, paths, native, release, hash_tables=True):
    rec = audit.read_json(release/"receipts/territories.done.json")
    rule=rec.get("binding", {}).get("contract", {}).get("territories", {})
    require(rule.get("value", {}).get("n")==5 and rule["value"].get("roles")==["validation","challenge","train","train","train"] and not rule.get("placeholder", False), "territory rule is not the registered five-role partition")
    require(rec.get("split_sha256")==audit.read_json(native/"receipts/partitions.done.json")["split_sha256"], "territory split identity changed")
    require(rec.get("upstream", {}).get("partitions") == audit.bind(native/"receipts/partitions.done.json")["sha256"], "territories belong to different partitions")
    for key, basename in (("territory_capture", "capture_territory.parquet"), ("territory_group", "group_territory.parquet")):
        choices = [Path(p) for p in rec["products"] if Path(p).name == basename]
        require(len(choices) == 1, "ambiguous territory metadata product")
        path = choices[0]; paths[key] = path
        if hash_tables:audit.bind(path, rec["products"][str(path)]["sha256"])
    return paths


def territories(l, paths):
    source_table(l, "territory_capture", paths["territory_capture"], COLUMNS["territory_capture"], "capture_id", l.keys("SELECT capture_id FROM captures"))
    source_table(l, "territory_group", paths["territory_group"], COLUMNS["territory_group"], "group_id", l.keys("SELECT group_id FROM groups_native"))
    l.none("SELECT 1 FROM captures c LEFT JOIN territory_capture t USING(capture_id) WHERE t.capture_id IS NULL OR t.role IS NULL OR t.role NOT IN ('train','validation','challenge','unknown') OR t.territory IS NULL OR t.territory NOT BETWEEN -1 AND 4 OR (t.role='unknown')!=(t.territory=-1)", "unknown/inconsistent territory membership")
    l.none("SELECT 1 FROM groups_native g LEFT JOIN territory_group t USING(group_id) WHERE t.group_id IS NULL OR t.capture_track IS NOT g.capture_track", "missing/inconsistent group territory")
    l.sql("CREATE VIEW geographic_reservations AS SELECT o.global_index,c.capture_track,c.capture_supported,t.role,t.territory,g.territory_mask,g.all_in_train,g.unknown_member_coordinate,g.min_dist_reserved_m,CASE WHEN t.role IS NULL OR t.role='unknown' OR g.unknown_member_coordinate IS NULL OR g.unknown_member_coordinate OR c.capture_supported IS NULL THEN 'unknown_closed' WHEN c.capture_supported AND c.capture_track=3 AND t.role='challenge' THEN 'test_challenge_closed' WHEN c.capture_supported AND c.capture_track IN (1,2) AND t.role='validation' THEN 'validation_reserved_closed' ELSE 'not_member_no_access_grant' END reservation FROM observations o JOIN native_rows r USING(global_index) JOIN captures c USING(capture_id) JOIN territory_capture t USING(capture_id) JOIN territory_group g USING(group_id)")


def policy_table(l,policies):
    l.sql("CREATE TABLE policies(purpose TEXT PRIMARY KEY,membership_rule TEXT,prior_access TEXT,marker_path TEXT,marker_sha256 TEXT,claims_freeze_sha256 TEXT,feature_access_authorized INTEGER CHECK(feature_access_authorized=0))")
    l.put("policies",policies,list(policies[0]))


def summary(l):
    def records(query):return [dict(r) for r in l.sql(query)]
    return dict(version=VERSION,status="metadata_identity_join_complete_all_features_closed",empirical_contract_qualified=False,gate_B_complete=False,
        counts={table:l.sql("SELECT count(*) FROM "+table).fetchone()[0] for table in ("observations","shards","native_rows","captures","groups_native","views_native","biel","biel_links")},
        native_tracks=records("SELECT c.capture_track,count(*) n FROM observations o JOIN native_rows r USING(global_index) JOIN captures c USING(capture_id) GROUP BY c.capture_track"),
        biel_splits=records("SELECT split,split_exclusion_reason,count(*) n FROM biel GROUP BY split,split_exclusion_reason"),
        coordinate_states=records("SELECT coordinate_status,count(*) n FROM match_keys GROUP BY coordinate_status"),
        biel_coordinate_states=records("SELECT camera_block_status,count(*) n FROM biel GROUP BY camera_block_status"),
        policies=records("SELECT * FROM policies"),
        unknowns=["Source/language/local confirmation populations unresolved and closed; geographic capture and group metadata bound separately.","No repeat-place, independent-repeat or model-training exposure qualification.","Repeat support needs a separately reviewed projection of source-qualified manifest capture_date and capture census_captured_at/year/season/creator_id; date_resolution/date_basis alone do not identify visits.","Biel split exposure is distinct from native capture partition exclusion.","All feature access closed even when an old confirmation marker exists.","City place is a spatial-cell index; global crop azimuth remains unqualified."],
        costs=l.a.cost_snapshot(),
        output_database_identity=l.a.database_identity,ownership_anchor=l.a.output_identity,
        source_bindings=l.a.files,absence_bindings=sorted(l.a.absent),limits=limits())


def limits():
    return dict(cpu_threads=1,batch_rows=4096,peak_rss_stop_bytes=4<<30,host_headroom_bytes=24<<30,disk_floor_bytes=40<<30,output_cap_bytes=OUTPUT_CAP,receipt_reserve_bytes=RECEIPT_RESERVE,journal_overhead_allowance_bytes=JOURNAL_OVERHEAD,max_seconds=1800)


def run(audit, **sources):
    """Internal fixture/admitted entry; fresh v3 generation and closed features."""
    with audit.ownership():
        try:
            return _run(audit, **sources)
        except BaseException as exc:
            audit.record_failure(exc)
            raise


def _run(audit,catalog=A.CATALOG,city=A.CITY,native=A.NATIVE,release=A.RELEASE,biel=A.BIEL):
    with catalogue_snapshot(audit,catalog) as source_db:
        paths,sel,split_sha=A.load_sources(audit,catalog,city,native,release,biel)
        policies=policy_metadata(audit,release)
        territory_sources(audit,paths,native,release)
        base=dict(version=VERSION,split_sha=split_sha,files={k:v["sha256"] for k,v in audit.files.items()},absent=sorted(audit.absent),limits=limits())
        declared_shards={r[0] for r in source_db.execute("SELECT stem FROM shards")}
        expected_inventory={p.name for p in (city/"store").glob("*.sidecar.parquet")}
        expected_receipts={p.name for p in (city/"store").glob("*.receipt.json")}
        require(expected_inventory=={s+".sidecar.parquet" for s in declared_shards} and expected_receipts=={s+".receipt.json" for s in declared_shards}, "source shard inventory changed")
        ledger=Ledger(audit)
        try:
            ledger.phase("01_candidates",base,lambda:candidates(ledger,paths,sel))
            ledger.phase("02_catalogue",base,lambda:catalogue(ledger,source_db,city))
            # Independent per-shard checkpoints. Every resume rebinds receipts
            # and sidecar bytes even when its projected verification is complete.
            for shard in ledger.sql("SELECT * FROM shards ORDER BY stem").fetchall():
                side=city/"store"/(shard["stem"]+".sidecar.parquet")
                receipt=city/"store"/(shard["stem"]+".receipt.json")
                audit.bind(receipt,shard["receipt_sha"]);audit.bind(side,shard["sidecar_sha"])
                ledger.phase("sidecar:"+shard["stem"],dict(base=base,shard=dict(shard)),lambda s=shard:sidecar(ledger,city,s))
            ledger.phase("03_native_rows",base,lambda:native_rows(ledger,paths))
            ledger.phase("04_native_dependence",base,lambda:native_dependence(ledger,paths))
            ledger.phase("04b_territories",base,lambda:territories(ledger,paths))
            ledger.phase("05_biel",base,lambda:biel_metadata(ledger,paths))
            ledger.phase("06_policy",base,lambda:policy_table(ledger,policies))
            ledger.phase("07_exposure",base,lambda:exposures(ledger))
            require(expected_inventory=={p.name for p in (city/"store").glob("*.sidecar.parquet")} and expected_receipts=={p.name for p in (city/"store").glob("*.receipt.json")}, "source shard inventory changed during join")
            ledger.verify_integrity()
            audit.close_bindings();audit.guard()
            result=summary(ledger)
            audit.write_json("summary.json",result)
            audit.guard()
            return result
        finally:
            active_error = sys.exc_info()[0] is not None
            try: ledger.close()
            except Exception:
                if not active_error: raise


def preflight(out,catalog=A.CATALOG,city=A.CITY,native=A.NATIVE,release=A.RELEASE,biel=A.BIEL):
    """Bounded metadata headers only. No candidate/native/Biel rows scanned."""
    out=prepare_output(out)
    audit=JoinAudit(out)
    with audit.ownership():
        return _preflight(audit,catalog,city,native,release,biel)


def _preflight(audit,catalog,city,native,release,biel):
    audit.guard()
    capacity = audit.read_json(OUTPUT_ROOT/"v3_capacity_plan_r2.json")
    require(capacity["margin_fits_main_cap"] and capacity["total_output_hard_cap_bytes"] == OUTPUT_CAP,
            "capacity evidence does not support configured allowance")
    for name, sha in capacity["source_bindings"].items():
        audit.bind(OUTPUT_ROOT/name, sha)
    policies=policy_metadata(audit,release)
    inputs=json.loads((native/"inputs.json").read_text())
    paths=dict(candidates=city/"candidates.parquet",manifest=Path(inputs["manifest"]["path"]),rows=native/"rows.parquet",captures=native/"captures_partition.parquet",groups=native/"groups_partition.parquet",views=native/"views.parquet",biel=biel/"metadata/partition.parquet")
    territory_sources(audit,paths,native,release,hash_tables=False)
    sources={}
    for key,path in paths.items():
        before=A.stamp(path)
        with pq.ParquetFile(path) as pf:
            require(set(COLUMNS[key])<=set(pf.schema_arrow.names),"preflight missing fields "+key)
            projected=sum(pf.metadata.row_group(i).column(pf.schema_arrow.get_field_index(c)).total_compressed_size for i in range(pf.metadata.num_row_groups) for c in COLUMNS[key])
            sources[key]=dict(stat=before,rows=pf.metadata.num_rows,row_groups=pf.metadata.num_row_groups,projected_compressed_bytes_one_full_pass=projected,columns=COLUMNS[key])
        require(A.stamp(path)==before,"source changed during footer preflight")
    sidecars=list((city/"store").glob("*.sidecar.parquet"));receipts=list((city/"store").glob("*.receipt.json"))
    inventory=dict(sidecars=len(sidecars),receipts=len(receipts),sidecar_bytes=sum(p.stat().st_size for p in sidecars),receipt_bytes=sum(p.stat().st_size for p in receipts),catalogue=A.stamp(catalog))
    # Read DB schema and counts only under a transaction. No full main-file hash
    # at preflight; the actual run separately binds it under the stable snapshot.
    with sqlite3.connect(Path(catalog).as_uri()+"?mode=ro",uri=True) as db:
        db.execute("PRAGMA query_only=ON");db.execute("BEGIN")
        inventory["journal_mode"]=db.execute("PRAGMA journal_mode").fetchone()[0]
        inventory["declared_shards"]=db.execute("SELECT count(*),sum(row_count) FROM shards").fetchone()
        require(inventory["journal_mode"]=="delete","catalogue preflight is not DELETE mode")
    if Path(catalog).resolve() == A.CATALOG.resolve():
        width = audit.read_json(OUTPUT_ROOT/"v3_biel_width_observation.json")
        require(inventory["declared_shards"][1] == capacity["city_rows"] and sources["biel"]["rows"] == capacity["biel_rows"],
                "capacity denominator changed; new width assessment needed")
        require(width["source_bindings"][str(paths["biel"].absolute())]["stat"] == sources["biel"]["stat"],
                "Biel width evidence source changed")
    total_hash=sum(x["stat"]["bytes"] for x in sources.values())+inventory["sidecar_bytes"]+inventory["receipt_bytes"]+inventory["catalogue"]["bytes"]
    projected=sum(x["projected_compressed_bytes_one_full_pass"] for x in sources.values())+sources["rows"]["projected_compressed_bytes_one_full_pass"]+inventory["sidecar_bytes"]
    mem=next(int(x.split()[1])*1024 for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
    fs=os.fstatvfs(audit.output_fd)
    report=dict(version=VERSION,status="preflight_only_real_join_not_run",sources=sources,inventory=inventory,policies=policies,policy_bindings=audit.files,
        reviewed_code_paths=sorted(str(p.absolute()) for p in {*POLICY_FILES,*HELPER_FILES,Path(__file__)}),
        resource_observation=dict(mem_available_bytes=mem,output_available_bytes=fs.f_bavail*fs.f_frsize,output_mount=audit.output_identity),limits=limits(),
        capacity_evidence=capacity,
        forecast=dict(full_source_hash_bytes=total_hash,projected_read_upper_bound_compressed_bytes=projected,
            io_seconds_at_20_MiB_s=(total_hash+projected)/(20<<20),python_sqlite_allowance_seconds=600,
            checkpoint_integrity_allowance_seconds=240,
            checkpoint_integrity_method="Each immutable table hashed canonically when its stage commits; every completed table verified once at resume and once at closure. Per-sidecar checkpoints have no owned tables. Schema/view/index SQL and exact object inventory bound. No whole DB hash per shard.",
            checkpoint_integrity_read_budget_bytes=2*capacity["main_hard_cap_bytes"],
            sqlite_main_and_rollback_write_allowance_bytes=2*capacity["main_hard_cap_bytes"]+JOURNAL_OVERHEAD,
            sqlite_summary_query_read_allowance_bytes=2*capacity["main_hard_cap_bytes"],
            sqlite_io_accounting="Main/journal writes and summary-query reads are included in the 600-second Python/SQLite allowance; canonical reads/serialization are included in the 240-second integrity allowance. These are bounded forecasts, not measured bandwidth guarantees.",
            pessimistic_wall_seconds=(total_hash+projected)/(20<<20)+840,
            uncertainty="Unmeasured projected decoding, SQLite inserts/indexes, canonical table hashing and source disk contention; allowances are estimates, not admission. Integrity passes count toward the 30-minute cap.",
            output_budget_bytes=OUTPUT_CAP,output_forecast="Measured widths and maximum Biel key multiplicity bound table/index/link allowances; 1.30 forecast margin fits main-file cap. Main-sized rollback payload plus separate 32 MiB journal overhead and 32 MiB receipts; overhead and total sizes monitored. Actual unfinished-table size remains unmeasured; hard cap aborts."),
        proposed_operation="One metadata-only full-city run, shared gate need 28 GiB, no GPU, one thread, 30 min, <=4 GiB RSS and <=3 GiB outputs. Fresh v3 output required; same-version per-shard and per-source transactions resume; all real features closed. Independent review and admission JSON required.",
        real_data_contract_qualified=False,gate_B_complete=False)
    audit.close_bindings(); audit.guard()
    audit.write_json("preflight.json",report)
    return report


def verify_admission(audit, admission):
    require(admission.get("approved") is True and admission.get("version")==VERSION and admission.get("scope")=="metadata_only_all_features_closed", "admission has wrong scope")
    require(admission.get("instrument_sha256")==audit.bind(Path(__file__))["sha256"], "admission instrument differs")
    require(admission.get("limits")==limits(), "admission resource limits differ")
    require(bool(admission.get("reviewer")) and isinstance(admission.get("preflight_path"),str) and isinstance(admission.get("preflight_sha256"),str), "missing independent preflight review binding")
    pre=audit.read_json(Path(admission["preflight_path"]),admission["preflight_sha256"])
    require(pre.get("version")==VERSION and pre.get("status")=="preflight_only_real_join_not_run", "wrong preflight generation")
    code_paths = {str(p.absolute()) for p in (*POLICY_FILES, *HELPER_FILES, Path(__file__))}
    require(set(pre.get("reviewed_code_paths", [])) == code_paths and
            code_paths <= set(pre["policy_bindings"]), "reviewed preflight missing imported helper/policy code bindings")
    require(pre.get("limits") == limits(), "reviewed preflight resource limits differ")
    audit.check_mount()
    expected_mount = pre["resource_observation"]["output_mount"]
    require(all(audit.output_identity[k] == expected_mount[k] for k in
                ("device", "mount_id", "parent_mount", "major_minor", "mount_root", "mountpoint", "filesystem")),
            "output mount differs from reviewed preflight")
    for rec in pre["sources"].values():
        require(A.stamp(rec["stat"]["path"])==rec["stat"], "source changed since reviewed preflight")
    require(A.stamp(pre["inventory"]["catalogue"]["path"])==pre["inventory"]["catalogue"], "catalogue changed since reviewed preflight")
    for path,rec in pre["policy_bindings"].items():
        audit.bind(path,rec["sha256"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("preflight","run"));parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--admission",type=Path)
    args=parser.parse_args()
    require(args.out.resolve().is_relative_to(OUTPUT_ROOT),"output outside owned external directory")
    prepare_output(args.out)
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    if args.mode=="preflight":
        result=preflight(args.out)
    else:
        audit=JoinAudit(args.out)
        with audit.ownership():
            require(args.admission is not None,"full-city run needs independent review admission")
            admission=json.loads(args.admission.read_text())
            verify_admission(audit,admission)
            result=run(audit)
    print(json.dumps(dict(status=result["status"],gate_B_complete=False,feature_access_authorized=False)))


if __name__=="__main__":main()
