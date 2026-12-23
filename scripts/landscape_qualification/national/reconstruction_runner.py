"""Transactional C1 runner; generated-only default plus a concrete regional seam.

One finite manifest-ordered partition commits its scalar image ledger, FP64
partition moments, external group updates and cursor in one SQLite transaction.
Resume verifies contents and replays aggregates from bounded contributions.
Neither a dense code bank nor per-image residual vectors are persisted.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sqlite3
import stat
import struct
import sys
import time

import numpy as np
import scipy

from . import reconstruction as K

VERSION = "c1_transactional_runner_v3"
SCOPE = "generated_synthetic_only"
SCHEMA = (
    "CREATE TABLE metadata(name TEXT PRIMARY KEY,payload TEXT NOT NULL,sha TEXT NOT NULL)",
    "CREATE TABLE manifest(ordinal INTEGER PRIMARY KEY,uid TEXT UNIQUE NOT NULL,payload TEXT NOT NULL,sha TEXT NOT NULL)",
    "CREATE TABLE partitions(partition_id INTEGER PRIMARY KEY,payload TEXT NOT NULL,sha TEXT NOT NULL)",
    "CREATE TABLE images(ordinal INTEGER PRIMARY KEY REFERENCES manifest(ordinal),uid TEXT UNIQUE NOT NULL,partition_id INTEGER NOT NULL REFERENCES partitions(partition_id),payload TEXT NOT NULL,sha TEXT NOT NULL)",
    "CREATE INDEX images_partition ON images(partition_id,ordinal)",
    "CREATE TABLE contributions(partition_id INTEGER NOT NULL REFERENCES partitions(partition_id),account TEXT NOT NULL,kind INTEGER NOT NULL,name TEXT NOT NULL,value TEXT NOT NULL,state BLOB NOT NULL,sha TEXT NOT NULL,PRIMARY KEY(partition_id,account,kind,name,value)) WITHOUT ROWID",
    "CREATE INDEX contributions_key ON contributions(account,kind,name,value,partition_id)",
    "CREATE TABLE groups(account TEXT NOT NULL,name TEXT NOT NULL,value TEXT NOT NULL,state BLOB NOT NULL,sha TEXT NOT NULL,PRIMARY KEY(account,name,value)) WITHOUT ROWID",
    "CREATE TABLE totals(account TEXT PRIMARY KEY,state BLOB NOT NULL,sha TEXT NOT NULL)",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(value):
    return K.canonical(value)


def _checked_json(text, checksum):
    K.require(sha(text.encode()) == checksum, "Saved JSON checksum differs")
    value = json.loads(text)
    K.require(_json(value) == text, "Noncanonical saved JSON")
    return value


@dataclass(frozen=True)
class ManifestEntry:
    ordinal: int
    image_uid: str
    slots: int
    keys: tuple
    input_sha256: str


def manifest_digest(entries):
    h = hashlib.sha256()
    for entry in entries:
        h.update((_json(asdict(entry)) + "\n").encode())
    return h.hexdigest()


@dataclass(frozen=True)
class ImageInput:
    """Original stored arrays; absent code rows must have no stored entries.

    `present` is the explicit joint dense/code availability flag. Missing target
    placeholders are never normalized or counted as measurements. Weight arrays
    are caller-assigned FP64 population masses, without local renormalization.
    """
    ordinal: int
    image_uid: str
    target: np.ndarray
    scale: np.ndarray | None
    indptr: np.ndarray
    indices: np.ndarray
    values: np.ndarray
    retained: np.ndarray
    present: np.ndarray
    weights: dict


def input_digest(record):
    arrays = {name: K.array_identity(getattr(record, name)) for name in
              ("target", "indptr", "indices", "values", "retained", "present")}
    arrays["scale"] = None if record.scale is None else K.array_identity(record.scale)
    arrays["weights"] = {name: K.array_identity(value) for name, value in sorted(record.weights.items())}
    return K.fingerprint(dict(ordinal=record.ordinal, image_uid=record.image_uid, arrays=arrays))


@dataclass(frozen=True)
class RunnerContract:
    """Every scientific choice is required. Names do not infer capture weights."""
    scope: str
    accounts: tuple
    key_names: tuple
    source_sha256: str
    manifest_sha256: str
    manifest_images: int

    def __post_init__(self):
        K.require(self.scope == SCOPE, "Only generated synthetic streams are admitted")
        K.require(type(self.manifest_images) is int and self.manifest_images > 0, "Finite manifest required")
        K.require(isinstance(self.accounts, tuple) and len(self.accounts) == 2,
                  "Exactly two explicit weight accounts are required")
        K.require(all(isinstance(x, tuple) and len(x) == 2 and isinstance(x[0], str) and x[0]
                      and isinstance(x[1], K.AccountBinding) for x in self.accounts), "Invalid accounts")
        K.require(len({n for n, _ in self.accounts}) == 2 and len({b.weight_policy for _, b in self.accounts}) == 2,
                  "Account names and weight policies must be distinct")
        common = [{k: v for k, v in vars(b).items() if k not in ("weight_policy", "zero_target_policy")}
                  for _, b in self.accounts]
        K.require(common[0] == common[1], "Accounts must describe the same input population and family")
        K.require(isinstance(self.key_names, tuple) and self.key_names and len(set(self.key_names)) == len(self.key_names)
                  and all(isinstance(k, str) and k for k in self.key_names), "Explicit fixed group schema required")
        for digest in (self.source_sha256, self.manifest_sha256):
            K.require(isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest),
                      "Content identities must be SHA-256 hex")


@dataclass(frozen=True)
class Limits:
    max_images: int
    max_slots: int
    max_nnz: int
    max_input_bytes: int
    partition_images: int
    max_partition_groups: int
    max_total_groups: int
    max_output_bytes: int
    min_free_bytes: int
    max_rss_bytes: int
    max_seconds: float
    sqlite_cache_bytes: int

    def __post_init__(self):
        for name, value in vars(self).items():
            if name == "max_seconds":
                K.require(type(value) in (int, float) and math.isfinite(value) and value > 0, "Invalid duration")
            else:
                K.require(type(value) is int and value > 0, "Positive integer limit required: " + name)
        K.require(self.max_output_bytes >= 1 << 20 and self.sqlite_cache_bytes <= self.max_rss_bytes,
                  "Invalid SQLite resource budget")


def _pack(moment):
    moment._validate()
    header = _json(dict(dimension=moment.dimension, n=moment.n, weight=moment.weight, weight2=moment.weight2)).encode()
    return struct.pack("<I", len(header)) + header + np.stack(
        [getattr(moment, name) for name in K.WeightedMoments.fields]).astype("<f8", copy=False).tobytes()


def _unpack(blob, checksum, dimension):
    K.require(sha(blob) == checksum and len(blob) >= 4, "Saved FP64 moment checksum differs")
    n = struct.unpack("<I", blob[:4])[0]
    K.require(0 < n < 4096 and len(blob) == 4 + n + 56 * dimension, "Saved FP64 moment geometry differs")
    head = json.loads(blob[4:4 + n])
    K.require(set(head) == {"dimension", "n", "weight", "weight2"} and head["dimension"] == dimension,
              "Saved moment header differs")
    moment = K.WeightedMoments(dimension)
    moment.n, moment.weight, moment.weight2 = head["n"], head["weight"], head["weight2"]
    values = np.frombuffer(blob, dtype="<f8", offset=4 + n).reshape(7, dimension)
    for name, value in zip(K.WeightedMoments.fields, values):
        setattr(moment, name, value.astype(np.float64, copy=True))
    moment._validate()
    return moment


def _surface(path):
    """Directory identity plus Linux mount identity; no replacement-mount writes."""
    path = Path(path).resolve(strict=True)
    st = path.stat()
    candidates = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        fields = line.split()
        mount = fields[4]
        for code, value in (("\\040", " "), ("\\011", "\t"), ("\\012", "\n"), ("\\134", "\\")):
            mount = mount.replace(code, value)
        if path.is_relative_to(mount):
            candidates.append((len(mount), fields[0], fields[2], mount))
    K.require(bool(candidates), "Output mount identity unavailable")
    _, mount_id, device, mount = max(candidates)
    return dict(path=str(path), inode=st.st_ino, st_dev=st.st_dev, mount_id=mount_id, device=device, mount=mount)


def _io():
    return {k: int(v) for k, v in (line.split(":") for line in Path("/proc/self/io").read_text().splitlines())}


def _file_identity(fd):
    st = os.fstat(fd)
    K.require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, "Owned file must be regular with one link")
    return dict(device=st.st_dev, inode=st.st_ino)


class ReconstructionRunner:
    """Owned writer. The source protocol is binding(), manifest(), read(ordinal).

    The default path admits only bounded generated streams. A separate concrete
    regional operation validates its exact admission before using this machinery;
    neither declaring a scope nor constructing this runner grants actual access.
    Wall/RSS guards are checked between bounded operations and by SQLite's
    progress handler; they are soft stop limits, not operating-system quotas.
    """
    def __init__(self, out, contract, limits, source, decoders, *, regional_operation=None):
        # No arbitrary scope/callback is accepted. The concrete regional module
        # validates its live owned operation before any runner output is opened.
        self.regional_operation = regional_operation
        if regional_operation is None:
            K.require(type(contract) is RunnerContract and contract.scope == SCOPE,
                      "Only generated synthetic streams are admitted by default")
            self.report_prefix = "synthetic"
            self.measurement_scope = "generated_synthetic_measurement_not_a_production_forecast"
            self.expected_source_scope = SCOPE
        else:
            from . import reconstruction_operation as operation
            labels = operation.authorize_runner(regional_operation, out, contract, limits, source, decoders)
            self.report_prefix, self.measurement_scope, self.expected_source_scope = labels
        self.out, self.contract, self.limits, self.source = Path(out), contract, limits, source
        self.decoders = dict(decoders)
        self.names = tuple(n for n, _ in contract.accounts)
        self.bindings = dict(contract.accounts)
        K.require(set(self.decoders) == set(self.names), "Missing decoder account")
        K.require(contract.manifest_images <= limits.max_images, "Manifest exceeds admitted image budget")
        for name, decoder in self.decoders.items():
            K.require(decoder.binding == self.bindings[name], "Decoder/account binding differs")
        first = self.decoders[self.names[0]]
        for decoder in self.decoders.values():
            K.require(decoder.identity["weights"] == first.identity["weights"] and decoder.identity["bias"] == first.identity["bias"],
                      "Shared decode requires identical dictionary and bias")
        self.dimension = first.weights.shape[1]
        self.started, self.cpu_started, self.io_started = time.monotonic(), time.process_time(), _io()
        self.metrics = dict(stages={}, counters={}, peak_output_bytes=0)
        self.last_guard, self.progress_error, self.db, self.lock = 0.0, None, None, None
        self.dir_fd, self.db_fd, self.files = None, None, {}
        self.owner_pid = os.getpid()
        self.out.mkdir(parents=True, exist_ok=True)
        self.surface = _surface(self.out)
        try:
            # A directory-descriptor flock survives replacement of writer.lock.
            # This is cooperative Linux ownership, not an atomic filesystem
            # defence against arbitrary external rename/write races.
            self.dir_fd = os.open(self.out, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
            fcntl.flock(self.dir_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.guard()
            self.lock = self._open_owned("writer.lock")
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.db_fd = self._open_owned("account.sqlite")
            self.guard()
            with self.stage("source_and_code_binding"):
                identity = source.binding()
                K.require(identity.get("scope") == self.expected_source_scope and K.fingerprint(identity) == contract.source_sha256,
                          "Admitted source binding differs")
                files = [Path(__file__), Path(K.__file__)]
                self.binding = dict(version=VERSION, contract=asdict(contract), limits=asdict(limits),
                                    source=identity, decoders={n: dict(identity=d.identity, max_rows=d.max_rows,
                                    max_nnz=d.max_nnz, max_nnz_per_row=d.max_nnz_per_row) for n, d in self.decoders.items()},
                                    code={p.name: sha(p.read_bytes()) for p in files}, output=self.surface,
                                    output_files=self.files,
                                    runtime=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                                    sqlite=sqlite3.sqlite_version, byteorder=sys.byteorder,
                                    threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}),
                                    schema=SCHEMA, moment_format="seven_little_endian_fp64_vectors_v1")
                self.binding_sha = K.fingerprint(self.binding)
            self.db = sqlite3.connect(self.out / "account.sqlite", timeout=0)
            self.guard()
            existing = self.db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            if existing:
                # Reject a replaced file/lock on resume before application
                # writes or persistent SQLite configuration changes.
                K.require(self._meta("binding") == json.loads(_json(self.binding)),
                          "Changed runner contract/source/code/output binding")
            self.db.execute("PRAGMA journal_mode=DELETE")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.execute("PRAGMA temp_store=MEMORY")
            self.db.execute("PRAGMA threads=0")
            self.db.execute(f"PRAGMA cache_size=-{max(1, limits.sqlite_cache_bytes // 1024)}")
            page = self.db.execute("PRAGMA page_size").fetchone()[0]
            # Reserve two main-file equivalents plus 64 KiB for the rollback
            # journal/headers. The flat-directory guard checks actual sizes too.
            self.db.execute(f"PRAGMA max_page_count={(limits.max_output_bytes - (64 << 10)) // (3 * page)}")
            self.db.set_progress_handler(self._progress, 10000)
            if not existing:
                self._initialize()
            with self.stage("resume_integrity_readback_and_group_replay"):
                self.verify()
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.db is not None:
            self.db.close(); self.db = None
        if self.lock is not None:
            os.close(self.lock); self.lock = None
        if self.db_fd is not None:
            os.close(self.db_fd); self.db_fd = None
        if self.dir_fd is not None:
            os.close(self.dir_fd); self.dir_fd = None

    def _open_owned(self, name):
        fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=self.dir_fd)
        try:
            self.files[name] = _file_identity(fd)
        except BaseException:
            os.close(fd)
            raise
        return fd

    @contextmanager
    def stage(self, name):
        wall, cpu = time.monotonic(), time.process_time()
        try:
            yield
        finally:
            r = self.metrics["stages"].setdefault(name, dict(calls=0, wall_seconds=0.0, cpu_seconds=0.0))
            r["calls"] += 1; r["wall_seconds"] += time.monotonic() - wall; r["cpu_seconds"] += time.process_time() - cpu

    def count(self, name, amount=1):
        self.metrics["counters"][name] = self.metrics["counters"].get(name, 0) + amount

    def guard(self):
        if self.regional_operation is not None:
            self.regional_operation.guard()
        K.require(os.getpid() == self.owner_pid and self.dir_fd is not None, "Runner ownership unavailable in this process")
        K.require(_surface(self.out) == self.surface, "Output directory/mount identity changed")
        directory = os.fstat(self.dir_fd)
        K.require((directory.st_dev, directory.st_ino) == (self.surface["st_dev"], self.surface["inode"]),
                  "Opened output directory identity changed")
        for name, fd in (("writer.lock", self.lock), ("account.sqlite", self.db_fd)):
            if fd is None:
                continue
            try:
                current = os.stat(name, dir_fd=self.dir_fd, follow_symlinks=False)
            except FileNotFoundError as error:
                raise K.ReconstructionContractError(f"Owned {name} identity changed: missing file") from error
            K.require(stat.S_ISREG(current.st_mode) and current.st_nlink == 1
                      and dict(device=current.st_dev, inode=current.st_ino) == self.files[name]
                      and _file_identity(fd) == self.files[name], f"Owned {name} identity changed")
        K.require(time.monotonic() - self.started <= self.limits.max_seconds, "Runner wall limit reached")
        K.require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= self.limits.max_rss_bytes,
                  "Runner process peak RSS exceeds limit")
        fs = os.statvfs(self.out)
        K.require(fs.f_bavail * fs.f_frsize >= self.limits.min_free_bytes, "Output free-space floor reached")
        size = 0
        for path in self.out.iterdir():
            K.require(path.name in ("writer.lock", "account.sqlite", "account.sqlite-journal")
                      and path.is_file() and not path.is_symlink(), "Unexpected owned output entry")
            size += path.stat().st_size
        self.metrics["peak_output_bytes"] = max(self.metrics["peak_output_bytes"], size)
        K.require(size <= self.limits.max_output_bytes, "Owned output budget exceeded")

    def _progress(self):
        try:
            if time.monotonic() - self.last_guard > 0.1:
                self.guard(); self.last_guard = time.monotonic()
            return 0
        except Exception as error:
            self.progress_error = str(error)
            return 1

    def _put_meta(self, name, value):
        payload = _json(value)
        self.db.execute("INSERT OR REPLACE INTO metadata VALUES (?,?,?)", (name, payload, sha(payload.encode())))

    def _meta(self, name):
        self.guard()
        row = self.db.execute("SELECT payload,sha FROM metadata WHERE name=?", (name,)).fetchone()
        K.require(row is not None, "Missing runner checkpoint metadata")
        return _checked_json(*row)

    def _entry(self, entry, ordinal):
        K.require(isinstance(entry, ManifestEntry) and type(entry.ordinal) is int and entry.ordinal == ordinal,
                  "Skipped/reordered manifest ordinal")
        K.require(isinstance(entry.image_uid, str) and entry.image_uid and type(entry.slots) is int
                  and 0 < entry.slots <= self.limits.max_slots, "Invalid image identity/slot count")
        K.require(isinstance(entry.keys, tuple) and tuple(k for k, _ in entry.keys) == self.contract.key_names
                  and all(isinstance(v, str) and v for _, v in entry.keys), "Manifest key schema differs")
        K.require(isinstance(entry.input_sha256, str) and len(entry.input_sha256) == 64
                  and all(c in "0123456789abcdef" for c in entry.input_sha256), "Missing original-input digest")
        payload = _json(asdict(entry))
        K.require(len(payload.encode()) <= 65536, "Manifest entry exceeds text budget")
        return payload

    def _initialize(self):
        with self.stage("manifest_read_hash_and_initial_transaction"):
            self.db.execute("BEGIN IMMEDIATE")
            try:
                for sql in SCHEMA:
                    self.db.execute(sql)
                h, count = hashlib.sha256(), 0
                for count, entry in enumerate(self.source.manifest(), 1):
                    self.guard()
                    K.require(count <= self.contract.manifest_images, "Manifest has extra images")
                    payload = self._entry(entry, count - 1)
                    h.update((payload + "\n").encode())
                    self.db.execute("INSERT INTO manifest VALUES (?,?,?,?)",
                                    (entry.ordinal, entry.image_uid, payload, sha(payload.encode())))
                K.require(count == self.contract.manifest_images and h.hexdigest() == self.contract.manifest_sha256,
                          "Manifest population/content differs")
                self._put_meta("binding", self.binding)
                self._put_meta("cursor", dict(next_ordinal=0, next_partition=0, chain=self.binding_sha, group_count=0))
                for name in self.names:
                    blob = _pack(K.WeightedMoments(self.dimension))
                    self.db.execute("INSERT INTO totals VALUES (?,?,?)", (name, blob, sha(blob)))
                self.guard(); self.db.commit()
            except BaseException:
                self.db.rollback(); raise
        self.count("manifest_input_passes")

    def _read(self, entry):
        with self.stage("input_read_validate_and_hash"):
            record = self.source.read(entry["ordinal"])
            self.guard()
            K.require(isinstance(record, ImageInput) and type(record.ordinal) is int and record.ordinal == entry["ordinal"]
                      and record.image_uid == entry["image_uid"], "Input identity differs from manifest")
            arrays = [getattr(record, k) for k in ("target", "indptr", "indices", "values", "retained", "present")]
            arrays += ([] if record.scale is None else [record.scale]) + list(record.weights.values())
            K.require(all(isinstance(a, np.ndarray) for a in arrays), "Original NumPy arrays required")
            size = sum(a.nbytes for a in arrays)
            K.require(size <= self.limits.max_input_bytes and len(record.values) <= self.limits.max_nnz,
                      "Image input exceeds byte/nonzero budget; rebudget without dropping rows")
            slots = entry["slots"]
            K.require(record.target.shape == (slots, self.dimension) and record.indptr.shape == (slots + 1,)
                      and record.retained.shape == record.present.shape == (slots,)
                      and record.retained.dtype == record.present.dtype == np.bool_, "Input slot geometry differs")
            K.require(set(record.weights) == set(self.names) and all(w.dtype == np.float64 and w.shape == (slots,)
                      and np.isfinite(w).all() and np.all(w >= 0) for w in record.weights.values()),
                      "Explicit finite FP64 account weights required")
            K.require(np.all(np.diff(record.indptr)[~record.present] == 0), "Missing codes cannot contain stored entries")
            K.require(input_digest(record) == entry["input_sha256"], "Original image contents changed")
            self.count("source_images_read")
            self.count("generated_input_array_bytes" if self.regional_operation is None else "input_array_bytes", size)
            return record

    def _compute(self, entry, accounts):
        record = self._read(entry)
        with self.stage("target_normalization"):
            target = np.zeros((entry["slots"], self.dimension), np.float32)
            family = self.bindings[self.names[0]].family
            if family == "region":
                K.require(record.scale is not None and record.scale.shape == (entry["slots"],), "Missing original regional scales")
                target[record.present] = K.region_target(record.target[record.present], record.scale[record.present],
                                                        max_rows=self.limits.max_slots)[0]
            else:
                K.require(record.scale is None, "Scene rows must not have a new normalization scale")
                target[record.present] = K.scene_target(record.target[record.present], max_rows=self.limits.max_slots)
        with self.stage("stored_code_decode_once"):
            decoder = self.decoders[self.names[0]]
            decoded, zero = decoder.decode(record.indptr, record.indices, record.values, binding=decoder.binding)
            self.count("decoder_calls")
        ledger = dict(ordinal=entry["ordinal"], image_uid=entry["image_uid"], input_sha256=entry["input_sha256"], accounts={})
        with self.stage("dispositions_and_both_weight_accounts"):
            for name in self.names:
                eligible, counts = K.image_dispositions(retained=record.retained, input_present=record.present,
                                                       target=target, zero_code=zero, binding=self.bindings[name])
                ledger["accounts"][name] = accounts[name].add_image(
                    entry["ordinal"], entry["image_uid"], target, decoded, record.weights[name], eligible, counts,
                    dict(entry["keys"]), binding=self.bindings[name], decoder_digest=self.decoders[name].digest)
                self.count("image_weight_reductions")
        return ledger

    def _save_contribution(self, partition, name, kind, key, value, moment, h):
        blob = _pack(moment); checksum = sha(blob)
        self.db.execute("INSERT INTO contributions VALUES (?,?,?,?,?,?,?)", (partition, name, kind, key, value, blob, checksum))
        h.update((_json([name, kind, key, value, checksum]) + "\n").encode())
        table, where, params = ("totals", "account=?", (name,)) if kind == 0 else (
            "groups", "account=? AND name=? AND value=?", (name, key, value))
        old = self.db.execute(f"SELECT state,sha FROM {table} WHERE {where}", params).fetchone()
        aggregate = K.WeightedMoments(self.dimension) if old is None else _unpack(*old, self.dimension)
        aggregate.merge(moment); merged = _pack(aggregate)
        if kind == 0:
            self.db.execute("UPDATE totals SET state=?,sha=? WHERE account=?", (merged, sha(merged), name))
        else:
            if old is None:
                K.require(self._group_count < self.limits.max_total_groups,
                          "External group budget exhausted; no groups may be dropped")
                self._group_count += 1
            self.db.execute("INSERT OR REPLACE INTO groups VALUES (?,?,?,?,?)", (name, key, value, merged, sha(merged)))
        self.count("external_moment_updates")

    def _partition(self, cursor, hook):
        first = cursor["next_ordinal"]
        last = min(self.contract.manifest_images, first + self.limits.partition_images)
        partition = cursor["next_partition"]
        self._group_count = cursor["group_count"]
        accounts = {n: K.KeyedAccount(b, self.decoders[n].digest, self.dimension, self.contract.key_names,
                    max_groups=self.limits.max_partition_groups, start_ordinal=first, max_rows=self.limits.max_slots)
                    for n, b in self.contract.accounts}
        self.db.execute("BEGIN IMMEDIATE")
        try:
            # Deferred header is replaced before commit; foreign keys stay valid.
            self.db.execute("INSERT INTO partitions VALUES (?,?,?)", (partition, "pending", "pending"))
            image_hash = hashlib.sha256()
            for ordinal in range(first, last):
                self.guard()
                row = self.db.execute("SELECT payload,sha FROM manifest WHERE ordinal=?", (ordinal,)).fetchone()
                entry = _checked_json(*row)
                payload = _json(self._compute(entry, accounts)); checksum = sha(payload.encode())
                with self.stage("image_ledger_insert"):
                    self.db.execute("INSERT INTO images VALUES (?,?,?,?,?)", (ordinal, entry["image_uid"], partition, payload, checksum))
                image_hash.update((_json([ordinal, checksum]) + "\n").encode())
                if hook:
                    hook("after_image_insert", ordinal)
            with self.stage("partition_serialization_external_group_merge"):
                moment_hash = hashlib.sha256()
                for name in sorted(self.names):
                    account = accounts[name]
                    self._save_contribution(partition, name, 0, "", "", account.total, moment_hash)
                    for (key, value), moment in sorted(account.groups.items()):
                        self._save_contribution(partition, name, 1, key, value, moment, moment_hash)
                header = dict(partition=partition, first=first, stop=last, images_sha256=image_hash.hexdigest(),
                              contributions_sha256=moment_hash.hexdigest(), previous=cursor["chain"])
                text = _json(header); chain = sha(text.encode())
                self.db.execute("UPDATE partitions SET payload=?,sha=? WHERE partition_id=?", (text, chain, partition))
                self._put_meta("cursor", dict(next_ordinal=last, next_partition=partition + 1,
                                              chain=chain, group_count=self._group_count))
            if hook:
                hook("before_commit", last)
            with self.stage("transaction_commit_flush"):
                self.guard(); self.db.commit()
            self.count("partitions_committed"); self.count("images_committed", last - first)
        except BaseException:
            self.db.rollback(); self.count("partitions_rolled_back"); raise
        with self.stage("committed_partition_readback"):
            self._verify_partition(partition, cursor["chain"], first)
        if hook:
            hook("after_commit", last)

    def _verify_partition(self, partition, previous, first):
        row = self.db.execute("SELECT payload,sha FROM partitions WHERE partition_id=?", (partition,)).fetchone()
        K.require(row is not None, "Missing committed partition")
        header = _checked_json(*row)
        stop = min(self.contract.manifest_images, first + self.limits.partition_images)
        K.require(set(header) == {"partition", "first", "stop", "images_sha256", "contributions_sha256", "previous"}
                  and (header["partition"], header["first"], header["stop"], header["previous"]) == (partition, first, stop, previous),
                  "Partition sequence/header differs")
        h, count = hashlib.sha256(), 0
        for ordinal, uid, payload, checksum in self.db.execute(
                "SELECT ordinal,uid,payload,sha FROM images WHERE partition_id=? ORDER BY ordinal", (partition,)):
            self.guard(); record = _checked_json(payload, checksum)
            m = self.db.execute("SELECT uid,payload,sha FROM manifest WHERE ordinal=?", (ordinal,)).fetchone()
            K.require(m is not None, "Image absent from manifest")
            entry = _checked_json(m[1], m[2])
            K.require(ordinal == first + count and ordinal < stop and uid == m[0]
                      and record["ordinal"] == ordinal and record["image_uid"] == uid
                      and record["input_sha256"] == entry["input_sha256"] and set(record["accounts"]) == set(self.names),
                      "Image-ledger/manifest accounting differs")
            for name, account in record["accounts"].items():
                K.require(account["ordinal"] == ordinal and account["image_uid"] == uid
                          and account["binding"] == self.bindings[name].digest
                          and account["decoder_digest"] == self.decoders[name].digest
                          and account["keys"] == dict(entry["keys"]) and account["counts"]["total_slots"] == entry["slots"],
                          "Saved image account binding differs")
            h.update((_json([ordinal, checksum]) + "\n").encode()); count += 1
        K.require(count == stop - first and h.hexdigest() == header["images_sha256"], "Partition image ledger changed")
        h, totals = hashlib.sha256(), set()
        for name, kind, key, value, blob, checksum in self.db.execute(
                "SELECT account,kind,name,value,state,sha FROM contributions WHERE partition_id=? ORDER BY account,kind,name,value", (partition,)):
            self.guard(); _unpack(blob, checksum, self.dimension)
            K.require(name in self.names and ((kind == 0 and key == value == "") or
                      (kind == 1 and key in self.contract.key_names and bool(value))), "Unknown saved contribution key")
            if kind == 0:
                totals.add(name)
            h.update((_json([name, kind, key, value, checksum]) + "\n").encode())
        K.require(totals == set(self.names) and h.hexdigest() == header["contributions_sha256"], "Partition contributions changed")
        self.count("partition_integrity_reads")
        return stop, row[1]

    def verify(self):
        """Full bounded saved-content pass; group replay preserves partition order."""
        self.guard()
        K.require(self.db.execute("PRAGMA quick_check").fetchall() == [("ok",)]
                  and not self.db.execute("PRAGMA foreign_key_check").fetchone(), "SQLite integrity failure")
        actual = {r[0] for r in self.db.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL")}
        K.require(actual == set(SCHEMA), "Runner SQLite schema changed")
        K.require(self._meta("binding") == json.loads(_json(self.binding)), "Changed runner contract/source/code/output binding")
        K.require({r[0] for r in self.db.execute("SELECT name FROM metadata")} == {"binding", "cursor"}, "Unexpected checkpoint metadata")
        h, count = hashlib.sha256(), 0
        for ordinal, uid, payload, checksum in self.db.execute("SELECT ordinal,uid,payload,sha FROM manifest ORDER BY ordinal"):
            self.guard(); entry = _checked_json(payload, checksum)
            K.require(ordinal == count and entry["ordinal"] == count and uid == entry["image_uid"], "Saved manifest order differs")
            h.update((payload + "\n").encode()); count += 1
        K.require(count == self.contract.manifest_images and h.hexdigest() == self.contract.manifest_sha256,
                  "Saved manifest content differs")
        cursor = self._meta("cursor")
        K.require(set(cursor) == {"next_ordinal", "next_partition", "chain", "group_count"}, "Invalid cursor schema")
        count = self.db.execute("SELECT count(*) FROM partitions").fetchone()[0]
        first, chain = 0, self.binding_sha
        for partition in range(count):
            first, chain = self._verify_partition(partition, chain, first)
        group_count = self.db.execute("SELECT count(*) FROM groups").fetchone()[0]
        K.require(cursor == dict(next_ordinal=first, next_partition=count, chain=chain, group_count=group_count)
                  and self.db.execute("SELECT count(*) FROM images").fetchone()[0] == first, "Cursor/image transaction differs")
        K.require(group_count <= self.limits.max_total_groups,
                  "Saved external group budget exceeded")
        # Indexed anti-joins avoid materializing the complete national key set
        # in an in-memory DISTINCT/EXCEPT temporary tree.
        K.require(not self.db.execute("SELECT 1 FROM groups g WHERE NOT EXISTS (SELECT 1 FROM contributions c WHERE c.account=g.account AND c.kind=1 AND c.name=g.name AND c.value=g.value) LIMIT 1").fetchone()
                  and not self.db.execute("SELECT 1 FROM contributions c WHERE c.kind=1 AND NOT EXISTS (SELECT 1 FROM groups g WHERE g.account=c.account AND g.name=c.name AND g.value=c.value) LIMIT 1").fetchone(),
                  "External group coverage differs")
        K.require({r[0] for r in self.db.execute("SELECT account FROM totals")} == set(self.names), "Total account coverage differs")
        # Exactly one group's history and moment reside in memory, irrespective
        # of the number of repeated capture/place keys across partitions.
        for table, kind in (("groups", 1), ("totals", 0)):
            query = "SELECT account,name,value,state,sha FROM groups ORDER BY account,name,value" if kind else "SELECT account,'','',state,sha FROM totals ORDER BY account"
            for name, key, value, blob, checksum in self.db.execute(query):
                self.guard(); _unpack(blob, checksum, self.dimension)
                replay = K.WeightedMoments(self.dimension)
                for part_blob, part_sha in self.db.execute(
                        "SELECT state,sha FROM contributions WHERE account=? AND kind=? AND name=? AND value=? ORDER BY partition_id",
                        (name, kind, key, value)):
                    replay.merge(_unpack(part_blob, part_sha, self.dimension)); self.count("replayed_partition_moments")
                K.require(_pack(replay) == blob, "Saved aggregate differs from committed partition replay")
        self.count("full_saved_integrity_passes")
        self.guard()

    def run(self, *, stop_after_partitions=None, fault_hook=None):
        """Complete the frozen manifest, or stop at a requested transaction boundary.

        fault_hook is for synthetic crash injection only; it grants no access.
        """
        self.guard()
        K.require(stop_after_partitions is None or (type(stop_after_partitions) is int and stop_after_partitions > 0),
                  "Invalid finite partition limit")
        completed = 0
        while self._meta("cursor")["next_ordinal"] < self.contract.manifest_images:
            self.guard()
            K.require(K.fingerprint(self.source.binding()) == self.contract.source_sha256, "Source changed between partitions")
            self._partition(self._meta("cursor"), fault_hook)
            completed += 1
            if stop_after_partitions is not None and completed >= stop_after_partitions:
                break
        with self.stage("final_integrity_readback_and_group_replay"):
            self.verify()
        with self.stage("image_ledger_coverage_readback"):
            coverage = {name: {} for name in self.names}
            for record in self.image_records():
                for name in self.names:
                    for field, value in record["accounts"][name]["counts"].items():
                        coverage[name][field] = coverage[name].get(field, 0) + value
        cursor = self._meta("cursor")
        return dict(status=self.report_prefix + ("_complete" if cursor["next_ordinal"] == self.contract.manifest_images else "_checkpoint"),
                    **{("feature_access_authorized" if self.regional_operation is None else "additional_feature_access_authorized"): False},
                    gate_B_complete=False, binding_sha256=self.binding_sha,
                    cursor=cursor, coverage=coverage,
                    totals={name: self.total(name).scalars() for name in self.names}, costs=self.costs())

    def total(self, account):
        self.guard()
        row = self.db.execute("SELECT state,sha FROM totals WHERE account=?", (account,)).fetchone()
        K.require(row is not None, "Unknown account")
        return _unpack(*row, self.dimension)

    def groups(self, account):
        """Stream retained FP64 keyed moments without materializing a group bank."""
        self.guard()
        for key, value, blob, checksum in self.db.execute("SELECT name,value,state,sha FROM groups WHERE account=? ORDER BY name,value", (account,)):
            self.guard()
            yield key, value, _unpack(blob, checksum, self.dimension)

    def image_records(self):
        self.guard()
        for payload, checksum in self.db.execute("SELECT payload,sha FROM images ORDER BY ordinal"):
            self.guard()
            yield _checked_json(payload, checksum)

    def costs(self):
        self.guard()
        io = _io()
        return dict(scope=self.measurement_scope, **self.metrics,
                    wall_seconds=time.monotonic() - self.started, cpu_seconds=time.process_time() - self.cpu_started,
                    process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                    process_io_delta={key: value - self.io_started.get(key, 0) for key, value in io.items()},
                    sqlite_main_bytes=(self.out / "account.sqlite").stat().st_size, sqlite_pages=self.db.execute("PRAGMA page_count").fetchone()[0],
                    limits=asdict(self.limits), guard_semantics="soft checks between bounded operations; no OS hard quota",
                    storage="one authoritative SQLite database; bounded temporary rollback journal; no standing duplicate",
                    cpu_threads="must be externally fixed before importing numerical libraries", gpu_used=False,
                    outside_runner_costs=["input generation or acquisition and manifest/capture-weight census",
                    "decoder loading, copying and initial content hashing before construction",
                    "independent direct numerical verification and any separately requested distributions/figures",
                    "close-time filesystem work after this returned report; service/coexistence guards for a future real pilot"])
