"""Capture-complete date/acquisition metadata attachment to a qualified city ledger.

This module currently exposes generated-fixture execution only. It does not read
features or qualify independent visits. The reviewed identity_join storage engine
owns transactions, immutable stage digests, directory/database identity and limits.
An actual metadata preflight/admission must be independently reviewed before a
real-source entry point is enabled.
"""
from __future__ import annotations

from pathlib import Path
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
import sqlite3
import stat

from scripts.landscape_qualification.national import identity_join as J

VERSION = "repeat_metadata_attachment_v2"
FIXTURE_VERSION = "generated_repeat_fixture_v1"
FIXTURE_MARKER = b"landscape_generated_fixture"
RECEIPT_BYTES = 64 << 10
SOURCE_ROLES = {"c0", "captures", "rows", "manifest"}
MAX_CITY_ROWS = 300_000
MAX_CAPTURES = 300_000
MAX_EXPORT_ROWS = 2_000_000
MANIFEST_COLUMNS = [*J.A.IDENTITY_FIELDS, "pano_id", "mapillary_image_id", "capture_date"]
ROW_COLUMNS = ["global_index", "capture_id", "canonical_row", "row_role", "source_code", "view_slot"]
CAPTURE_COLUMNS = ["capture_id", "capture_key", "group_id", "source_code", "sequence_id",
                   "creator_id", "capture_track", "date_resolution", "date_basis",
                   "season", "year", "census_captured_at", "census_matched", "n_rows"]
CAPTURE_SHARED = ["capture_id", "capture_key", "group_id", "source_code", "sequence_id",
                  "capture_track", "date_resolution", "date_basis"]
# Frozen producer plausibility interval, not a newly chosen repeat-time gap.
CENSUS_MIN_MS = 946_684_800_000
CENSUS_MAX_MS = 1_790_985_599_999


def require(ok, text):
    J.require(ok, text)


def _exact_path(path):
    path = Path(path).absolute()
    require(path == path.resolve(strict=True), "symlink/aliased generated path denied")
    return path


def _file_stamp(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_nlink)


def _sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


class GeneratedSources:
    """Pinned, explicitly marked fixture inputs, disjoint from every output role.

    These receipts are producer assertions, not proof against a caller deliberately
    relabelling real data. No actual-source entry point or admission is supplied.
    Advisory directory/file locks coordinate cooperating producers; a SQLite read
    transaction additionally prevents a DELETE-mode writer from committing while
    C0 is bound/read. Path/inode/metadata/sidecar closure is checked throughout.
    """
    def __init__(self, audit, paths, expected_hashes, fixture_root, fixture_receipt):
        self.audit, self.fds, self.directories, self.files = audit, [], {}, {}
        self.db = None
        try:
            self.root = _exact_path(fixture_root)
            self.out = _exact_path(audit.out)
            require(self.out != self.root and self.out.is_relative_to(self.root),
                    "fixture output must stay within generated root")
            require(set(paths) == SOURCE_ROLES == set(expected_hashes), "exact metadata source roles required")
            require(all(_sha256(value) for value in expected_hashes.values()), "exact source SHA256 values required")
            self.expected_hashes = dict(expected_hashes)
            self.paths = {k: _exact_path(p) for k, p in paths.items()}
            require(all(p.is_relative_to(self.root) for p in self.paths.values()),
                    "real/outside source denied by fixture entry")
            self.receipt_path = _exact_path(fixture_receipt)
            require(self.receipt_path.parent == self.root, "fixture receipt must be directly inside fixture root")
            # Reject overlap BEFORE opening a marker, source body, or output writer.
            require(all(not p.is_relative_to(self.out) for p in [self.receipt_path, *self.paths.values()]),
                    "source/output containment denied")
            self._directory(self.root)
            self._pin(self.receipt_path)
            receipt = self._json(self.receipt_path)
            require(set(receipt) == {"version", "scope", "fixture_id", "input_directory", "sources"} and
                    receipt["version"] == FIXTURE_VERSION and receipt["scope"] == "generated_only" and
                    isinstance(receipt["fixture_id"], str) and 0 < len(receipt["fixture_id"]) <= 128,
                    "explicit generated fixture receipt required")
            require(isinstance(receipt["input_directory"], str) and
                    Path(receipt["input_directory"]).name == receipt["input_directory"], "invalid fixture input directory")
            self.inputs = _exact_path(self.root / receipt["input_directory"])
            require(self.inputs != self.root and not self.inputs.is_relative_to(self.out) and
                    not self.out.is_relative_to(self.inputs), "source/output directory overlap denied")
            self._directory(self.inputs)
            require(set(receipt["sources"]) == SOURCE_ROLES, "fixture receipt source roles differ")
            self.markers = {}
            for role, path in self.paths.items():
                require(path.parent == self.inputs, "source must be directly in pinned fixture input directory")
                entry = receipt["sources"][role]
                require(set(entry) == {"path", "sha256", "marker", "marker_sha256"} and
                        entry["path"] == path.name and entry["sha256"] == expected_hashes[role] and
                        _sha256(entry["marker_sha256"]),
                        "fixture source receipt identity differs")
                require(isinstance(entry["marker"], str) and Path(entry["marker"]).name == entry["marker"],
                        "invalid source marker path")
                marker_path = _exact_path(self.inputs / entry["marker"])
                self._pin(path); self._pin(marker_path)
                marker = self._json(marker_path)
                expected = dict(version=FIXTURE_VERSION, scope="generated_only", fixture_id=receipt["fixture_id"],
                                role=role, source=path.name, sha256=expected_hashes[role])
                require(marker == expected, "missing/wrong per-source generated marker")
                require(hashlib.sha256(self._bytes(marker_path)).hexdigest() == entry["marker_sha256"],
                        "source marker hash differs")
                self.markers[role] = marker
            self.receipt = receipt
            self.check()
        except BaseException:
            self.close()
            raise

    def _directory(self, path):
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        self.fds.append(fd)
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        self.directories[path] = (fd, J.mount_identity(path))

    def _pin(self, path):
        require(path not in self.files, "source/marker file alias denied")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        self.fds.append(fd)
        st = os.fstat(fd)
        require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, "source must be singly linked regular file")
        require((st.st_dev, st.st_ino) not in {v[1][:2] for v in self.files.values()}, "source inode alias denied")
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        self.files[path] = (fd, _file_stamp(st))

    def _bytes(self, path):
        fd, stamp = self.files[path]
        require(stamp[2] <= RECEIPT_BYTES, "generated marker exceeds finite bound")
        return os.pread(fd, RECEIPT_BYTES + 1, 0)

    def _json(self, path):
        return json.loads(self._bytes(path))

    def check(self):
        for path, (fd, identity) in self.directories.items():
            require(J.mount_identity(path) == identity and os.fstat(fd).st_ino == path.stat().st_ino,
                    "generated input directory identity changed")
        for path, (fd, expected) in self.files.items():
            st = path.lstat()
            require(stat.S_ISREG(st.st_mode) and _file_stamp(st) == expected and
                    _file_stamp(os.fstat(fd)) == expected, "generated input identity changed")
        self.audit.check_mount()
        # The output directory is flat. Reject aliases even for receipts that
        # atomic replacement would otherwise overwrite rather than follow.
        source_inodes = {v[1][:2] for v in self.files.values()}
        for name in os.listdir(self.audit.output_fd):
            st = os.stat(name, dir_fd=self.audit.output_fd, follow_symlinks=False)
            require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and
                    (st.st_dev, st.st_ino) not in source_inodes, "output contains nonregular/hardlinked/source alias")
        for suffix in ("-wal", "-shm", "-journal"):
            require(not os.path.lexists(str(self.paths["c0"]) + suffix), "C0 must be sealed: no WAL/SHM/journal sidecars")

    def open_snapshot(self):
        self.check()
        db = self.db = sqlite3.connect(self.paths["c0"].as_uri() + "?mode=ro", uri=True, timeout=1)
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA cache_size=-16384")
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("PRAGMA threads=0")
        db.set_progress_handler(self.audit.progress, 20000)
        require(db.execute("PRAGMA journal_mode").fetchone()[0] == "delete", "C0 needs sealed DELETE journal mode")
        db.execute("BEGIN")
        # This first SELECT obtains the SQLite SHARED read lock before hashing.
        markers = db.execute("SELECT substr(marker,1,?) FROM generated_fixture_marker LIMIT 2",
                             (RECEIPT_BYTES + 1,)).fetchall()
        require(len(markers) == 1 and isinstance(markers[0][0], str) and
                len(markers[0][0].encode("utf-8")) <= RECEIPT_BYTES, "C0 generated marker exceeds bounded text domain")
        require(len(markers) == 1 and json.loads(markers[0][0]) == self._embedded("c0"),
                "C0 embedded generated marker differs")
        self.check()
        for role, path in self.paths.items():
            if role == "c0": continue
            with J.pq.ParquetFile(path, thrift_string_size_limit=RECEIPT_BYTES,
                                  thrift_container_size_limit=RECEIPT_BYTES) as pf:
                marker = (pf.schema_arrow.metadata or {}).get(FIXTURE_MARKER)
                require(marker is not None and json.loads(marker) == self._embedded(role),
                        "Parquet embedded generated marker differs")
        self.check()
        return db

    def _embedded(self, role):
        return {k: self.markers[role][k] for k in ("version", "scope", "fixture_id", "role")}

    @contextmanager
    def guarded(self):
        old_guard, old_write = self.audit.guard, self.audit.write_json
        def guard():
            self.check(); old_guard()
        def write(name, data):
            self.check(); return old_write(name, data)
        self.audit.guard, self.audit.write_json = guard, write
        try:
            yield
        finally:
            self.audit.guard, self.audit.write_json = old_guard, old_write

    def close(self):
        if self.db is not None:
            self.db.close(); self.db = None
        for fd in reversed(self.fds): os.close(fd)
        self.fds.clear()


def checked_row(table, row):
    J.validate_row(table, row)
    for key, value in row.items():
        if isinstance(value, str):
            require(len(value.encode("utf-8")) <= 4096, "metadata text exceeds finite field bound")
    if "capture_date" in row:
        require(row["capture_date"] is None or isinstance(row["capture_date"], str), "raw date must remain text or null")
    if "image_type" in row:
        for key in J.A.IDENTITY_FIELDS:
            if key in ("global_index", "row_index_in_file"): continue
            value = row[key]
            require(isinstance(value, str) and bool(value.strip()) and "\0" not in value,
                    "invalid manifest identity text " + key)
        require(row["source"] in J.A.SOURCE_NAMES, "invalid manifest source")
        require(row["image_type"] in ("img", "img1", "img2"), "invalid native image_type")
        require(Path(row["sample_key"]).name == row["sample_key"] and
                row["sample_key"] not in (".", "..") and "\\" not in row["sample_key"],
                "invalid native member key")
        # Same member-domain parser as C0, plus the native producer's documented
        # fill_ sequence prefix. This is identity validation, not archive access.
        member = dict(row)
        if row["source"] == "mapillary_sequence" and row["sample_key"].startswith("fill_"):
            member["sample_key"] = "unified_" + row["sample_key"][5:]
        J.A.source_groups(member)
        if row["source"] == "mapillary_sequence":
            require(J.A.SEQUENCE.fullmatch(member["sample_key"]) is not None and
                    row["image_type"] in ("img1", "img2"), "invalid sequence member identity")
        if row["source"] in ("mapillary_expansion", "commons", "flickr"):
            require(row["image_type"] == "img", "invalid single-image member identity")
        for key in ("pano_id", "mapillary_image_id"):
            if key in row:
                require(row[key] is None or isinstance(row[key], str), "invalid provider identity text " + key)
    if table == "capture_metadata":
        for key in ("creator_id", "year", "census_captured_at", "season", "n_rows"):
            require(type(row[key]) is int, "invalid acquisition integer " + key)
        require(row["creator_id"] >= -1 and row["year"] >= -1, "invalid unknown acquisition sentinel")
        require(0 <= row["season"] <= 4 and 1 <= row["n_rows"] <= MAX_EXPORT_ROWS, "invalid capture export count/season")
        require(type(row["census_matched"]) is bool, "invalid census match flag")


def copy_c0(l, db):
    """Copy from the already bound, held DELETE-mode read transaction."""
    counts = [db.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("observations", "captures")]
    require(0 < counts[0] <= MAX_CITY_ROWS and 0 < counts[1] <= MAX_CAPTURES, "C0 population outside bounded attachment")
    city_cols = [*J.A.IDENTITY_FIELDS, "city", "capture_id", "canonical_row"]
    l.sql("CREATE TABLE city_reference(global_index INTEGER PRIMARY KEY,image_uid TEXT UNIQUE,embedding_file TEXT,row_index_in_file INTEGER,sample_key TEXT,image_type TEXT,source TEXT,city TEXT,capture_id INTEGER,canonical_row INTEGER)")
    query = "SELECT " + ",".join("o." + k for k in J.A.IDENTITY_FIELDS) + ",c.city,r.capture_id,r.canonical_row FROM observations o JOIN candidates c USING(global_index) JOIN native_rows r USING(global_index) ORDER BY o.global_index"
    cursor = db.execute(query)
    while rows := cursor.fetchmany(l.a.batch_rows):
        l.a.guard()
        records = [dict(zip(city_cols, row)) for row in rows]
        for record in records:
            checked_row("city_reference", record)
        l.put("city_reference", records, city_cols)
    require(l.sql("SELECT count(*) FROM city_reference").fetchone()[0] == counts[0], "C0 city identity closure incomplete")
    l.sql("CREATE TABLE capture_reference(capture_id INTEGER PRIMARY KEY,capture_key TEXT,group_id INTEGER,source_code INTEGER,sequence_id TEXT,capture_track INTEGER,date_resolution INTEGER,date_basis INTEGER)")
    cursor = db.execute("SELECT " + ",".join(CAPTURE_SHARED) + " FROM captures ORDER BY capture_id")
    while rows := cursor.fetchmany(l.a.batch_rows):
        l.a.guard()
        records = [dict(zip(CAPTURE_SHARED, row)) for row in rows]
        for record in records:
            checked_row("capture_reference", record)
        l.put("capture_reference", records, CAPTURE_SHARED)
    require(l.sql("SELECT count(*) FROM capture_reference").fetchone()[0] == counts[1], "C0 capture count differs")
    l.none("SELECT 1 FROM city_reference o LEFT JOIN capture_reference c USING(capture_id) WHERE c.capture_id IS NULL", "C0 city capture missing")


def selected_table(l, table, path, columns, primary, filter_key, wanted):
    J.schema_table(l, table, columns, primary, path)
    for rows in l.a.batches(path, columns, filter_key, wanted):
        for row in rows:
            checked_row(table, row)
            require(row[filter_key] in wanted, "unselected metadata row")
        l.put(table, rows, columns)


def capture_stage(l, path):
    ids = l.keys("SELECT capture_id FROM capture_reference")
    selected_table(l, "capture_metadata", path, CAPTURE_COLUMNS, "capture_id", "capture_id", ids)
    l.none("SELECT 1 FROM capture_reference a LEFT JOIN capture_metadata b USING(capture_id) WHERE b.capture_id IS NULL", "missing capture metadata")
    mismatch = " OR ".join(f"a.{k} IS NOT b.{k}" for k in CAPTURE_SHARED)
    l.none("SELECT 1 FROM capture_reference a JOIN capture_metadata b USING(capture_id) WHERE " + mismatch, "capture metadata identity differs from C0")
    n = l.sql("SELECT sum(n_rows) FROM capture_metadata").fetchone()[0]
    require(0 < n <= MAX_EXPORT_ROWS, "complete capture exports exceed finite bound; do not truncate")


def export_stage(l, path):
    ids = l.keys("SELECT capture_id FROM capture_reference")
    selected_table(l, "capture_exports", path, ROW_COLUMNS, "global_index", "capture_id", ids)
    l.sql("CREATE INDEX capture_exports_capture ON capture_exports(capture_id)")
    l.none("SELECT 1 FROM capture_metadata c LEFT JOIN (SELECT capture_id,count(*) n FROM capture_exports GROUP BY capture_id) r USING(capture_id) WHERE r.n IS NOT c.n_rows", "incomplete capture export denominator")
    l.none("SELECT 1 FROM city_reference c LEFT JOIN capture_exports r USING(global_index) WHERE r.global_index IS NULL OR c.capture_id IS NOT r.capture_id OR c.canonical_row IS NOT r.canonical_row", "city export identity differs")
    l.none("SELECT 1 FROM capture_exports a LEFT JOIN capture_exports b ON b.global_index=a.canonical_row WHERE b.global_index IS NULL OR b.row_role IS NOT 0 OR a.capture_id IS NOT b.capture_id OR a.view_slot IS NOT b.view_slot OR b.global_index IS NOT b.canonical_row OR (a.row_role=0 AND a.canonical_row IS NOT a.global_index)", "capture canonical role/view closure differs")


def date_stage(l, path):
    ids = l.keys("SELECT global_index FROM capture_exports")
    selected_table(l, "manifest_dates", path, MANIFEST_COLUMNS, "global_index", "global_index", ids)
    l.sql("CREATE UNIQUE INDEX manifest_date_uid ON manifest_dates(image_uid)")
    l.none("SELECT 1 FROM capture_exports a LEFT JOIN manifest_dates b USING(global_index) WHERE b.global_index IS NULL", "manifest date row missing, not a null date")
    mismatch = " OR ".join(f"a.{k} IS NOT b.{k}" for k in J.A.IDENTITY_FIELDS)
    l.none("SELECT 1 FROM city_reference a JOIN manifest_dates b USING(global_index) WHERE " + mismatch, "manifest identity differs from C0")
    for source, code in l.sql("SELECT DISTINCT m.source,e.source_code FROM manifest_dates m JOIN capture_exports e USING(global_index)"):
        require(source in J.A.SOURCE_NAMES and J.A.SOURCE_NAMES[code] == source, "export source namespace differs")
    # Compare the producer's normalized provider key, not the first export's
    # source code: sequence/expansion/panorama Mapillary codes can legitimately
    # share one provider capture namespace.
    for row in l.sql("SELECT m.*,c.capture_key FROM manifest_dates m JOIN capture_exports e USING(global_index) JOIN capture_metadata c USING(capture_id)"):
        require(J.capture_key(row) == row["capture_key"], "native normalized capture key differs")


def report(l):
    city = [dict(row) for row in l.sql("""SELECT c.city,c.source,count(*) rows,
        sum(m.capture_date IS NULL) null_dates,
        sum(m.capture_date IS NOT NULL AND trim(m.capture_date)='') empty_dates,
        sum(m.capture_date IS NOT NULL AND trim(m.capture_date)!='') nonempty_raw_dates
        FROM city_reference c JOIN manifest_dates m USING(global_index) GROUP BY c.city,c.source""")]
    cap = dict(l.sql("""SELECT count(*) captures,sum(n_rows) complete_export_rows,
        sum(sequence_id IS NOT NULL AND trim(sequence_id)!='') recorded_sequence,
        sum(creator_id>0) recorded_positive_creator,
        sum(census_matched=1 AND census_captured_at BETWEEN ? AND ?) plausible_matched_census
        FROM capture_metadata""", (CENSUS_MIN_MS, CENSUS_MAX_MS)).fetchone())
    variants = [dict(row) for row in l.sql("""SELECT raw_date_variants,count(*) captures FROM
        (SELECT e.capture_id,count(DISTINCT CASE WHEN trim(m.capture_date)!='' THEN m.capture_date END) raw_date_variants
         FROM capture_exports e JOIN manifest_dates m USING(global_index) GROUP BY e.capture_id)
        GROUP BY raw_date_variants ORDER BY raw_date_variants""")]
    return dict(version=VERSION, status="metadata_attachment_complete", city_availability=city,
                capture_availability=cap, raw_date_variants_per_capture=variants,
                distinctions=["Nonempty text is not a valid exact timestamp.",
                              "Different raw date spellings are not necessarily conflicting instants.",
                              "Complete exports include non-city rows of the selected captures.",
                              "Recorded sequence/creator and different capture IDs do not prove independent visits.",
                              "This attachment does not qualify viewing azimuth, common place or purpose-specific feature access."],
                feature_access_authorized=False, independent_visits_qualified=False, gate_B_complete=False)


def run_generated(audit, paths, expected_hashes, fixture_root, *, fixture_receipt):
    """Generated-only public entry; a receipt alone never admits actual sources.

    The caller must supply already created, separate input/output directories.
    All source/path/marker ownership checks precede any output write, including
    failure publication. The C0 read lock spans its whole-file hash, all reads,
    resumed-checkpoint validation and successful summary publication.
    """
    owned = GeneratedSources(audit, paths, expected_hashes, fixture_root, fixture_receipt)
    try:
        with owned.guarded(), audit.ownership():
            try:
                db = owned.open_snapshot()
                for key, path in owned.paths.items():
                    audit.bind(path, owned.expected_hashes[key])
                for path in owned.files:
                    audit.bind(path)
                for path in (Path(__file__), Path(J.__file__), Path(J.A.__file__)):
                    audit.bind(path)
                owned.check()
                base = dict(version=VERSION, scope="generated_only",
                            source_files={k:v["sha256"] for k,v in audit.files.items()},
                            fixture_id=owned.receipt["fixture_id"],
                            input_directory_bindings={str(k): v[1] for k,v in owned.directories.items()},
                            max_city_rows=MAX_CITY_ROWS, max_captures=MAX_CAPTURES, max_exports=MAX_EXPORT_ROWS,
                            output_cap=audit.output_cap, batch_rows=audit.batch_rows, max_seconds=audit.max_seconds)
                l = J.Ledger(audit)
                try:
                    l.phase("01_city_capture_reference", base, lambda:copy_c0(l, db))
                    l.phase("02_capture_metadata", base, lambda:capture_stage(l, owned.paths["captures"]))
                    l.phase("03_complete_capture_exports", base, lambda:export_stage(l, owned.paths["rows"]))
                    l.phase("04_manifest_dates", base, lambda:date_stage(l, owned.paths["manifest"]))
                    l.verify_integrity(); audit.close_bindings(); audit.guard()
                    result = report(l)
                    result.update(scope="generated_only", source_bindings=audit.files,
                                  fixture_provenance=owned.receipt, costs=audit.cost_snapshot(),
                                  cost_boundary="Before summary serialization/write/fsync, final SQLite close and C0 lock release; external complete-process timing required.",
                                  storage_fit_proven=False,
                                  complete_export_limit_is_storage_forecast=False,
                                  c0_snapshot_policy="sealed DELETE mode; no WAL/SHM/journal; held read transaction during source binding, reads and publication")
                    audit.write_json("summary.json", result)
                    owned.check(); audit.close_bindings()
                    return result
                finally:
                    l.close()
            except BaseException as exc:
                # If preservation ownership is no longer established, even a
                # failure receipt is forbidden. Keep the original exception.
                try:
                    owned.check(); audit.record_failure(exc)
                except BaseException:
                    pass
                raise
    finally:
        owned.close()
