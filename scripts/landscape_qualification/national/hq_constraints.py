"""Source-bound, parameter-only saved visual constraint qualification.

The CLI needs a separately reviewed admission JSON and its exact SHA-256. No
production admission is shipped. Generated fixtures have a separate, small-file
scope and cannot certify the national state. Observation/inference APIs are not
used. A sampled watchdog stops on observed violations; it is NOT an instantaneous
RSS cap. Source/path identity is checked at operation boundaries, not continuously.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import resource
import stat
import sys
import threading
import time

from .guarded_failure import (PinnedReportDirectory, best_effort_failure_report,
                              fatal_guard_failure, _identity)

ROOT = Path(__file__).resolve().parents[3]
MODEL_ID = "9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475"
STATE_SHA = "d7b004ccc1af18b562300d971c56323b68416317c051e8afbf9223a072245bce"
AXES_SHA = "48af656b81e4d8787be900145a847f69847b7abd48b9c8f0944783d48d2d8528"
NUMERICS_SHA = "1539cc1384f46b93e8067214bda3cfc83b488636b0aa58842b860052b45f08f7"
HISTORICAL_FILES = {
    "state": (STATE_SHA, 621040793),
    "axes": (AXES_SHA, 35752718),
    "visual_receipt": ("f0dfd804a2acc488a55a57e7f170d01f1aaae8e8c04b9badd8fa3b56de0b897d", 46674),
    "schema_receipt": ("03046e768238a3a5b3cd2da72c6ba525756490a184a5b506e15d55cbbde0e65e", 9774),
    "transform_receipt": ("9aa0857dcbf4c6ce94dde56c3fc0b20640dbb57a91d10d47f7022e8220a58d38", 4276),
    "axes_metadata": ("f2c1989ce1fa1aead308c3a02cddd039e1ae46802184f09518287cfc2cb9ec4e", 835),
    "historical_numerics": ("f99aebd8d46ef649a3c98e3e41789a5858f96f3196aed8cda9bb9de08efeb935", 39185),
}
SOURCE_SHA = {
    "model": "7c5a442f14d799f2d5c1ddee49de813b288501abc2c46d4e73ee7dca9c6597a9",
    "fit": "61403f4014e2820696b4ddda6f077a2816a289679a7841e6f2546bb00cdd003a",
    "moments": "95e3c86d404dfbfc85173148cc1ad78458fdef5fea511ee19b1a965f59dbfcda",
    "production": "7df8d180f6c2b3fefd4d67ffa787180939d16381a37e03e704b8007c3e703016",
    "config": "9676cc92b5ae57dc0d58837edcc6534c7d25f69663d2a9532051b67ab5baa878",
    "guard": "14304b52b858777272d2816f01d6abf27cc7f3c519348771bffbf15b0a252e68",
}
FILE_ROLES = frozenset(HISTORICAL_FILES)
SOURCE_ROLES = frozenset(SOURCE_SHA) | {"checker", "axes_package", "multilevel_package", "qualification_package"}
PENALTIES = dict(alpha=0.0, beta=0.0, lambda_f=0.0, lambda_a=0.01, lambda_q=0.01, lambda_B=0.01)
THRESHOLDS = dict(orthonormality=1e-12, centring=1e-10, whitening=1e-10)
RECEIPT_ROLES = dict(receipt_max_bytes=262144, failure_max_bytes=65536,
                     receipt_temporary_max_bytes=262144, failure_temporaries_max_count=2,
                     each_failure_temporary_max_bytes=65536, simultaneous_charge_bytes=720896,
                     total_envelope_bytes=1048576)


class ConstraintCheckError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise ConstraintCheckError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(value):
    return hashlib.sha256(value).hexdigest()


def source_paths():
    p = ROOT / "graph_pipeline/explanatory_axes/multilevel"
    result = {k: p / (k + ".py") for k in SOURCE_SHA if k != "guard"}
    result.update(guard=Path(__file__).with_name("guarded_failure.py"), checker=Path(__file__),
                  axes_package=p.parent / "__init__.py", multilevel_package=p / "__init__.py",
                  qualification_package=Path(__file__).parents[1] / "__init__.py")
    return result


def _file_spec(spec):
    require(set(spec) == {"path", "sha256", "bytes"}, "File identity needs path, sha256 and bytes only")
    require(isinstance(spec["path"], str) and Path(spec["path"]).is_absolute(), "Absolute file path required")
    require(os.path.abspath(spec["path"]) == spec["path"], "Canonical absolute file path required")
    require(isinstance(spec["sha256"], str) and len(spec["sha256"]) == 64 and
            all(c in "0123456789abcdef" for c in spec["sha256"]), "Exact SHA-256 required")
    require(type(spec["bytes"]) is int and spec["bytes"] > 0, "Positive exact file size required")


def validate_admission(document):
    """Validate authorization before opening any admitted parameter/axes file."""
    encoded = canonical(document)
    require(len(encoded) <= 65536, "Admission exceeds 64 KiB")
    a = json.loads(encoded)  # own an immutable-by-convention snapshot
    require(set(a) == {"version", "scope", "approved", "approved_by", "model_id", "fixture_root",
                       "files", "sources", "limits", "output"}, "Unknown/missing admission fields")
    require(type(a["version"]) is int and a["version"] == 1 and a["approved"] is True and isinstance(a["approved_by"], str)
            and a["approved_by"].strip(), "Explicit independent parameter-only admission required")
    require(a["scope"] in {"saved_visual_parameters_only", "generated_parameters_only"}, "Parameter-only scope required")
    require(set(a["files"]) == FILE_ROLES and set(a["sources"]) == SOURCE_ROLES, "Exact input/source role set required")
    require(isinstance(a["model_id"], str) and len(a["model_id"]) == 64 and
            all(c in "0123456789abcdef" for c in a["model_id"]), "Model identity required")
    for v in (*a["files"].values(), *a["sources"].values()):
        _file_spec(v)
    for name, path in source_paths().items():
        spec = a["sources"][name]
        require(spec["path"] == str(path), "Source location mismatch: " + name)
        if name in SOURCE_SHA:
            require(spec["sha256"] == SOURCE_SHA[name], "Unreviewed producer/helper source: " + name)
        require(spec["bytes"] <= 2 << 20, "Source exceeds bounded source size")
    limits = a["limits"]
    require(set(limits) == {"threads", "gate_available_bytes", "available_floor_bytes", "rss_stop_bytes",
                           "wall_seconds", "poll_seconds", "receipt_budget_bytes"}, "Exact resource limits required")
    require(type(limits["threads"]) is int and 1 <= limits["threads"] <= 8, "CPU numeric threads must be 1..8")
    for key in ("gate_available_bytes", "available_floor_bytes", "rss_stop_bytes", "receipt_budget_bytes"):
        require(type(limits[key]) is int and limits[key] > 0, "Positive integer resource bound required")
    for key, low, high in (("wall_seconds", 0, 300), ("poll_seconds", 0, .25)):
        require(type(limits[key]) in (int, float) and math.isfinite(limits[key]) and low < limits[key] <= high,
                "Invalid finite time bound")
    require(limits["receipt_budget_bytes"] == 1 << 20, "Receipt envelope must be 1 MiB")
    require(limits["available_floor_bytes"] + limits["rss_stop_bytes"] <= limits["gate_available_bytes"],
            "Entry gate must cover host floor plus RSS stop threshold")
    output = a["output"]
    require(set(output) == {"path", "device", "inode", "mount_id"} and Path(output["path"]).is_absolute(),
            "Pinned output path/device/inode/mount admission required")
    require(all(type(output[k]) is int and output[k] > 0 for k in ("device", "inode", "mount_id")),
            "Positive output identity required")
    production = a["scope"] == "saved_visual_parameters_only"
    if production:
        require(a["model_id"] == MODEL_ID and a["fixture_root"] is None, "Only the reviewed national visual target is admitted")
        for role, (digest, size) in HISTORICAL_FILES.items():
            require((a["files"][role]["sha256"], a["files"][role]["bytes"]) == (digest, size),
                    "Frozen production identity mismatch: " + role)
        require(limits["gate_available_bytes"] >= 36 << 30 and limits["available_floor_bytes"] >= 24 << 30
                and limits["rss_stop_bytes"] <= 3 << 30, "Production resource envelope exceeds reviewed proposal")
    else:
        fixture = Path(a["fixture_root"] or "")
        require(fixture.is_absolute() and a["model_id"] != MODEL_ID, "Separate absolute generated-fixture root required")
        for role, spec in a["files"].items():
            require(Path(spec["path"]).is_relative_to(fixture) and spec["bytes"] <= 1 << 20,
                    "Generated fixtures must be <=1 MiB and inside their root")
        require(a["files"]["state"]["sha256"] != STATE_SHA, "Production state is not a generated fixture")
    require(len({v["path"] for v in a["files"].values()}) == len(FILE_ROLES), "Input roles must use distinct files")
    require(all(not Path(v["path"]).is_relative_to(output["path"]) for v in a["files"].values()),
            "Output directory cannot contain inputs")
    return a


class BoundFile:
    """Read-only pinned regular file; mmap may use its stable /proc descriptor."""
    def __init__(self, spec):
        self.spec = spec
        self.fd = os.open(spec["path"], os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            self.initial = self.identity()
            require(stat.S_ISREG(os.fstat(self.fd).st_mode), "Input must be a regular file")
            require(self.initial[3] == spec["bytes"], "Input size mismatch")
        except BaseException:
            os.close(self.fd)
            raise

    def close(self):
        os.close(self.fd)

    def identity(self):
        s = os.fstat(self.fd)
        return (*_identity(self.fd), s.st_size, s.st_mtime_ns, s.st_ctime_ns)

    def assert_current(self):
        require(self.identity() == self.initial, "Pinned input changed")
        fd = os.open(self.spec["path"], os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            require(_identity(fd) == self.initial[:3], "Input path or mount replaced")
        finally:
            os.close(fd)

    def digest(self):
        self.assert_current()
        os.lseek(self.fd, 0, os.SEEK_SET)
        h, total = hashlib.sha256(), 0
        while part := os.read(self.fd, 1 << 20):
            total += len(part)
            require(total <= self.spec["bytes"], "Input grew while hashing")
            h.update(part)
        self.assert_current()
        require(total == self.spec["bytes"] and h.hexdigest() == self.spec["sha256"], "Input hash mismatch")
        return total

    def json(self):
        require(self.spec["bytes"] <= 1 << 20, "Metadata JSON exceeds 1 MiB")
        self.assert_current()
        os.lseek(self.fd, 0, os.SEEK_SET)
        raw = bytearray()
        while part := os.read(self.fd, min(65536, self.spec["bytes"] + 1 - len(raw))):
            raw.extend(part)
            require(len(raw) <= self.spec["bytes"], "Metadata grew")
        require(sha(raw) == self.spec["sha256"], "Metadata changed after binding")
        self.assert_current()
        return json.loads(raw)


def resources_now():
    mem = {s.split()[0].rstrip(":"): int(s.split()[1]) * 1024
           for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:")}
    rss = int(next(s.split()[1] for s in Path("/proc/self/status").read_text().splitlines()
                   if s.startswith("VmRSS:"))) * 1024
    return dict(rss_bytes=rss, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                available_bytes=mem["MemAvailable"])


def process_io():
    return {line.split(":")[0]: int(line.split(":")[1]) for line in Path("/proc/self/io").read_text().splitlines()}


def _bounded_error(error):
    return RuntimeError(type(error).__name__ + ": " + str(error)[:1024])


class Watchdog:
    """Resource-only observer: output/input filesystem checks stay on main path.

    This leaves the wall/RSS observer able to terminate while metadata/reporting
    filesystem calls are blocked. Sampling and thread scheduling can delay stops.
    Linux peak RSS catches earlier peaks retrospectively; no instantaneous cap.
    """
    def __init__(self, limits, sink):
        self.limits, self.sink = limits, sink
        self.started = time.monotonic()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True, name="constraint-watchdog")

    def check(self):
        r = resources_now()
        require(time.monotonic() - self.started <= self.limits["wall_seconds"], "Wall stop threshold exceeded")
        require(max(r["rss_bytes"], r["peak_rss_bytes"]) <= self.limits["rss_stop_bytes"], "Sampled RSS stop threshold exceeded")
        require(r["available_bytes"] >= self.limits["available_floor_bytes"], "Host memory floor breached")
        return r

    def _watch(self):
        while not self.stop.wait(self.limits["poll_seconds"]):
            try:
                self.check()
            except BaseException as error:
                try:
                    fatal_guard_failure(self.sink, _bounded_error(error), "resource_watchdog")
                finally:
                    os._exit(70)  # formatting an unusual exception must not defeat termination

    def close(self):
        self.stop.set()
        self.thread.join(timeout=.5)


def check_provenance(a, opened):
    visual = opened["visual_receipt"].json()
    schema = opened["schema_receipt"].json()
    trans = opened["transform_receipt"].json()["transform_binding"]
    meta = opened["axes_metadata"].json()
    numeric = opened["historical_numerics"].json()
    expected_numeric_sha = sha(canonical(numeric["numerics"]))
    require(expected_numeric_sha == numeric["numerics_sha256"] == visual["numerics_sha256"], "Historical numerics identity mismatch")
    require(numeric["numerics"]["orthonormality_tol"] == 1e-12 and
            numeric["numerics"]["constraint_tol"] == 1e-10, "Historical threshold authority mismatch")
    if a["scope"] == "saved_visual_parameters_only":
        require(expected_numeric_sha == NUMERICS_SHA, "Wrong visual-fit numerics generation")
    for name in ("model", "fit", "moments", "production"):
        require(visual["code"][name] == a["sources"][name]["sha256"], "Visual producer source mismatch")
    for role, filename in (("state", "patch_state.pt"), ("axes", "axes.npz")):
        products = [v for p, v in visual["products"].items() if p.endswith("/" + a["model_id"] + "/" + filename)]
        require(len(products) == 1 and all(products[0][k] == a["files"][role][k] for k in ("sha256", "bytes")),
                "Visual state/axes pair not bound by production receipt")
    require(schema["payload"]["sha256"] == trans["visual_state_sha256"] == a["files"]["state"]["sha256"]
            and schema["payload"]["bytes"] == a["files"]["state"]["bytes"], "Schema/transform state binding mismatch")
    require(trans["axes_file_sha256"] == a["files"]["axes"]["sha256"] and
            trans["model_id"] == schema["checkpoint"]["trial_hash"] == meta["trial_hash"] == a["model_id"],
            "Transform/axes model pairing mismatch")
    require(trans["score_definition"] == "visual_raw_unscaled_row_scores_v1", "Unexpected score basis")
    require(meta["patch_dimensions"] == trans["h"] and meta["scene_dimensions"] == trans["h"] + trans["q"],
            "Paired basis dimensions mismatch")
    require(schema["penalties"] == PENALTIES and schema["heads_is_none"] is True, "Visual penalty/head provenance mismatch")
    return schema, trans, expected_numeric_sha


def _slabs(tensor, maximum_values=131072):
    if tensor.numel() <= maximum_values:
        yield tensor
    else:
        tail = math.prod(tensor.shape[1:])
        step = max(1, maximum_values // max(1, tail))
        for start in range(0, tensor.shape[0], step):
            part = tensor[start:start + step]
            if tail > maximum_values:
                for row in part:
                    yield from _slabs(row, maximum_values)
            else:
                yield part


def check_payload(blob, schema, trans, model_id, production, torch):
    require(type(blob) is dict and set(blob) == {"version", "state", "acc", "extra"}
            and blob["version"] == 1 and blob["acc"] is None, "Unexpected checkpoint envelope")
    extra, sd = blob["extra"], blob["state"]
    require(type(extra) is dict and set(extra) == {"trial_hash", "patch_values"}
            and extra["trial_hash"] == model_id, "Unexpected checkpoint trial or metadata")
    require(type(extra["patch_values"]) is list and len(extra["patch_values"]) == trans["h"] and
            all(type(v) in (int, float) and math.isfinite(v) for v in extra["patch_values"]), "Invalid patch values")
    require(type(sd) is dict and set(sd) == {"W", "B", "mu_c", "mu", "pi", "pen", "heads"}, "Unexpected parameter keys")
    require(sd["heads"] is None and sd["pen"] == PENALTIES and
            all(type(v) is float and math.isfinite(v) for v in sd["pen"].values()), "Nonvisual state or wrong penalties")
    require(set(schema["tensors"]) == {"W", "B", "mu_c", "mu", "pi"}, "Schema tensor keys mismatch")
    total = 0
    storage_ids = set()
    for name, expected in schema["tensors"].items():
        v = sd[name]
        require(type(v) is torch.Tensor and v.device.type == "cpu" and v.dtype == torch.float64
                and v.layout == torch.strided and not v.requires_grad, "Only original strided CPU FP64 parameters allowed")
        require(list(v.shape) == expected["shape"] and list(v.stride()) == expected["strides"] and
                v.storage_offset() == expected["storage_offset"] == 0 and
                v.numel() * 8 == expected["logical_bytes"] == expected["storage_bytes"] == v.untyped_storage().nbytes(),
                "Tensor shape/stride/storage mismatch: " + name)
        require(v.untyped_storage().data_ptr() not in storage_ids, "Unexpected tensor storage alias")
        storage_ids.add(v.untyped_storage().data_ptr())
        for slab in _slabs(v):
            require(bool(torch.isfinite(slab).all()), "Nonfinite parameter: " + name)
            total += slab.numel()
    D, H = sd["W"].shape
    Q = trans["q"]
    require(H == trans["h"] and tuple(sd["B"].shape) == (64, H, Q) and
            tuple(sd["mu_c"].shape) == (64, D) and tuple(sd["mu"].shape) == (D,) and tuple(sd["pi"].shape) == (64,),
            "Incompatible W/B/mean/support dimensions")
    require((D, H, Q) == (32768, 2048, 64) if production else 0 < Q <= H <= D <= 64 and H <= 8 and Q <= 4,
            "Dimensions outside admitted target/fixture envelope")
    pi = sd["pi"]
    unsupported = torch.nonzero(pi == 0).flatten().tolist()
    require(bool((pi >= 0).all()) and abs(float(pi.sum()) - 1) < 1e-9, "Invalid support mass")
    require(unsupported == schema["pi"]["unsupported_cells"] and (not production or not unsupported), "Support membership changed")
    for c in unsupported:
        require(bool((sd["B"][c] == 0).all()) and torch.equal(sd["mu_c"][c], sd["mu"]), "Unsupported cell semantics violated")
    return total


def operation_cost(a, schema, trans):
    D, H = schema["tensors"]["W"]["shape"]
    Q = trans["q"]
    all_bytes = sum(v["bytes"] for v in (*a["files"].values(), *a["sources"].values()))
    metadata_bytes = sum(a["files"][k]["bytes"] for k in FILE_ROLES - {"state", "axes"})
    return dict(two_full_hash_passes_bytes=2 * all_bytes, metadata_parse_extra_bytes=metadata_bytes,
                full_mapped_parameter_touch_bytes=sum(t["logical_bytes"] for t in schema["tensors"].values()),
                torch_zip_metadata_reads_additional_unmeasured=True,
                W_gram_flops_approx=2 * D * H * H, B_whitening_flops_approx=2 * 64 * H * Q * Q,
                W_gram_result_bytes=H * H * 8, B_centering_result_bytes=H * Q * 8,
                B_whitening_result_bytes=Q * Q * 8,
                temporary_workspace_note="Gram/eye/difference/abs, B einsum copies, finite slabs and BLAS/runtime workspace are additional; sampled RSS stop is not an instantaneous cap.")


def run(document):
    """Execute only an independently admitted exact file or generated fixture."""
    started_wall, started_cpu = time.monotonic(), time.process_time()
    io_before = process_io()
    runtime_was_imported = "torch" in sys.modules
    a = validate_admission(document)
    production = a["scope"] == "saved_visual_parameters_only"
    require(not production or "torch" not in sys.modules, "Production qualification requires a fresh Python process")
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = str(a["limits"]["threads"])
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    with ExitStack() as stack:
        sink = stack.enter_context(PinnedReportDirectory(a["output"]["path"]))
        require(sink.expected == tuple(a["output"][k] for k in ("device", "inode", "mount_id")), "Output identity not admitted")
        fcntl.flock(sink._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not os.listdir(sink._fd), "Output generation must be empty; preserve prior receipts")
        wd = Watchdog(a["limits"], sink)
        initial = wd.check()
        require(initial["available_bytes"] >= a["limits"]["gate_available_bytes"], "Entry memory gate not satisfied")
        wd.thread.start()
        stack.callback(wd.close)
        opened, timings = {}, {}

        def phase(name, call):
            sink._assert_current()
            for bound in opened.values():
                bound.assert_current()
            wd.check()
            w, c = time.monotonic(), time.process_time()
            value = call()
            if name != "write_receipt":
                timings[name] = dict(wall_seconds=time.monotonic() - w, cpu_seconds=time.process_time() - c)
            sink._assert_current()
            for bound in opened.values():
                bound.assert_current()
            wd.check()
            return value

        try:
            for role, spec in {**a["files"], **{"source_" + k: v for k, v in a["sources"].items()}}.items():
                opened[role] = BoundFile(spec)
                stack.callback(opened[role].close)
            hashed_before = phase("source_hash_before", lambda: sum(f.digest() for k,f in opened.items() if k.startswith("source_")))
            hashed_before += phase("metadata_hash_before", lambda: sum(opened[k].digest() for k in FILE_ROLES - {"state", "axes"}))
            schema, trans, numeric_sha = phase("provenance_metadata", lambda: check_provenance(a, opened))
            cost = operation_cost(a, schema, trans)
            hashed_before += phase("parameter_and_axes_hash_before", lambda: opened["state"].digest() + opened["axes"].digest())

            def imports():
                torch = importlib.import_module("torch")
                torch.set_num_threads(a["limits"]["threads"])
                if torch.get_num_interop_threads() != 1:
                    torch.set_num_interop_threads(1)
                model = importlib.import_module("graph_pipeline.explanatory_axes.multilevel.model")
                require(Path(model.__file__).resolve() == source_paths()["model"] and
                        Path(model.C.__file__).resolve() == source_paths()["config"], "Imported producer location mismatch")
                require(not torch.cuda.is_initialized(), "GPU runtime must remain uninitialized")
                return torch, model

            torch, model = phase("runtime_import_and_thread_setup", imports)
            statefile = opened["state"]
            blob = phase("weights_only_mmap_load", lambda: torch.load("/proc/self/fd/" + str(statefile.fd),
                                map_location="cpu", weights_only=True, mmap=True))
            checked = phase("schema_support_finite", lambda: check_payload(blob, schema, trans, a["model_id"], production, torch))
            state = phase("original_state_from_dict", lambda: model.state_from_dict(blob["state"], device="cpu"))
            versions = {n: getattr(state, n)._version for n in schema["tensors"]}
            with torch.no_grad():
                residuals = phase("original_constraint_residuals", lambda: model.constraint_residuals(state))
            require(set(residuals) == set(THRESHOLDS) and all(math.isfinite(v) and 0 <= v <= THRESHOLDS[k]
                    for k, v in residuals.items()), "Saved-state constraints exceed historical tolerances")
            require(all(getattr(state, n)._version == v for n, v in versions.items()), "Parameter mutation detected")
            require(torch.get_num_threads() == a["limits"]["threads"] and torch.get_num_interop_threads() == 1
                    and not torch.cuda.is_initialized(), "Runtime precision/device/thread contract changed")
            hashed_after = phase("full_hash_after", lambda: sum(f.digest() for f in opened.values()))
            io_after = process_io()
            result = dict(status="saved_visual_constraints_passed" if production else "generated_constraints_passed",
                          admission=a, admission_sha256=sha(canonical(a)), residuals=residuals, thresholds=THRESHOLDS,
                          historical_numerics_sha256=numeric_sha, finite_values_checked=checked,
                          hashes_bytes_read=hashed_before + hashed_after, input_identities={k:list(v.initial) for k,v in opened.items()},
                          cost_accounting=cost, timings=timings, initial_resources=initial, final_resources=wd.check(),
                          total_wall_seconds=time.monotonic()-started_wall, total_cpu_seconds=time.process_time()-started_cpu,
                          process_io_delta={k:io_after[k]-v for k,v in io_before.items()},
                          cache_state="not cold-certified; mmap page-fault I/O is not equivalent to read syscall counts",
                          runtime=dict(torch=torch.__version__, numpy=model.np.__version__, python=sys.version,
                                       torch_already_imported=runtime_was_imported,
                                       threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                                       producer_dtype="torch.float64", gemm_dtype_unused=str(model.GEMM)),
                          watchdog_semantics="Sampled RSS/peak-RSS and host floor; stops may overshoot thresholds. No instantaneous memory cap. Metadata/mount checks at operation boundaries; wall observer remains independent of those filesystem calls.",
                          completion_requirement="Receipt acceptance requires successful process exit and no failure.json; a report/guard error after serialization invalidates completion. Timings stop before final receipt serialization/flush.",
                          receipt_roles=RECEIPT_ROLES,
                          scope=dict(parameters_only=True, observations_read=False, axes_arrays_loaded=False,
                                     solve_tables_built=False, inference_performed=False, gpu_used=False,
                                     basis_rederived=False, population_admitted=False, original_score_precision_certified=False))
            require(len((json.dumps(result, allow_nan=False) + "\n").encode()) < 256 << 10, "Receipt exceeds role budget")
            phase("write_receipt", lambda: sink.write_json("receipt.json", result))
            return result
        except BaseException as error:
            try:
                best_effort_failure_report(sink, _bounded_error(error), "constraint_checker")
            finally:
                raise error  # preserve the calculation failure even if formatting/reporting fails


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--admission-sha256", required=True)
    args = parser.parse_args()
    require(args.admission.stat().st_size <= 65536, "Admission JSON exceeds 64 KiB")
    raw = args.admission.read_bytes()
    require(len(raw) <= 65536 and sha(raw) == args.admission_sha256, "Admission file identity mismatch")
    result = run(json.loads(raw))
    print(json.dumps({"status": result["status"], "admission_sha256": result["admission_sha256"]}))


if __name__ == "__main__":
    main()
