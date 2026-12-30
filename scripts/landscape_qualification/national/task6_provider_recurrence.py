"""Frozen Task 6 cross-provider recurrence from saved Step 5 sufficient statistics.

No native embedding bank is opened. Run through scripts/one_off/_gated_run.sh.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = ROOT / "v2/task6_provider_recurrence_protocol_20261230.json"
META_COLUMNS = ["unit_id", "provider", "season", "capture_count"]
VALUE_COLUMNS = META_COLUMNS + ["vector_sum_f64le", "sum_squared_capture_norm"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(4 << 20), b""):
            h.update(piece)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def atomic_json(path: Path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def atomic_parquet(path: Path, rows, schema=None):
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), tmp, compression="zstd")
    os.replace(tmp, path)


def metadata_rows(path: Path):
    f = pq.ParquetFile(path)
    require(set(META_COLUMNS) <= set(f.schema_arrow.names), f"missing metadata: {path}")
    for batch in f.iter_batches(batch_size=2048, columns=META_COLUMNS, use_threads=False):
        yield from batch.to_pylist()


def select_support(protocol, input_root: Path):
    """Selection inspects no feature value or squared norm column."""
    units_path = input_root / "units/units.parquet"
    units = pq.read_table(units_path, columns=["unit_id", "cell_id", "stl_type", "center_e", "center_n"]).to_pylist()
    unit_map = {int(r["unit_id"]): r for r in units}
    require(len(unit_map) == len(units), "duplicate unit IDs")
    min_n = protocol["support"]["minimum_captures_per_provider_per_unit_season"]
    exclude = set(protocol["support"]["exclude_season"])
    per_bank = {}
    for bank in protocol["banks"]:
        seen = {}
        for row in metadata_rows(input_root / "compute" / f"{bank}.strata.parquet"):
            uid, provider, season = int(row["unit_id"]), row["provider"], row["season"]
            require(uid in unit_map, f"strata unit absent in units: {uid}")
            key = (uid, season, provider)
            require(key not in seen, f"duplicate stratum {bank} {key}")
            seen[key] = int(row["capture_count"])
        candidates = {}
        for (uid, season, provider), count in seen.items():
            if season in exclude or provider not in ("apple", "google") or count < min_n:
                continue
            candidates.setdefault((uid, season), {})[provider] = count
        paired = {key: v for key, v in candidates.items() if set(v) == {"apple", "google"}}
        per_bank[bank] = paired
    first = per_bank[next(iter(per_bank))]
    for bank, paired in per_bank.items():
        require(paired == first, f"selected support/count mismatch across banks: {bank}")
    support = []
    for (uid, season), counts in sorted(first.items()):
        u = unit_map[uid]
        e, n = float(u["center_e"]), float(u["center_n"])
        support.append(dict(unit_id=uid, cell_id=int(u["cell_id"]), stl_type=int(u["stl_type"]),
                            recorded_season=season, season=season, center_e=e, center_n=n,
                            block20_x=int(np.floor((e - 2483000) / 20000)),
                            block20_y=int(np.floor((n - 1072000) / 20000)),
                            apple_captures=counts["apple"], google_captures=counts["google"]))
    expect = protocol["support"]["expected_before_outcomes"]
    actual = dict(rows=len(support), cells=len({r["cell_id"] for r in support}),
                  units=len({r["unit_id"] for r in support}), types=len({r["stl_type"] for r in support}),
                  apple_captures=sum(r["apple_captures"] for r in support),
                  google_captures=sum(r["google_captures"] for r in support))
    require(actual == expect, f"prospective support mismatch: {actual} != {expect}")
    return support, actual


def scope_support(support, columns):
    groups = {}
    for i, row in enumerate(support):
        key = tuple(row[k] for k in columns)
        groups.setdefault(key, []).append(i)
    included = [v for v in groups.values() if len(v) >= 2]
    singleton = [v[0] for v in groups.values() if len(v) == 1]
    included.sort(key=lambda v: v[0])
    included_idx = np.asarray(sorted(i for g in included for i in g), dtype=np.int64)
    require(len(included_idx) + len(singleton) == len(support), "scope partition")
    return included, included_idx, singleton


def load_selected_means(path: Path, support, dim: int):
    positions = {(r["unit_id"], r["recorded_season"]): i for i, r in enumerate(support)}
    a = np.empty((len(support), dim), dtype=np.float64)
    b = np.empty_like(a)
    hit = np.zeros((len(support), 2), dtype=bool)
    f = pq.ParquetFile(path)
    require(set(VALUE_COLUMNS) <= set(f.schema_arrow.names), f"missing saved moments: {path}")
    for batch in f.iter_batches(batch_size=512, columns=VALUE_COLUMNS, use_threads=False):
        for row in batch.to_pylist():
            ix = positions.get((row["unit_id"], row["season"]))
            if ix is None or row["provider"] not in ("apple", "google"):
                continue
            j = 0 if row["provider"] == "apple" else 1
            require(not hit[ix, j], "duplicate selected moment")
            count = int(row["capture_count"])
            require(count == support[ix][f'{row["provider"]}_captures'], "selected count changed")
            vector = np.frombuffer(row["vector_sum_f64le"], dtype="<f8")
            require(vector.size == dim and np.all(np.isfinite(vector)), "bad FP64 moment")
            q = float(row["sum_squared_capture_norm"])
            require(np.isfinite(q) and q >= 0, "bad squared capture norm")
            (a if j == 0 else b)[ix] = vector / count
            hit[ix, j] = True
    require(bool(np.all(hit)), "selected moments missing")
    return a, b


def centered(a, b, groups):
    aa = np.zeros_like(a)
    bb = np.zeros_like(b)
    for group in groups:
        aa[group] = a[group] - a[group].mean(axis=0, dtype=np.float64)
        bb[group] = b[group] - b[group].mean(axis=0, dtype=np.float64)
    return aa, bb


def permutations(groups, n_rows: int, n_perm: int, seed: int):
    rng = np.random.default_rng(seed)
    base = np.arange(n_rows, dtype=np.int32)
    result = np.tile(base, (n_perm, 1))
    for p in range(n_perm):
        for group in groups:
            result[p, group] = rng.permutation(group)
    return result


def statistics(a, b, groups, included_idx, perm):
    ac, bc = centered(a, b, groups)
    a_use, b_use = ac[included_idx], bc[included_idx]
    ea = float(np.einsum("ij,ij->", a_use, a_use, dtype=np.float64))
    eb = float(np.einsum("ij,ij->", b_use, b_use, dtype=np.float64))
    if ea <= 0 or eb <= 0:
        return dict(estimable=False, covariance=None, apple_energy=ea, google_energy=eb,
                    R=None, null_R=None)
    denominator = np.sqrt(ea) * np.sqrt(eb)
    covariance = float(np.einsum("ij,ij->", a_use, b_use, dtype=np.float64))
    null = np.empty(len(perm), dtype=np.float64)
    for j, indices in enumerate(perm):
        null[j] = np.einsum("ij,ij->", ac[included_idx], bc[indices[included_idx]], dtype=np.float64) / denominator
    return dict(estimable=True, covariance=covariance, apple_energy=ea, google_energy=eb,
                R=covariance / denominator, null_R=null.tolist(),
                null_reference=dict(median=float(np.median(null)), minimum=float(np.min(null)),
                                    maximum=float(np.max(null)),
                                    percentile_2_5=float(np.percentile(null, 2.5)),
                                    percentile_97_5=float(np.percentile(null, 97.5))))


def binding(protocol_path, input_root, banks):
    files = [input_root / "units/units.parquet"]
    for bank in banks:
        files.extend([input_root / "compute" / f"{bank}.strata.parquet",
                      input_root / "compute" / f"{bank}.aggregation.complete.json"])
    out = {}
    for path in files:
        stat = path.stat()
        out[str(path)] = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=sha256(path))
    return dict(protocol_sha256=sha256(protocol_path), runner_sha256=sha256(Path(__file__)), sources=out)


def write_figure(out: Path, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, scope in zip(axes, ("primary", "local_sensitivity")):
        labels = []
        for j, bank in enumerate(("7b", "aim", "vjepa2")):
            item = results[bank][scope]
            labels.append(bank)
            if item["estimable"]:
                lo, hi = item["null_reference"]["percentile_2_5"], item["null_reference"]["percentile_97_5"]
                ax.plot([lo, hi], [j, j], lw=7, color="0.75", solid_capstyle="round")
                ax.plot(item["R"], j, "o", color="#174a79", ms=8)
        ax.set_yticks(range(3), labels)
        ax.set_title(scope.replace("_", " "))
        ax.set_xlabel("Residual-vector cosine R")
        ax.axvline(0, color="0.5", lw=0.8)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Apple–Google within-stratum recurrence\nDot: observed; gray: 2.5–97.5% shuffled reference")
    fig.tight_layout()
    fig.savefig(out / "provider_recurrence.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    require(protocol["schema"] == "task6_provider_recurrence/1", "protocol schema")
    input_root, out = Path(protocol["input_root"]), Path(protocol["output_root"])
    if not args.run:
        print(json.dumps(dict(protocol=str(args.protocol), input_root=str(input_root), output_root=str(out),
                              bank_dimensions=protocol["banks"], feature_access=False)))
        return
    start, read_start = time.monotonic(), physical_read_bytes()
    require(os.statvfs(out.parent).f_bavail * os.statvfs(out.parent).f_frsize >=
            protocol["resources"]["output_free_floor_gib"] * 2**30, "output disk below free floor")
    out.mkdir(parents=True, exist_ok=True)
    support, counts = select_support(protocol, input_root)
    bind = binding(args.protocol, input_root, protocol["banks"])
    existing = out / "source_binding.json"
    if existing.exists():
        require(json.loads(existing.read_text()) == bind, "resume source/protocol binding mismatch")
    else:
        require(not any(out.iterdir()), "nonempty unbound output directory")
        atomic_json(existing, bind)
    support_path = out / "support.parquet"
    if support_path.exists():
        require(pq.read_table(support_path).to_pylist() == support, "resume support mismatch")
    else:
        atomic_parquet(support_path, support)
    scopes = {}
    for name, columns in (("primary", protocol["measurement"]["primary_strata"]),
                          ("local_sensitivity", protocol["measurement"]["local_sensitivity_strata"])):
        groups, indices, singles = scope_support(support, columns)
        detail = dict(scope=name, columns=columns, rows=int(len(indices)), groups=len(groups),
                      excluded_singleton_rows=len(singles), apple_captures=sum(support[i]["apple_captures"] for i in indices),
                      google_captures=sum(support[i]["google_captures"] for i in indices),
                      included_indices=indices.tolist(), groups_indices=groups)
        scopes[name] = (groups, indices, detail)
        path = out / f"{name}.scope.json"
        if path.exists():
            require(json.loads(path.read_text()) == detail, "resume scope mismatch")
        else:
            atomic_json(path, detail)
        rows = [dict(**support[i], exclusion="singleton_stratum", scope=name) for i in singles]
        path = out / f"{name}.excluded_singletons.parquet"
        if path.exists():
            require(pq.read_table(path).to_pylist() == rows, "resume singleton support mismatch")
        elif rows:
            atomic_parquet(path, rows)
        else:
            atomic_parquet(path, [], schema=pa.schema([("unit_id", pa.int64()),
                                                      ("scope", pa.string()),
                                                      ("exclusion", pa.string())]))
    perms = {}
    for name, (groups, _, _) in scopes.items():
        matrix = permutations(groups, len(support), protocol["controls"]["permutations"],
                              protocol["controls"]["seed"])
        perms[name] = matrix
        path = out / f"{name}.permutations.npy"
        if path.exists():
            require(np.array_equal(np.load(path), matrix), "resume permutation mismatch")
        else:
            tmp = path.with_name(path.name + ".tmp")
            with tmp.open("wb") as f:
                np.save(f, matrix)
            os.replace(tmp, path)
    results = {}
    for bank, dim in protocol["banks"].items():
        receipt_path = out / f"{bank}.complete.json"
        a_path, b_path = out / f"{bank}.apple_means.npy", out / f"{bank}.google_means.npy"
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            require(receipt["binding"] == bind, f"{bank} resume binding mismatch")
            require(sha256(a_path) == receipt["apple_means_sha256"] and
                    sha256(b_path) == receipt["google_means_sha256"], f"{bank} means hash mismatch")
            results[bank] = receipt["scopes"]
            continue
        bank_start = time.monotonic()
        a, b = load_selected_means(input_root / "compute" / f"{bank}.strata.parquet", support, dim)
        for path, arr in ((a_path, a), (b_path, b)):
            tmp = path.with_name(path.name + ".tmp")
            with tmp.open("wb") as f:
                np.save(f, arr)
            os.replace(tmp, path)
        result = {}
        for name, (groups, indices, detail) in scopes.items():
            result[name] = dict(statistics(a, b, groups, indices, perms[name]),
                                support_rows=detail["rows"], support_groups=detail["groups"],
                                excluded_singleton_rows=detail["excluded_singleton_rows"],
                                apple_captures=detail["apple_captures"], google_captures=detail["google_captures"])
        results[bank] = result
        atomic_json(receipt_path, dict(schema="task6_provider_bank/1", bank=bank, dimension=dim,
                                       binding=bind, support_sha256=sha256(support_path),
                                       apple_means_sha256=sha256(a_path), google_means_sha256=sha256(b_path),
                                       scopes=result, wall_seconds=time.monotonic()-bank_start,
                                       maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        print(json.dumps(dict(bank=bank, phase="complete", wall_seconds=time.monotonic()-bank_start)), flush=True)
    write_figure(out, results)
    summary = dict(schema="task6_provider_recurrence/1", binding=bind, selected_support=counts,
                   scopes={k:v[2] | {"included_indices": None, "groups_indices": None} for k,v in scopes.items()},
                   results=results, wall_seconds=time.monotonic()-start,
                   maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   physical_read_bytes=max(0, physical_read_bytes()-read_start))
    atomic_json(out / "summary.json", summary)
    print(json.dumps(dict(phase="complete", wall_seconds=summary["wall_seconds"],
                          maxrss_kib=summary["maxrss_kib"], physical_read_bytes=summary["physical_read_bytes"])), flush=True)


def physical_read_bytes():
    try:
        for line in Path("/proc/self/io").read_text().splitlines():
            if line.startswith("read_bytes:"):
                return int(line.split(":", 1)[1])
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    main()
