"""Selected Task 9 family support on a frozen four-view city roster.

This reads existing measurements only.  It does not fit a model, compare
outcomes, infer missing images, or select a cohort from feature values.  The
input roster must already have been frozen by the coordinator.  Run through
the workstation's shared memory gate when reading actual rows.

The frozen roster names SHA-bound ``images.jsonl`` and ``pairs.jsonl``. Images
carry exact catalog identities and capture/slot IDs; pairs carry id_a/id_b.
An optional Task 4 style H/Q exact-row plan may be supplied separately.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import resource
import struct
import time
import zipfile

import numpy as np

from scripts.representation_catalog.reader import RepresentationReader, verify_regional_codes
from scripts.representation_catalog.attention import read_attention
from scripts.representation_catalog import spatial as spatial_reader


SCHEMA = "task9_selected_family_support/1"
IDENTITY = ("global_index", "image_uid", "embedding_file", "row_index_in_file", "array_row")
BANKS = ("scene_dense", "region_dense", "scene_sparse", "region_sparse")
ATTENTION_LAYERS = (12, 18)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def file_identity(path):
    s = Path(path).stat()
    return {"path": str(Path(path).resolve()), "device": s.st_dev, "inode": s.st_ino,
            "bytes": s.st_size, "mtime_ns": s.st_mtime_ns, "ctime_ns": s.st_ctime_ns}


def write_json(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    temp = path.with_name("." + path.name + f".{os.getpid()}.tmp")
    temp.write_bytes(raw)
    os.replace(temp, path)


def frozen_roster(path, max_views):
    raw = Path(path).read_bytes()
    if len(raw) > 16 << 20:
        raise ValueError("Roster exceeds 16 MiB")
    roster = json.loads(raw)
    if not isinstance(roster, dict) or roster.get("schema") != "task9_fit_family_qualification_roster_v1":
        raise ValueError("Unexpected frozen Task 9 roster schema")
    source = {}
    for name in ("images.jsonl", "pairs.jsonl"):
        rec = roster["files"][name]
        file = Path(rec["path"])
        if file.stat().st_size != rec["bytes"] or digest(file) != rec["sha256"]:
            raise ValueError("Frozen roster member changed: " + name)
        source[name] = [json.loads(line) for line in file.read_text().splitlines()]
    images, edges = source["images.jsonl"], source["pairs.jsonl"]
    if len(images) != roster["image_count"] or len(edges) != roster["candidate_pair_count"]:
        raise ValueError("Frozen roster member count changed")
    views, captures = {}, {}
    for view in images:
        cid = view["capture_id"]
        capture = captures.setdefault(cid, {"capture_id": cid, "views": []})
        capture["views"].append(view)
    for cid, capture in captures.items():
        if len(capture["views"]) != 4:
            raise ValueError("Each capture must have exactly four views")
        slots = set()
        for view in capture["views"]:
            if not all(k in view for k in IDENTITY):
                raise ValueError("Selected view lacks exact catalog identity")
            slot = view.get("view_in_capture", view.get("view_slot"))
            if type(slot) is not int or not 0 <= slot < 4 or slot in slots:
                raise ValueError("Capture view slots must be exactly 0..3")
            slots.add(slot)
            g = view["global_index"]
            if type(g) is not int or g < 0 or g in views or not isinstance(view["image_uid"], str):
                raise ValueError("Duplicate or invalid selected global index")
            views[g] = (cid, slot, view)
        if slots != set(range(4)):
            raise ValueError("Incomplete four-view capture")
    if len(captures) != roster["capture_count"]:
        raise ValueError("Frozen capture count changed")
    if not 1 <= len(views) <= max_views:
        raise ValueError(f"Selected view count outside 1..{max_views}")
    if not edges:
        raise ValueError("Roster has no selected edges")
    edge_ids = set()
    for edge in edges:
        a, b = edge["id_a"], edge["id_b"]
        if a == b or a not in captures or b not in captures:
            raise ValueError("Edge endpoint outside selected captures")
        key = tuple(sorted((a, b)))
        if key in edge_ids:
            raise ValueError("Duplicate selected edge")
        edge_ids.add(key)
    if set(captures) != {x for pair in edge_ids for x in pair}:
        raise ValueError("Unreferenced capture in roster")
    return roster, views, captures, edges, hashlib.sha256(raw).hexdigest()


def array_check(array, shape, dtype=None, finite=True):
    a = np.asarray(array)
    return (a.shape == shape and (dtype is None or a.dtype == np.dtype(dtype))
            and (not finite or np.isfinite(a).all()))


def bank_support(name, bank):
    status = bank["status"]
    answer = {"status": status, "source": bank.get("provenance", {}), "shape_valid": False}
    if status != "available":
        return answer
    arrays = bank["arrays"]
    if name == "scene_dense":
        valid = array_check(arrays["embedding"], (4096,), "float16")
    elif name == "region_dense":
        valid = (array_check(arrays["q"], (64, 1024), "int8", False)
                 and array_check(arrays["scale"], (64,), "float16")
                 and array_check(arrays["tokens"], (64, 1024), "float32"))
    elif name == "scene_sparse":
        ptr, ids, val = (np.asarray(arrays[k]) for k in ("indptr", "indices", "values"))
        valid = (ptr.shape == (2,) and ptr[0] == 0 and ptr[1] == len(ids) == len(val)
                 and ids.dtype == np.int32 and val.dtype == np.float32
                 and np.isfinite(val).all() and np.all(val >= 0))
        answer["nonzero"] = int(len(ids))
    else:
        ptr, ids, val = (np.asarray(arrays[k]) for k in ("indptr", "indices", "values"))
        valid = (ptr.shape == (65,) and ptr[0] == 0 and ptr[-1] == len(ids) == len(val)
                 and np.all(np.diff(ptr) >= 0) and ids.dtype == np.uint16
                 and val.dtype == np.float16 and np.isfinite(val).all() and np.all(val >= 0)
                 and array_check(arrays["token_l2"], (64,), "float32"))
        answer["nonzero"] = int(len(ids))
        answer["cells_with_code"] = int(np.count_nonzero(np.diff(ptr)))
    answer["shape_valid"] = bool(valid)
    if not valid:
        answer["status"] = "invalid_shape_or_value"
    return answer


def attention_support(value, row):
    meta, arrays = value["metadata"], value["arrays"]
    origin = meta["provenance"]
    for key in IDENTITY:
        if origin[key] != row[key]:
            raise ValueError("Attention selected identity mismatch: " + key)
    if meta["layers"] != [6, 12, 18, 24]:
        raise ValueError("Unexpected attention layer list")
    support = np.unpackbits(np.asarray(arrays["support"], dtype=np.uint8), bitorder="big")
    if support.shape != (1096,) or support[1089:].any():
        raise ValueError("Invalid attention support packing")
    answer = {"status": "available", "source": origin, "support_patches": int(support[:1089].sum()), "layers": {}}
    for layer in ATTENTION_LAYERS:
        i = meta["layers"].index(layer)
        labels = np.asarray(arrays["labels"][i])
        counts = np.asarray(arrays["cnt"][i])
        occupied = counts > 0
        valid = (labels.shape == (1089,) and np.isin(labels, [*range(8), 255]).all()
                 and counts.shape == (8,) and int(counts.sum()) <= 1089
                 and np.asarray(arrays["cls_part"][i]).shape == (16, 8)
                 and np.asarray(arrays["pp"][i]).shape == (8, 8)
                 and np.asarray(arrays["pp_sd"][i]).shape == (8, 8)
                 and np.isfinite(np.asarray(arrays["cls_part"][i])[:, occupied]).all()
                 and np.isfinite(np.asarray(arrays["pp"][i])[np.ix_(occupied, occupied)]).all()
                 and np.isfinite(np.asarray(arrays["pp_sd"][i])[np.ix_(occupied, occupied)]).all())
        answer["layers"][str(layer)] = {"status": "available" if valid else "invalid_shape_or_value",
                                         "occupied_parts": int(occupied.sum()),
                                         "part_count_total": int(counts.sum())}
    return answer


class GraphSupport:
    """Verified per-shard graph tables, retaining ragged selected-row support."""

    def __init__(self, reader, views):
        self.reader = reader
        self.wanted = {}
        for g, (_, _, view) in views.items():
            self.wanted.setdefault(Path(view["embedding_file"]).stem, set()).add(g)
        self.active = None
        self.tables = None
        self.source = None
        verified = spatial_reader._document(reader.catalog.source / "verify_complete.json")
        if verified.get("schema") != spatial_reader.SCHEMA or verified.get("complete") is not True:
            raise ValueError("City graph generation is not verified complete")
        self.verification_sha256 = digest(reader.catalog.source / "verify_complete.json")

    def read(self, row):
        root = self.reader.catalog.source
        stem = Path(row["embedding_file"]).stem
        if stem != self.active:
            receipt_path = root / "graphs" / f"{stem}.receipt.json"
            receipt = spatial_reader._document(receipt_path)
            store = spatial_reader._document(root / "store" / f"{stem}.receipt.json")
            if (receipt.get("schema") != spatial_reader.SCHEMA or receipt.get("complete") is not True
                    or store.get("schema") != spatial_reader.SCHEMA or store.get("complete") is not True
                    or receipt.get("stem") != stem or store.get("stem") != stem):
                raise ValueError("City graph/store receipt mismatch")
            if receipt.get("dependencies", {}).get("sidecar_sha256") != store.get("sidecar_sha256"):
                raise ValueError("Graph/store sidecar dependency mismatch")
            if receipt.get("dependencies", {}).get("store_sha256") != store.get("npz_sha256"):
                raise ValueError("Graph/store numerical dependency mismatch")
            paths = {}
            for name in ("scenes", "nodes", "edges", "relations"):
                path = root / "graphs" / f"{stem}.{name}.parquet"
                if digest(path) != receipt.get(name + "_sha256"):
                    raise ValueError("Graph table digest mismatch: " + name)
                paths[name] = path
            import pyarrow.dataset as ds
            wanted = sorted(self.wanted[stem])
            columns = {
                "scenes": ["global_index", "image_uid", "embedding_file", "row_index_in_file", "sample_key",
                           "image_type", "pixel_sha256", "atom_codes_sha256", "schema", "status", "support_patches"],
                "nodes": ["global_index", "layer", "heap_id", "exists"],
                "edges": ["global_index", "layer", "node_a", "node_b", "both_exist",
                          "relative_depth", "occludes"],
                "relations": ["global_index", "layer", "node_middle", "node_a", "node_b", "depth_between"],
            }
            grouped = {name: {} for name in columns}
            for name, path in paths.items():
                table = ds.dataset(path, format="parquet").to_table(
                    filter=ds.field("global_index").isin(wanted), columns=columns[name])
                for record in table.to_pylist():
                    grouped[name].setdefault(record["global_index"], []).append(record)
            self.active = stem
            self.tables = grouped
            self.source = {"graph_receipt_sha256": digest(receipt_path),
                           "verification_sha256": self.verification_sha256,
                           "store_sha256": store["npz_sha256"]}
            self.store = store
        tables = {name: self.tables[name].get(row["global_index"], [])
                  for name in ("scenes", "nodes", "edges", "relations")}
        scene = spatial_reader._one(tables.pop("scenes"), "scene")
        spatial_reader._check_identity(scene, row["embedding_file"], row["global_index"], row["image_uid"])
        if scene.get("schema") != spatial_reader.SCHEMA or scene.get("status") != "ok":
            raise ValueError("Selected graph scene status/schema invalid")
        for key in ("row_index_in_file", "sample_key", "image_type", "pixel_sha256", "atom_codes_sha256"):
            if scene.get(key) != row.get(key):
                raise ValueError("Selected graph scene identity differs: " + key)
        for name, keys in (("nodes", ("layer", "heap_id")),
                           ("edges", ("layer", "node_a", "node_b")),
                           ("relations", ("layer", "node_middle", "node_a", "node_b"))):
            values = [tuple(x.get(k) for k in keys) for x in tables[name]]
            if len(values) != len(set(values)) or any(x[0] not in (6, 12, 18, 24) for x in values):
                raise ValueError("Duplicate or invalid graph row key: " + name)
        arrays = spatial_reader._stored_arrays(root / "store" / f"{stem}.npz", row["array_row"],
                    row["global_index"], self.store["npz_sha256"], self.reader._open_shard)
        support = int(sum(arrays["retained"]["values"]))
        if support != row["support_patches"] or support != scene.get("support_patches"):
            raise ValueError("Graph/canonical retained support mismatch")
        layer = {}
        for n in ATTENTION_LAYERS:
            nn = [x for x in tables["nodes"] if x["layer"] == n]
            ee = [x for x in tables["edges"] if x["layer"] == n]
            rr = [x for x in tables["relations"] if x["layer"] == n]
            expected_slots = set(range(7, 15))
            existing = {x["heap_id"] for x in nn if x.get("exists")}
            expected_edges = set(itertools.combinations(range(7, 15), 2))
            expected_relations = {(middle, a, b) for middle in existing
                                  for a, b in itertools.combinations(sorted(existing - {middle}), 2)}
            valid = (len(nn) == 8 and {x["heap_id"] for x in nn} == expected_slots
                     and len(ee) == 28 and {(x["node_a"], x["node_b"]) for x in ee} == expected_edges
                     and {(x["node_middle"], x["node_a"], x["node_b"]) for x in rr} == expected_relations)
            layer[str(n)] = {"nodes": len(nn), "existing_nodes": sum(bool(x.get("exists")) for x in nn),
                             "edges": len(ee), "both_existing_edges": sum(bool(x.get("both_exist")) for x in ee),
                             "relations": len(rr), "expected_relations_from_existing_nodes": len(expected_relations),
                             "producer_structure_valid": bool(valid),
                             "relative_depth_available": sum(x.get("relative_depth") is not None for x in ee),
                             "occlusion_available": sum(x.get("occludes") is not None for x in ee),
                             "depth_between_available": sum(x.get("depth_between") is not None for x in rr)}
        valid = all(v["producer_structure_valid"] for v in layer.values())
        return {"status": "available" if valid else "invalid_producer_structure", "source": self.source,
                "support_patches": support,
                "depth_valid_cells": int(np.count_nonzero(arrays["cell_valid"]["values"])), "layers": layer}


def build_hq_plan(views, max_index_files=4096):
    """Exact selected-score offsets, following task4_repeat_score_support.py."""
    release = Path("/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007")
    path = release / "release/scores.json"
    raw = path.read_bytes()
    if len(raw) > 16 << 20:
        raise ValueError("Released score manifest exceeds metadata bound")
    manifest = json.loads(raw)
    model = "9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475"
    if manifest["model"] != model or manifest["axes"] != 2112:
        raise ValueError("Released score model is not frozen H/Q model")
    record = manifest["view_scores"]
    if record["dtype"] != "float16" or record["identity"]["model"] != model:
        raise ValueError("Released score dtype/model mismatch")
    files = record["files"]
    indices_cache, selected_shards, plan = {}, {}, {}
    def metadata(z, name):
        info = z.getinfo(name + ".npy")
        if info.file_size > 4 << 20:
            raise ValueError("Score metadata member exceeds 4 MiB")
        return np.load(io.BytesIO(z.read(name + ".npy")), allow_pickle=False)
    def indices(k):
        if k not in indices_cache:
            if len(indices_cache) >= max_index_files:
                raise ValueError("Score shard-index metadata file budget exceeded")
            item = files[k]
            f = Path(item["path"])
            s = f.stat()
            if s.st_size != item["bytes"] or s.st_mtime_ns != item["mtime_ns"]:
                raise ValueError("Released score shard changed")
            with zipfile.ZipFile(f) as z:
                arr = metadata(z, "global_index")
            if not 0 < len(arr) <= 512 or not np.all(np.diff(arr) > 0):
                raise ValueError("Released score index is invalid")
            indices_cache[k] = arr
        return indices_cache[k]
    for g, (cid, _, view) in sorted(views.items()):
        lo, hi = 0, len(files)
        while lo < hi:
            mid = (lo + hi) // 2
            if int(indices(mid)[-1]) < g:
                lo = mid + 1
            else:
                hi = mid
        if lo >= len(files):
            raise ValueError("Selected H/Q row beyond released score index")
        ind = indices(lo)
        offset = int(np.searchsorted(ind, g))
        if offset >= len(ind) or int(ind[offset]) != g:
            raise ValueError("Selected H/Q score global index missing")
        if lo not in selected_shards:
            item = files[lo]
            f = Path(item["path"])
            with zipfile.ZipFile(f) as z:
                meta = {k: metadata(z, k) for k in ("capture_id", "support_bits", "observed_cells")}
                info = z.getinfo("scores.npy")
                if info.compress_type != zipfile.ZIP_STORED:
                    raise ValueError("H/Q score rows are not direct-access stored")
                with z.open("scores.npy") as stream:
                    version = np.lib.format.read_magic(stream)
                    shape, fortran, dtype = np.lib.format._read_array_header(stream, version)
                    header = stream.tell()
                if shape != (len(ind), 2112) or fortran or dtype != np.dtype("float16"):
                    raise ValueError("H/Q score array shape/dtype mismatch")
                with f.open("rb") as stream:
                    stream.seek(info.header_offset)
                    local = stream.read(30)
                name_len, extra_len = struct.unpack_from("<HH", local, 26)
                data_offset = info.header_offset + 30 + name_len + extra_len + header
            selected_shards[lo] = {"identity": file_identity(f), "release_identity": item,
                                   "score_data_offset": data_offset, "score_shape": list(shape),
                                   "metadata": meta}
        shard = selected_shards[lo]
        meta = shard["metadata"]
        mask = int(view["E_bits_hex"], 16)
        if (int(meta["capture_id"][offset]) != cid or int(meta["support_bits"][offset]) != mask
                or int(meta["observed_cells"][offset]) != mask.bit_count()):
            raise ValueError("H/Q selected score capture/support differs")
        plan[g] = {"global_index": g, "row_in_shard": offset, "shard_index": lo,
                   "score_byte_offset": shard["score_data_offset"] + offset * 2112 * 2}
    for shard in selected_shards.values():
        del shard["metadata"]
    data = {"model": model, "manifest": file_identity(path),
            "manifest_sha256": hashlib.sha256(raw).hexdigest(), "score_identity": record["identity"],
            "shards": {str(k): v for k, v in selected_shards.items()},
            "selected_rows": list(plan.values()), "index_files_read": len(indices_cache)}
    return data, plan


def hq_support(index, bound):
    data, plan = bound
    row = plan[index]
    shard = data["shards"][str(row["shard_index"])]
    path = Path(shard["identity"]["path"])
    actual = file_identity(path)
    for key in ("bytes", "mtime_ns", "inode", "device", "ctime_ns"):
        if actual[key] != shard["identity"][key]:
            raise ValueError("H/Q score shard changed: " + key)
    if row["score_byte_offset"] + 2112 * 2 > actual["bytes"]:
        raise ValueError("H/Q score row exceeds shard")
    with path.open("rb") as f:
        f.seek(row["score_byte_offset"])
        raw = f.read(2112 * 2)
    if len(raw) != 2112 * 2:
        raise ValueError("Short H/Q score row")
    values = np.frombuffer(raw, dtype=np.float16)
    return {"status": "available" if np.isfinite(values).all() else "invalid_nonfinite",
            "source": actual, "row_in_shard": row["row_in_shard"],
            "score_sha256": hashlib.sha256(raw).hexdigest(),
            "stored_coordinate_count": 2112, "meaning": "rotated scene scores, not direct H/Q or SAE coefficients"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roster", required=True)
    p.add_argument("--catalog", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--preflight", action="store_true", help="Metadata and source-size forecast only")
    p.add_argument("--max-views", type=int, default=4096)
    p.add_argument("--max-scene-stream-mib", type=int, default=8192)
    p.add_argument("--max-wall-s", type=int, default=1800)
    a = p.parse_args()
    start = time.monotonic()
    roster, views, captures, edges, roster_sha = frozen_roster(a.roster, a.max_views)
    hq = build_hq_plan(views)
    stems = sorted({Path(v[2]["embedding_file"]).stem for v in views.values()})
    # Source itself is taken from the catalogue at runtime. This list is only
    # an input forecast; it neither reads any feature value nor selects rows.
    forecast = {"views": len(views), "captures": len(captures), "edges": len(edges),
                "stems": len(stems), "hq_index_files": hq[0]["index_files_read"],
                "hq_score_value_bytes": len(views) * 2112 * 2,
                "hq_score_shards": len(hq[0]["shards"]),
                "max_global_index": max(views)}
    with zipfile.ZipFile(Path(__file__).resolve().parents[3] /
          "graph_pipeline/outputs_v2_7b/interrogation/sae_native4096conv_m32768_k64_codes.npz") as z:
        forecast["scene_sae_full_uncompressed_bytes"] = sum(z.getinfo(k + ".npy").file_size
                 for k in ("indptr", "indices", "data"))
        forecast["scene_pointer_prefix_bytes_lower_bound"] = (max(views) + 2) * 4
    if a.preflight:
        print(json.dumps(forecast, indent=2))
        return
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    input_binding = {"roster": file_identity(a.roster), "roster_sha256": roster_sha,
                     "catalog": file_identity(a.catalog), "catalog_sha256": digest(a.catalog),
                     "hq_manifest_sha256": hq[0]["manifest_sha256"], "code_sha256": digest(__file__)}
    bound_path = output / "binding.json"
    if bound_path.exists():
        if json.loads(bound_path.read_text()) != input_binding:
            raise ValueError("Output directory is bound to changed inputs")
    else:
        if any(output.iterdir()):
            raise ValueError("Unbound output directory is not empty")
        write_json(bound_path, input_binding)
    rows_dir = output / "views"
    rows_dir.mkdir(exist_ok=True)
    write_json(output / "hq_plan.json", hq[0])
    write_json(output / "preflight.json", forecast)
    with RepresentationReader(a.catalog) as reader:
        # The compressed scene SAE is streamed exactly once to the largest
        # selected row; no absent row is confused with a stream-budget gap.
        prefetch = reader.banks.prefetch_scene_rows(sorted(views),
                              max_stream_bytes=a.max_scene_stream_mib << 20)
        graphs = GraphSupport(reader, views)
        for index, (capture_id, slot, selected) in sorted(views.items(), key=lambda x: x[1][2]["embedding_file"]):
            path = rows_dir / f"{index}.json"
            if path.exists():
                old = json.loads(path.read_text())
                if old.get("input_binding") != input_binding or old.get("identity") != {k: selected[k] for k in IDENTITY}:
                    raise ValueError("Stale selected view checkpoint")
                continue
            if time.monotonic() - start >= a.max_wall_s:
                raise TimeoutError("Task 9 support wall limit reached; completed view checkpoints remain")
            row = reader.catalog.resolve(global_index=index)
            for key in IDENTITY:
                if row[key] != selected[key]:
                    raise ValueError("Frozen roster differs from catalog: " + key)
            if row["status"] != "ok":
                raise ValueError("Selected city producer status is not ok")
            banks = reader.banks.read_image(index, row["embedding_file"], row["row_index_in_file"],
                      sample_key=row["sample_key"], image_type=row["image_type"], image_uid=row["image_uid"])
            verify_regional_codes(row, banks["region_sparse"])
            family = {name: bank_support(name, banks[name]) for name in BANKS}
            regional = banks["region_sparse"]
            if regional["status"] == "available":
                ptr = np.asarray(regional["arrays"]["indptr"])
                mask = int(row["E_bits_hex"], 16)
                family["ordered_pattern"] = {"status": "available" if family["region_sparse"]["shape_valid"] else "invalid",
                      "cells": 64, "order": "row_major_8x8", "E_bits_hex": row["E_bits_hex"],
                      "supported_cells": mask.bit_count(),
                      "nonzero_per_cell": np.diff(ptr).astype(int).tolist(),
                      "meaning": "ordered genuine regional SAE activations; distinct from released H/Q scene scores"}
            else:
                family["ordered_pattern"] = {"status": regional["status"]}
            attention = read_attention(reader.catalog.source / "store", row["embedding_file"], row["array_row"],
                                       reader_factory=reader._open_shard)
            family["attention"] = attention_support(attention, row)
            family["spatial"] = graphs.read(row)
            if family["spatial"]["support_patches"] != family["attention"]["support_patches"]:
                raise ValueError("Attention and spatial support masks disagree")
            family["ordered_hq"] = hq_support(index, hq)
            result = {"schema": SCHEMA, "input_binding": input_binding,
                      "identity": {k: selected[k] for k in IDENTITY},
                      "capture_id": capture_id, "view_in_capture": slot, "families": family}
            write_json(path, result)
    records = {g: json.loads((rows_dir / f"{g}.json").read_text()) for g in views}
    def complete(r):
        f = r["families"]
        return (all(f[n]["status"] == "available" and f[n]["shape_valid"] for n in BANKS)
                and f["attention"]["status"] == "available"
                and all(f["attention"]["layers"][str(n)]["status"] == "available" for n in ATTENTION_LAYERS)
                and f["spatial"]["status"] == "available"
                and f["ordered_pattern"]["status"] == "available"
                and f["ordered_hq"]["status"] == "available")
    capture_status = {cid: all(complete(records[v["global_index"]]) for v in cap["views"])
                      for cid, cap in captures.items()}
    edge_status = [{"a": e["id_a"], "b": e["id_b"],
                    "complete": capture_status[e["id_a"]] and capture_status[e["id_b"]]}
                   for e in edges]
    statuses = Counter(f"{name}:{value['status']}" for r in records.values()
                       for name, value in r["families"].items())
    summary = {"schema": SCHEMA, "input_binding": input_binding,
               "prefetch": prefetch, "views": len(views), "captures": len(captures), "edges": len(edge_status),
               "complete_views": sum(complete(r) for r in records.values()),
               "complete_captures": sum(capture_status.values()),
               "complete_edges": sum(x["complete"] for x in edge_status),
               "family_status_counts": dict(statuses), "capture_status": capture_status,
               "edge_status": edge_status,
               "cost": {"wall_s": time.monotonic() - start, "cpu_s": time.process_time(),
                        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
               "interpretation": "Selected payload and shape support only; no repeat effect or scientific exclusion."}
    write_json(output / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("views", "captures", "edges", "complete_views", "complete_captures", "complete_edges", "family_status_counts", "cost")}))


if __name__ == "__main__":
    main()
