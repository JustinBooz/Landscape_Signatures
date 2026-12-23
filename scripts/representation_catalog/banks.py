"""Read-only adapters for the existing dense and genuine sparse SAE banks.

The scene SAE is the converged 7B dictionary, not the 2,112 national axes.
Region sparse rows remain individual cells, not image-pooled atom summaries.
No inference, dictionary fitting, corpus scans, or production writes occur here.
"""
from __future__ import annotations

import bisect
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

_MAX_SCENE_ROWS = 4096
_MAX_MANIFEST_ROWS = 128


class BankContractError(ValueError):
    pass


class AccessBudgetExceeded(BankContractError):
    pass


class _ManifestMismatch(BankContractError):
    """The attested row contradicts one or more requested identity fields."""


def _readonly(value):
    array = np.array(value, copy=True)
    array.setflags(write=False)
    return array


def _remember(cache, key, value, limit):
    cache[key] = value
    if len(cache) > limit:
        cache.popitem(last=False)


def _identity(path, *, live=False):
    path = Path(path)
    stat = path.stat()
    info = dict(path=str(path), resolved_path=str(path.resolve()),
                bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if live:
        info.update(device=stat.st_dev, inode=stat.st_ino)
    return info


def _require(condition, message):
    if not condition:
        raise BankContractError(message)


def _merge_ranges(ranges):
    merged = []
    for lo, hi in sorted(ranges):
        if lo == hi:
            continue
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return merged


def _zip_header(archive, name):
    with archive.open(name) as handle:
        version = np.lib.format.read_magic(handle)
        readers = {(1, 0): np.lib.format.read_array_header_1_0,
                   (2, 0): np.lib.format.read_array_header_2_0}
        _require(version in readers, "Unsupported NPZ array header version")
        shape, fortran, dtype = readers[version](handle)
        offset = handle.tell()
    _require(not dtype.hasobject and not fortran, "Unsupported NPZ array layout")
    _require(archive.getinfo(name).file_size == offset + int(np.prod(shape)) * dtype.itemsize,
             "NPZ array length differs from its header")
    return shape, dtype, offset


def _stream_ranges(archive, name, ranges, header):
    """Read monotonically once, discarding skipped bytes in <=1 MiB buffers."""
    shape, dtype, offset = header
    output = []
    with archive.open(name) as handle:
        position = 0
        for lo, hi in _merge_ranges(ranges):
            _require(0 <= lo <= hi <= shape[0], "NPZ row range outside array")
            target = offset + lo * dtype.itemsize
            while position < target:
                chunk = handle.read(min(1 << 20, target - position))
                _require(bool(chunk), "Truncated NPZ member")
                position += len(chunk)
            size = (hi - lo) * dtype.itemsize
            blob = handle.read(size)
            _require(len(blob) == size, "Truncated NPZ slice")
            position += size
            output.append((lo, hi, np.frombuffer(blob, dtype=dtype).copy()))
    return output


def _range_value(chunks, lo, hi, dtype):
    if lo == hi:
        return np.empty(0, dtype=dtype)
    for start, stop, values in chunks:
        if start <= lo and hi <= stop:
            return values[lo - start:hi - start]
    raise BankContractError("Requested NPZ slice was not read")


class RepresentationBanks:
    """Configurable lazy CPU readers; returned numerical arrays are read-only.

    ``read_image`` accepts the *verified native manifest* row and shard mapping.
    Its four records have ``status``, ``arrays``, ``provenance``, ``geometry``.
    Missing/budget-limited families are explicit records, never zero vectors.
    ``prefetch_scene_rows`` can read a chosen late sample in one bounded prefix
    pass, keeping only selected rows. Callers authorize/gate that larger read.
    """

    def __init__(self, config=None):
        supplied = dict(config or {})
        root = Path(supplied.pop("repo_root", Path(__file__).resolve().parents[2]))
        gp = root / "graph_pipeline"
        scene = gp / "outputs_v2_7b"
        stem = scene / "interrogation/sae_native4096conv_m32768_k64"
        region = gp / "outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv"
        self.config = dict(
            scene_embeddings=str(scene / "embeddings_normed.mmap"),
            scene_shape=str(scene / "embeddings_normed_shape.json"),
            scene_manifest=str(scene / "manifest.parquet"),
            scene_alignment=str(scene / "V2_ALIGNMENT_ATTESTED.marker"),
            scene_variant="7b_v2", manifest_batch_rows=8192, max_manifest_group_rows=2_000_000,
            scene_codes=str(stem) + "_codes.npz",
            scene_decoder_atoms=str(stem) + "_atoms.npy",
            scene_checkpoint=str(stem) + "_ckpt.pt",
            scene_summary=str(stem) + "_summary.json",
            patch_index=str(gp / "outputs_v2_vitl/patch_stream_index.json"),
            region_flat_dir="/media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925",
            region_dictionary=str(region / "params.pt"),
            region_decoder_atoms=str(region / "atoms.npy"),
            region_summary=str(region / "summary.json"),
            region_score_meta=str(region / "score_meta.json"),
            scene_dim=4096, region_dim=1024, region_cells=64,
            dictionary_size=32768, max_scene_stream_bytes=16 << 20,
            max_scene_retained_bytes=64 << 20, max_decoder_rows=1024,
        )
        unknown = set(supplied) - set(self.config)
        _require(not unknown, "Unknown bank configuration: " + ", ".join(sorted(unknown)))
        self.config.update(supplied)
        self._cache = {}
        # Evict payloads independently of the lifetime file identity checks.
        self._json_cache = OrderedDict()
        self._torch_cache = OrderedDict()
        self._manifest_rows = OrderedDict()
        self._identities = {}
        self._scene_rows = OrderedDict()
        self._scene_bytes = 0

    def close(self):
        """Release mapped banks and Parquet handles. Returned rows are independent copies."""
        for key, value in self._cache.items():
            if key[0] == "manifest_footer":
                value[0].close()
        self._cache.clear()
        self._json_cache.clear()
        self._torch_cache.clear()
        self._manifest_rows.clear()
        self._scene_rows.clear()
        self._scene_bytes = 0
        self._identities.clear()

    def _pin(self, path):
        """A cached view must never be relabelled with a changed file's identity."""
        key = str(path)
        current = _identity(path, live=True)
        if key in self._identities:
            _require(current == self._identities[key], "Bank artifact changed during reader lifetime: " + key)
        else:
            self._identities[key] = current
        # Mount identifiers can change between sessions. Check them within
        # this session but bind exports to the selected numerical values.
        return {k: v for k, v in current.items() if k not in ("device", "inode")}

    def _json(self, path):
        path = Path(path)
        self._pin(path)
        key = ("json", str(path))
        if key not in self._json_cache:
            _remember(self._json_cache, key, json.loads(path.read_text()), 16)
        self._json_cache.move_to_end(key)
        return self._json_cache[key]

    def _npy(self, path):
        self._pin(path)
        key = ("npy", str(path))
        if key not in self._cache:
            self._cache[key] = np.load(path, mmap_mode="r", allow_pickle=False)
        return self._cache[key]

    def _torch(self, path):
        self._pin(path)
        key = ("torch", str(path))
        if key not in self._torch_cache:
            import torch
            blob = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            _remember(self._torch_cache, key, blob, 2)
        self._torch_cache.move_to_end(key)
        return self._torch_cache[key]

    def _shape(self):
        item = self._json(self.config["scene_shape"])
        n, d = item["shape"]
        _require(item.get("complete") is True and item["dtype"] == "float16"
                 and n > 0 and d == self.config["scene_dim"], "Invalid dense scene shape contract")
        return int(n), int(d)

    def _scene_identity(self, row, embedding_file, row_in_file, sample_key, image_type, image_uid):
        """Bind the requested image to this scene bank's own attested manifest.

        Only six identity columns from the containing row group are traversed,
        in bounded batches. A same-sized manifest from another variant is not
        accepted merely because its global row is in range.
        """
        import pyarrow.parquet as pq
        path = Path(self.config["scene_manifest"])
        manifest_identity = self._pin(path)
        alignment = self._json(self.config["scene_alignment"])
        n, _ = self._shape()
        _require(alignment.get("schema") == "v2_alignment_attestation/v1"
                 and alignment.get("variant") == self.config["scene_variant"]
                 and alignment.get("n_rows") == n
                 and alignment.get("manifest_size") == manifest_identity["bytes"]
                 and alignment.get("manifest_mtime_ns") == manifest_identity["mtime_ns"],
                 "Scene manifest differs from its native-variant alignment attestation")
        cache_key = ("manifest_row", str(path), row)
        if cache_key not in self._manifest_rows:
            footer_key = ("manifest_footer", str(path))
            if footer_key not in self._cache:
                parquet = pq.ParquetFile(path)
                columns = ("global_index", "image_uid", "sample_key", "image_type",
                           "embedding_file", "row_index_in_file")
                _require(parquet.metadata.num_rows == n and set(columns).issubset(parquet.schema.names),
                         "Scene manifest count or identity columns differ")
                ends = np.cumsum([parquet.metadata.row_group(i).num_rows
                                  for i in range(parquet.metadata.num_row_groups)]).tolist()
                self._cache[footer_key] = (parquet, columns, ends)
            parquet, columns, ends = self._cache[footer_key]
            group = bisect.bisect_right(ends, row)
            start = 0 if group == 0 else ends[group - 1]
            _require(ends[group] - start <= self.config["max_manifest_group_rows"],
                     "Scene manifest row group exceeds bounded identity-read limit")
            position = row - start
            consumed = 0
            record = None
            for batch in parquet.iter_batches(batch_size=int(self.config["manifest_batch_rows"]),
                                               row_groups=[group], columns=list(columns), use_threads=False):
                if consumed <= position < consumed + batch.num_rows:
                    record = batch.slice(position - consumed, 1).to_pylist()[0]
                    break
                consumed += batch.num_rows
            _require(record is not None, "Scene manifest row missing")
            if record["global_index"] != row:
                raise _ManifestMismatch("Scene manifest global_index is not its attested positional row")
            self._pin(path)
            _remember(self._manifest_rows, cache_key, record, _MAX_MANIFEST_ROWS)
        self._manifest_rows.move_to_end(cache_key)
        record = self._manifest_rows[cache_key]
        checks = dict(global_index=int(record["global_index"]) == row,
                      embedding_file=record["embedding_file"] == embedding_file,
                      row_index_in_file=int(record["row_index_in_file"]) == row_in_file)
        for name, expected in (("sample_key", sample_key), ("image_type", image_type), ("image_uid", image_uid)):
            if expected is not None:
                checks[name] = str(record[name]) == str(expected)
        if not all(checks.values()):
            raise _ManifestMismatch("Requested scene identity disagrees with native manifest: "
                                    + ", ".join(name for name, matched in checks.items() if not matched))
        return dict(manifest=manifest_identity, alignment=_identity(self.config["scene_alignment"]),
                    variant=self.config["scene_variant"], checks=checks, canonical_image_uid=record["image_uid"],
                    sample_key=record["sample_key"], image_type=record["image_type"],
                    embedding_file=record["embedding_file"], row_index_in_file=int(record["row_index_in_file"]),
                    method="Exact six-column native-manifest row; bounded Parquet batches; attested row order")

    def _flat(self):
        base = Path(self.config["region_flat_dir"])
        layout = self._json(base / "layout.json")
        done = self._json(base / "complete.json")
        _require(done.get("complete") is True, "Regional flat archive is incomplete")
        _require(hashlib.sha256((base / "layout.json").read_bytes()).hexdigest()
                 == done["layout_sha256"], "Regional flat layout fingerprint differs")
        n, _ = self._shape()
        _require(layout["rows"] == n and layout["tokens"] == n * self.config["region_cells"]
                 and layout["index_dtype"] == "uint16"
                 and layout["value_dtype"] == "float16_bits_uint16"
                 and layout["pointer_dtype"] == "int64", "Regional flat archive contract differs")
        for name in ("rows", "tokens", "nnz"):
            _require(done[name] == layout[name], "Regional completion/layout counts differ")
        return base, layout

    def _part(self, row, embedding_file, row_in_file):
        base, layout = self._flat()
        parts = layout["parts"]
        starts = [p["row_start"] for p in parts]
        pos = bisect.bisect_right(starts, row) - 1
        _require(pos >= 0, "Native row precedes regional archive")
        part = parts[pos]
        stem = embedding_file[:-3]
        _require(part["row_start"] <= row < part["row_end"] and part["stem"] == stem
                 and row - part["row_start"] == row_in_file,
                 "Native global row and shard-local row disagree")
        return base, layout, part

    def _scene_dense(self, row):
        shape = self._shape()
        path = Path(self.config["scene_embeddings"])
        self._pin(path)
        _require(path.stat().st_size == int(np.prod(shape)) * 2, "Dense scene byte count differs")
        key = ("scene_mmap", str(path))
        if key not in self._cache:
            self._cache[key] = np.memmap(path, mode="r", dtype=np.float16, shape=shape)
        vector = _readonly(self._cache[key][row])
        _require(np.isfinite(vector).all(), "Dense scene contains non-finite values")
        return dict(status="available", arrays=dict(embedding=vector),
                    geometry=dict(level="image", dimensions=shape[1], normalization="L2 then float16"),
                    provenance=dict(artifact=_identity(path), global_index=row,
                                    family="DINOv3-7B native CLS", zero_vector=not bool(np.any(vector))))

    def _region_dense(self, row, embedding_file, row_in_file):
        _, _, part = self._part(row, embedding_file, row_in_file)
        index = self._json(self.config["patch_index"])
        stem = part["stem"]
        _require(stem in index, "Regional dense shard absent from index")
        base = Path(index[stem])
        path = base / (stem + ".vitl.patch8x8_1024.pt")
        rec = self._json(base / (stem + ".vitl.rows.json"))
        data = self._torch(path)
        cells, dim = self.config["region_cells"], self.config["region_dim"]
        n = part["row_end"] - part["row_start"]
        _require(data["contract"] == rec["contract"] == "vitl-patch8x8-int8-maxabs-v1"
                 and tuple(data["q"].shape) == (n, cells, dim)
                 and tuple(data["scale"].shape) == (n, cells)
                 and rec["rows"] == n and len(data["sample_keys"]) == n
                 and len(data["image_type"]) == n, "Regional dense shard geometry/identity differs")
        q = _readonly(data["q"][row_in_file].numpy())
        scale = _readonly(data["scale"][row_in_file].numpy())
        _require(q.dtype == np.int8 and scale.dtype == np.float16 and np.isfinite(scale).all()
                 and np.all(scale >= 0), "Invalid regional quantization arrays")
        if row_in_file in rec.get("missing_rows", []):
            return dict(status="missing_input", arrays={}, geometry=self._region_geometry(),
                        provenance=dict(artifact=_identity(path), global_index=row,
                                        reason="Original extraction recorded this input as missing"))
        tokens = _readonly(q.astype(np.float32) * scale.astype(np.float32)[:, None])
        return dict(status="available", arrays=dict(q=q, scale=scale, tokens=tokens),
                    geometry=self._region_geometry(), provenance=dict(artifact=_identity(path),
                    global_index=row, embedding_file=embedding_file, row_index_in_file=row_in_file,
                    sample_key=str(data["sample_keys"][row_in_file]),
                    image_type=str(data["image_type"][row_in_file]),
                    compound_uid=str(data["sample_keys"][row_in_file]) + "::" + str(data["image_type"][row_in_file]),
                    model_shas=rec.get("model_shas", {}), extraction_precision=rec.get("precision")))

    def _region_geometry(self):
        return dict(level="image_cell", cells=self.config["region_cells"],
                    dimensions=self.config["region_dim"], lattice=[8, 8], order="row-major",
                    crop="Canonical 518x518 center-square photograph crop",
                    backbone_input=[528, 528], native_grid=[33, 33],
                    pooling="Fractional area overlap from 33x33 to 8x8",
                    quantization="Per-cell int8 max-absolute value; float16 scale",
                    interpretation="Coordinates describe the retained original model crop, not an uncropped panorama")

    def _region_sparse(self, row, embedding_file, row_in_file):
        base, layout, part = self._part(row, embedding_file, row_in_file)
        cells, m = self.config["region_cells"], self.config["dictionary_size"]
        ptr = self._npy(base / "indptr.npy")
        norms = self._npy(base / "token_l2.npy")
        _require(ptr.shape == (layout["tokens"] + 1,) and ptr.dtype == np.int64
                 and norms.shape == (layout["tokens"],) and norms.dtype == np.float32,
                 "Regional sparse pointer/norm shape differs")
        selected = np.asarray(ptr[row * cells:(row + 1) * cells + 1])
        lo, hi = int(selected[0]), int(selected[-1])
        _require(0 <= lo <= hi <= layout["nnz"] and np.all(np.diff(selected) >= 0),
                 "Invalid regional sparse pointers")
        values = {}
        for name in ("indices_uint16.mmap", "values_uint16.mmap"):
            path = base / name
            self._pin(path)
            _require(path.stat().st_size >= layout["nnz"] * 2, "Regional flat member is truncated")
            key = ("flat", str(path))
            if key not in self._cache:
                self._cache[key] = np.memmap(path, mode="r", dtype=np.uint16, shape=(layout["nnz"],))
            values[name] = self._cache[key][lo:hi]
        ids = _readonly(values["indices_uint16.mmap"])
        act = _readonly(values["values_uint16.mmap"].view(np.float16))
        _require((not len(ids) or int(ids.max()) < m) and np.isfinite(act).all() and np.all(act >= 0),
                 "Invalid regional SAE activations")
        return dict(status="available", arrays=dict(indptr=_readonly(selected - lo), indices=ids,
                    values=act, token_l2=_readonly(norms[row*cells:(row+1)*cells])),
                    geometry=dict(shape=[cells, m], order="row-major cells", normalization="Raw stored SAE activation"),
                    provenance=dict(layout=_identity(base / "layout.json"), global_index=row,
                    dictionary=_identity(self.config["region_dictionary"]),
                    config="lattice8_vitl_m32768_k64_s0_conv", selector="Frozen BatchTopK threshold; variable nnz",
                    token_range=[row*cells, (row+1)*cells], value_precision="float16, transported losslessly as uint16 bits"))

    def prefetch_scene_rows(self, global_indices, max_stream_bytes=None):
        """Return selected scene CSR rows; never retain the full archive arrays.

        The budget is total *uncompressed prefixes traversed*, not retained RAM.
        Late rows may require gigabytes of sequential I/O and explicit admission.
        """
        selected = set()
        for index in global_indices:
            _require(isinstance(index, (int, np.integer)) and not isinstance(index, (bool, np.bool_))
                     and index >= 0, "Scene indices must be nonnegative integers")
            selected.add(int(index))
            _require(len(selected) <= _MAX_SCENE_ROWS, "At most 4096 selected sparse scene rows per prefetch")
        rows = sorted(selected)
        n, _ = self._shape()
        _require(all(0 <= r < n for r in rows), "Scene sparse row outside native manifest")
        if not rows:
            return dict(status="available", requested_rows=0, decoded_prefix_bytes=0)
        budget = int(self.config["max_scene_stream_bytes"] if max_stream_bytes is None else max_stream_bytes)
        _require(budget > 0, "Scene streaming budget must be positive")
        path = Path(self.config["scene_codes"])
        before = self._pin(path)
        with zipfile.ZipFile(path) as archive:
            headers = {name: _zip_header(archive, name + ".npy") for name in ("indptr", "indices", "data")}
            _require(headers["indptr"][0] == (n + 1,) and headers["indptr"][1] == np.int32
                     and headers["indices"][1] == np.int32 and headers["data"][1] == np.float32
                     and headers["indices"][0] == headers["data"][0], "Scene CSR header contract differs")
            shape_header = _zip_header(archive, "shape.npy")
            format_header = _zip_header(archive, "format.npy")
            _require(shape_header[0] == (2,) and shape_header[1] == np.int64
                     and format_header[0] == () and format_header[1] == np.dtype("S3"),
                     "Scene CSR shape/format metadata differs")
            with archive.open("shape.npy") as handle:
                shape = np.lib.format.read_array(handle, allow_pickle=False)
            with archive.open("format.npy") as handle:
                fmt = np.lib.format.read_array(handle, allow_pickle=False)
            _require(shape.tolist() == [n, self.config["dictionary_size"]], "Scene CSR matrix shape differs")
            _require(fmt.item() == b"csr", "Expected CSR, not CSC, sparse scene storage")
            preflight_cost = sum(h[2] for h in headers.values()) + shape_header[2] + format_header[2]
            preflight_cost += archive.getinfo("shape.npy").file_size + archive.getinfo("format.npy").file_size
            pointer_cost = preflight_cost + headers["indptr"][2] + (rows[-1] + 2) * 4
            if pointer_cost > budget:
                raise AccessBudgetExceeded(f"Scene pointer prefix needs {pointer_cost} decoded bytes; budget {budget}")
            pointers = _stream_ranges(archive, "indptr.npy", [(r, r+2) for r in rows], headers["indptr"])
            bounds = {}
            for row in rows:
                lo, hi = map(int, _range_value(pointers, row, row+2, np.int32))
                _require(0 <= lo <= hi <= headers["data"][0][0], "Invalid scene CSR pointers")
                bounds[row] = (lo, hi)
            end = max(hi for lo, hi in bounds.values())
            # Each selected CSR row also owns its two-element indptr.
            retained_bytes = sum(hi - lo for lo, hi in bounds.values()) * 8 + len(rows) * 2 * np.dtype(int).itemsize
            _require(retained_bytes <= self.config["max_scene_retained_bytes"],
                     "Requested sparse scene sample exceeds retained-memory bound")
            cost = pointer_cost + sum(headers[k][2] + end * 4 for k in ("indices", "data"))
            if cost > budget:
                raise AccessBudgetExceeded(f"Scene CSR prefixes need {cost} decoded bytes; budget {budget}")
            chunks = {k: _stream_ranges(archive, k + ".npy", bounds.values(), headers[k]) for k in ("indices", "data")}
        _require(self._pin(path) == before, "Scene sparse archive changed during read")
        pending = {}
        for row, (lo, hi) in bounds.items():
            ids = _readonly(_range_value(chunks["indices"], lo, hi, np.int32))
            values = _readonly(_range_value(chunks["data"], lo, hi, np.float32))
            _require((not len(ids) or (ids.min() >= 0 and ids.max() < self.config["dictionary_size"]))
                     and np.isfinite(values).all() and np.all(values >= 0), "Invalid scene SAE activations")
            pending[row] = dict(status="available", arrays=dict(indptr=_readonly([0, len(ids)]),
                indices=ids, values=values), geometry=dict(shape=[1, self.config["dictionary_size"]], level="image"),
                provenance=dict(artifact=before, global_index=row, tag="native4096conv", seed=0,
                    dictionary=_identity(self.config["scene_checkpoint"]),
                    selector="Frozen BatchTopK threshold; variable nnz", value_precision="float32"))
        # Commit only after validation. Evict older rows, never the new batch.
        for row in pending:
            previous = self._scene_rows.pop(row, None)
            if previous is not None:
                self._scene_bytes -= sum(a.nbytes for a in previous["arrays"].values())
        while (len(self._scene_rows) + len(pending) > _MAX_SCENE_ROWS
               or self._scene_bytes + retained_bytes > self.config["max_scene_retained_bytes"]):
            _, previous = self._scene_rows.popitem(last=False)
            self._scene_bytes -= sum(a.nbytes for a in previous["arrays"].values())
        self._scene_rows.update(pending)
        self._scene_bytes += retained_bytes
        return dict(status="available", requested_rows=len(rows), decoded_prefix_bytes=cost)

    def _scene_sparse(self, row):
        self._pin(self.config["scene_codes"])
        if row not in self._scene_rows:
            self.prefetch_scene_rows([row])
        self._scene_rows.move_to_end(row)
        saved = self._scene_rows[row]
        return dict(saved, arrays=dict(saved["arrays"]), provenance=dict(saved["provenance"]))

    def read_image(self, global_index: int, embedding_file: str, row_index_in_file: int,
                   *, sample_key=None, image_type=None, image_uid=None):
        _require(isinstance(global_index, (int, np.integer)) and not isinstance(global_index, bool)
                 and isinstance(row_index_in_file, (int, np.integer)) and row_index_in_file >= 0,
                 "Native row indices must be nonnegative integers")
        _require(isinstance(embedding_file, str) and Path(embedding_file).name == embedding_file
                 and embedding_file.endswith(".pt"), "Expected a native embedding shard basename")
        n, _ = self._shape()
        _require(0 <= global_index < n, "Native global row outside manifest")
        result = {}
        scene_binding, scene_failure = None, None
        identity_mismatch = False
        try:
            scene_binding = self._scene_identity(int(global_index), embedding_file, int(row_index_in_file),
                                                sample_key, image_type, image_uid)
        except (BankContractError, FileNotFoundError) as error:
            identity_mismatch = isinstance(error, _ManifestMismatch)
            scene_failure = dict(status="invalid" if isinstance(error, BankContractError) else "missing",
                                 arrays={}, geometry={}, provenance=dict(reason=str(error),
                                 identity_check="Failed before scene bank value access"))
        readers = dict(scene_dense=lambda: self._scene_dense(int(global_index)),
                       region_dense=lambda: self._region_dense(int(global_index), embedding_file, int(row_index_in_file)),
                       scene_sparse=lambda: self._scene_sparse(int(global_index)),
                       region_sparse=lambda: self._region_sparse(int(global_index), embedding_file, int(row_index_in_file)))
        for name, reader in readers.items():
            if identity_mismatch or (name.startswith("scene_") and scene_failure is not None):
                result[name] = dict(scene_failure, provenance=dict(scene_failure["provenance"]))
                continue
            try:
                result[name] = reader()
                if name.startswith("scene_"):
                    result[name]["provenance"]["native_identity"] = scene_binding
            except AccessBudgetExceeded as error:
                result[name] = dict(status="access_budget_exceeded", arrays={}, geometry={}, provenance=dict(reason=str(error)))
            except FileNotFoundError as error:
                result[name] = dict(status="missing", arrays={}, geometry={}, provenance=dict(reason=str(error)))
            except BankContractError as error:
                result[name] = dict(status="invalid", arrays={}, geometry={}, provenance=dict(reason=str(error)))
        dense = result["region_dense"]
        expected = dict(sample_key=sample_key, image_type=image_type)
        if dense["status"] == "available":
            checked = {k: str(v) == dense["provenance"][k] for k, v in expected.items() if v is not None}
            if checked and not all(checked.values()):
                reason = "Regional shard sample_key/image_type disagrees with canonical manifest"
                for name in ("region_dense", "region_sparse"):
                    result[name] = dict(status="invalid", arrays={}, geometry={}, provenance=dict(reason=reason))
            else:
                for name in ("region_dense", "region_sparse"):
                    result[name]["provenance"]["manifest_compound_identity_checked"] = (
                        scene_binding is not None and len(checked) == 2)
        if scene_binding is None:
            image_uid = None
        for record in result.values():
            record["provenance"]["canonical_image_uid"] = image_uid
            record["provenance"]["canonical_uid_binding"] = (
                "Caller verified native manifest identity; this bank stores positional rows"
                if image_uid is not None else "Not supplied; caller must verify native manifest identity")
        if scene_binding is not None:
            for name in ("scene_dense", "scene_sparse"):
                result[name]["provenance"]["canonical_image_uid"] = scene_binding["canonical_image_uid"]
                result[name]["provenance"]["canonical_uid_binding"] = "Verified against this scene bank's own attested native manifest"
        return result

    def decoder_rows(self, kind, atom_ids):
        """Selected matching decoder rows and centering bias, at most 1024 rows.

        Reconstruction is ``activations @ W_dec + b_dec`` in the normalized
        embedding space. Selected rows alone are not a complete reconstruction.
        """
        _require(kind in ("scene", "region"), "Decoder kind must be scene or region")
        ids = np.asarray(atom_ids)
        if ids.ndim == 1 and not len(ids):
            ids = ids.astype(np.int64)
        _require(ids.ndim == 1 and ids.dtype.kind in "iu" and len(ids) <= self.config["max_decoder_rows"]
                 and (not len(ids) or (ids.min() >= 0 and ids.max() < self.config["dictionary_size"])),
                 "Decoder atom IDs outside the dictionary or request bound")
        ids = ids.astype(np.int64)
        key = "scene_checkpoint" if kind == "scene" else "region_dictionary"
        path = self.config[key]
        blob = self._torch(path)
        params = blob["params"] if kind == "scene" else blob
        dim = self.config["scene_dim" if kind == "scene" else "region_dim"]
        _require(tuple(params["W_dec"].shape) == (self.config["dictionary_size"], dim)
                 and tuple(params["b_dec"].shape) == (dim,), "Decoder dimensions do not match codes")
        weights = _readonly(params["W_dec"][ids].numpy())
        bias = _readonly(params["b_dec"].numpy())
        _require(np.isfinite(weights).all() and np.isfinite(bias).all(), "Decoder contains non-finite values")
        reference = self._npy(self.config[kind + "_decoder_atoms"])
        _require(reference.shape == tuple(params["W_dec"].shape)
                 and np.array_equal(reference[ids], weights.astype(reference.dtype)),
                 "Checkpoint and published decoder rows differ")
        return dict(status="available", arrays=dict(atom_ids=_readonly(ids), W_dec=weights, b_dec=bias),
                    geometry=dict(kind=kind, dictionary_size=self.config["dictionary_size"], dimensions=dim),
                    provenance=dict(artifact=_identity(path), requested_rows=len(ids),
                        returned_array_bytes=int(weights.nbytes + bias.nbytes + ids.nbytes),
                        reconstruction="activation @ W_dec + b_dec; input embeddings were L2-normalized",
                        verification="Shapes and selected decoder values checked; no full artifact hash scan"))
