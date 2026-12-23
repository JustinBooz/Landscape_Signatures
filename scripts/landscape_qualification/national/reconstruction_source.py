"""Admitted exact-range regional C1 input, qualified with generated fixtures only.

This module grants no access itself. Its immutable admission must name the exact
contract, program/dependency identities, purpose decisions, ranges, parameters
and budgets. It does not select populations, interpret primary masks as presence,
encode observations, run the synthetic-only runner, or write source/output files.
The two passes retain fingerprints, never a national feature bank. Guards are
checked between bounded operations, not hard OS memory/time enforcement.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import resource
import stat
import struct
import sys
import time
import zipfile

import numpy as np

from . import reconstruction as K
from . import reconstruction_runner as R

VERSION = "c1_regional_exact_range_source_v2"
PURPOSES = ("capture_track_test", "geographic_challenge", "source_transfer", "language", "local_extensions")
CONTRACT = "vitl-patch8x8-int8-maxabs-v1"


def require(ok, message):
    if not ok:
        raise K.ReconstructionContractError(message)


def integer(x, label, low=0, high=(1 << 63) - 1):
    require(type(x) is int and low <= x <= high, "Invalid integer " + label)
    return x


def digest_text(value):
    return hashlib.sha256(K.canonical(value).encode()).hexdigest()


def hex_digest(x):
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def _identity(path, fd=None):
    path = Path(path)
    s = path.stat() if fd is None else os.fstat(fd)
    require(stat.S_ISREG(s.st_mode), "Source must be a regular file")
    return dict(path=str(path), resolved=str(path.resolve(strict=True)), bytes=s.st_size,
                device=s.st_dev, inode=s.st_ino, mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)


def source_code_binding():
    """Small source files only; never use these hashes as data qualification."""
    return {str(Path(p).resolve()): hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in (__file__, K.__file__, R.__file__)}


def runtime_binding():
    import scipy
    import torch
    return dict(python=sys.version,byteorder=sys.byteorder,numpy=np.__version__,scipy=scipy.__version__,
                torch=torch.__version__,torch_cpu_threads=torch.get_num_threads(),
                torch_interop_threads=torch.get_num_interop_threads(),device='cpu')


@dataclass(frozen=True)
class Limits:
    max_images: int
    max_files: int
    max_contract_bytes: int
    max_header_bytes: int
    max_json_bytes: int
    max_zip_members: int
    max_mapped_file_bytes: int
    max_hash_bytes: int
    max_range_bytes: int
    max_logical_bytes: int
    max_nnz_per_cell: int
    max_nnz_per_image: int
    max_dictionary_bytes: int
    max_output_bytes: int
    max_rss_bytes: int
    max_seconds: float

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name == "max_seconds":
                require(type(value) in (float, int) and math.isfinite(value) and value > 0,
                        "Invalid duration budget")
            else:
                require(type(value) is int and value > 0, "Invalid budget " + name)


class _Pinned:
    def __init__(self, owner, key, record):
        self.owner, self.key, self.record, self.fd = owner, key, record, None
        path = Path(record["identity"]["path"])
        require(path.is_absolute(), "Source paths must be absolute")
        require(_identity(path) == record["identity"], "Source identity differs before open: " + key)
        require(R._surface(path.parent) == record["surface"], "Source mount/directory differs: " + key)
        fd = os.open(record["identity"]["resolved"], os.O_RDONLY | os.O_NOFOLLOW)
        self.fd = fd
        try:
            self.check()
            if record["verification"] == "fresh_full_sha256":
                remaining = owner._limits.max_hash_bytes - owner._counters["hash_bytes"]
                require(record["identity"]["bytes"] <= remaining, "Whole-source hash budget exceeded")
                h = hashlib.sha256()
                for off in range(0, record["identity"]["bytes"], 1 << 20):
                    owner.guard()
                    block = os.pread(fd, min(1 << 20, record["identity"]["bytes"] - off), off)
                    require(block, "Truncated source during hash")
                    h.update(block); owner._counters["hash_bytes"] += len(block)
                require(h.hexdigest() == record["sha256"], "Source content hash differs: " + key)
                self.check()
        except BaseException:
            self.close(); raise

    def close(self):
        if self.fd is not None:
            os.close(self.fd); self.fd = None

    def check(self):
        require(self.fd is not None, "Closed source handle")
        p = Path(self.record["identity"]["path"])
        require(_identity(p) == self.record["identity"] == _identity(p, self.fd),
                "Source replaced or changed: " + self.key)
        require(R._surface(p.parent) == self.record["surface"], "Source mount/directory replaced")

    def read(self, offset, size, kind, ordinal=None, cells=None):
        integer(offset, "byte offset"); integer(size, "byte count")
        require(offset + size <= self.record["identity"]["bytes"], "Range exceeds original source length")
        require(size <= self.owner._limits.max_range_bytes, "Single range exceeds configured budget")
        self.owner.guard(); self.check()
        self.owner.charge(size, kind)
        value = os.pread(self.fd, size, offset)
        require(len(value) == size, "Truncated source range")
        self.check()
        self.owner._events.append(dict(file=self.key, offset=offset, bytes=size, kind=kind,
                                      ordinal=ordinal, cells=cells))
        self.owner._output_guard()
        return value


class RegionalSource:
    """Finite approved regional image/cell source. No implicit scientific defaults.

    `fingerprint()` must complete before `manifest()` or `read()`; it creates only
    bounded input digests. `read()` repeats original ranges and checks the digest.
    Full-image and approved-cell population contracts have different dispositions.
    The latter counts only its explicitly named original cells, not an image census.
    Returned metadata is copied; callers cannot mutate the frozen admission.
    """
    def __init__(self, contract, admission, limits: Limits):
        self._limits = limits
        self._started = time.monotonic()
        self._cpu_started = time.process_time()
        self._io_started = R._io()
        self._counters = dict(hash_bytes=0, logical_bytes=0, metadata_bytes=0, numerical_bytes=0,
                             fingerprint_images=0, compute_images=0, decoder_loads=0,
                             torch_metadata_loads=0, torch_mapped_bytes=0)
        self._events, self._files, self._npys, self._decoders = [], {}, {}, {}
        self._dense = None
        self._entries = None
        self._fingerprint_bytes = 0
        self._failed, self._closed = False, False
        text, permit = K.canonical(contract), K.canonical(admission)
        require(len(text.encode()) + len(permit.encode()) <= limits.max_contract_bytes, "Admission/contract too large")
        self._contract = json.loads(text); self._admission = json.loads(permit)
        self._contract_sha = hashlib.sha256(text.encode()).hexdigest()
        self._validate()  # Nothing in the source manifest has been opened yet.
        try:
            for key, record in self._contract["files"].items():
                self._files[key] = _Pinned(self, key, record)
            self._load_metadata()
        except BaseException:
            self.close(); raise

    def __enter__(self): return self
    def __exit__(self, *_): self.close()

    def close(self):
        self._dense = None
        for f in self._files.values(): f.close()
        self._closed = True

    def _validate(self):
        c, a = self._contract, self._admission
        require(a.get("approved") is True and a.get("schema") == VERSION + "/admission", "Explicit admission required")
        require(a.get("scope") in ("generated_fixture_only", "approved_existing_region_engineering"), "Unknown admission scope")
        require(a.get("purpose") == "C1_stored_code_reconstruction" and a.get("contract_sha256") == self._contract_sha,
                "Admission purpose/contract differs")
        require(a.get("code_binding") == source_code_binding() and a.get("limits") == asdict(self._limits),
                "Admission source/budget differs")
        require(a.get("runtime_binding") == runtime_binding(), "Admission runtime differs")
        require(isinstance(a.get("reviewer"), str) and a["reviewer"].strip(), "Explicit reviewer required")
        require(c.get("schema") == VERSION + "/contract" and c.get("family") == "region", "Only regional source contract supported")
        for name in ("population_contract", "support_policy", "c0_generation", "dense_generation", "sparse_generation",
                     "decoder_generation", "mask_generation", "key_schema", "availability_policy"):
            require(isinstance(c.get(name), str) and c[name].strip(), "Explicit policy required: " + name)
        require(c["availability_policy"] == "complete_dense_missing_ledger_and_existing_flat_bank",
                "Unsupported availability definition")
        require(c.get("cell_population") in ("complete_original_image", "approved_original_cells"), "Explicit cell population required")
        require(c.get("lattice_cells") == 64 and type(c.get("lattice_cells")) is int, "Original 8x8 lattice required")
        self._dimension = integer(c.get("dimension"), "dimension", 1, 4096)
        self._dictionary_size = integer(c.get("dictionary_size"), "dictionary size", 1, 32768)
        if a["scope"] == "approved_existing_region_engineering":
            require(self._dimension == 1024 and self._dictionary_size == 32768, "Production regional geometry differs")
        files = c.get("files")
        require(isinstance(files, dict) and 0 < len(files) <= self._limits.max_files, "Finite file inventory required")
        required = {"layout", "complete", "indptr", "indices", "values", "primary", "invalid", "parameters"}
        require(required <= set(files), "Missing required regional input")
        require(len({v["identity"]["resolved"] for v in files.values()}) == len(files), "Aliased file identities")
        for key, f in files.items():
            require(f.get("verification") in ("fresh_full_sha256", "prior_verified_unchanged_identity"), "Unqualified file integrity mode")
            require(hex_digest(f.get("sha256")) and isinstance(f.get("identity"), dict) and isinstance(f.get("surface"), dict), "Missing file identity")
            integer(f["identity"]["bytes"], "file length", 1)
            if f["verification"] == "prior_verified_unchanged_identity":
                require(hex_digest(f.get("prior_certificate_sha256")) and
                        f["prior_certificate_sha256"] in a.get("reviewed_prior_certificates", []),
                        "Prior integrity requires explicitly reviewed immutable certificate")
        # Prior certificate bindings are reviewer assertions; no fresh full-file verification is claimed for them.
        require(files["layout"]["verification"] == files["complete"]["verification"] == "fresh_full_sha256", "Layout receipts require current hashes")
        accounts = c.get("accounts")
        require(isinstance(accounts, dict) and len(accounts) == 2, "Two explicit weighting accounts required")
        self._accounts = {n: K.AccountBinding(**v) for n, v in accounts.items()}
        require(len({b.weight_policy for b in self._accounts.values()}) == 2, "Distinct explicit weight policies required")
        for binding in self._accounts.values():
            require(binding.family == "region" and binding.population_contract == c["population_contract"]
                    and all(getattr(binding, n) == c[n] for n in ("dense_generation", "sparse_generation", "decoder_generation", "mask_generation", "key_schema")),
                    "Account/source generation differs")
        keys = c.get("key_names")
        require(isinstance(keys, list) and keys and len(set(keys)) == len(keys)
                and all(isinstance(k, str) and k for k in keys), "Fixed group-key schema required")
        roster = c.get("images")
        require(isinstance(roster, list) and 0 < len(roster) <= self._limits.max_images, "Finite admitted image roster required")
        require(len({r["image_uid"] for r in roster}) == len(roster) and
                len({r["global_index"] for r in roster}) == len(roster), "Duplicate roster image identity")
        seen_files = set(required)
        for ordinal, r in enumerate(roster):
            require(integer(r["ordinal"], "ordinal") == ordinal, "Manifest order differs")
            for field in ("global_index", "row_index_in_file", "canonical_global_index", "capture_id", "group_id"):
                integer(r[field], field)
            integer(r["compact_array_row"], "compact city row")  # Deliberately never used for dense/CSR access.
            require(r.get("identity_namespace") == "national_native_global_index", "Native namespace required")
            require(r.get("row_role") in ("canonical", "duplicate_export"), "Unknown canonical role")
            require((r["row_role"] != "canonical") or r["canonical_global_index"] == r["global_index"], "Canonical reference differs")
            for field in ("image_uid", "sample_key", "image_type", "embedding_file", "source"):
                require(isinstance(r[field], str) and r[field], "Missing image identity " + field)
            require(Path(r["embedding_file"]).name == r["embedding_file"] and r["embedding_file"].endswith('.pt'), "Unsafe shard identity")
            cells = r.get("cells")
            require(isinstance(cells, list) and cells and all(type(x) is int and 0 <= x < 64 for x in cells)
                    and cells == sorted(set(cells)), "Approved cells must be strict sorted unique integers")
            require(c["cell_population"] != "complete_original_image" or cells == list(range(64)), "Complete-image account requires all cells")
            for field in ("retained_bits", "expected_primary_bits", "expected_invalid_bits"):
                integer(r[field], field, 0, (1 << 64)-1)
            requested = sum(1 << x for x in cells)
            require(r["retained_bits"] & ~requested == 0, "Analysis support outside approved cell population")
            require(set(r.get("keys", {})) == set(keys) and all(isinstance(v, str) and v for v in r['keys'].values()), "Image group keys differ")
            require(set(r.get("weights", {})) == set(self._accounts), "Explicit account masses required")
            for values in r["weights"].values():
                require(isinstance(values, list) and len(values) == len(cells) and
                        all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values), "Invalid FP64 population masses")
            purposes = r.get("purpose_decisions", {})
            require(set(purposes) == set(PURPOSES), "Every purpose requires a decision")
            for decision in purposes.values():
                require(decision.get("decision") == "approved_for_this_engineering_read" and
                        isinstance(decision.get("membership"), str) and decision["membership"] and
                        isinstance(decision.get("reason"), str) and decision["reason"], "No implicit feature access from membership")
            for field in ("dense_file", "missing_file"):
                require(r[field] in files, "Unbound shard source")
                seen_files.add(r[field])
        require(set(files) == seen_files, "Unrequested files in source manifest")
        require(a.get("byte_traversal") == "declared_integrity_hashes_and_bounded_zip_header_windows",
                "Whole-file integrity and bounded ZIP byte windows require explicit admission")
        require(a.get("parameter_access") == {"file": "parameters", "arrays": ["W_dec", "b_dec"], "all_atoms": True},
                "Matching full decoder/bias requires explicit parameter admission")

    def guard(self):
        require(not self._closed and not self._failed, "Source closed or invalidated")
        require(time.monotonic() - self._started <= self._limits.max_seconds, "Source soft duration budget exceeded")
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= self._limits.max_rss_bytes, "Source RSS budget exceeded")

    def charge(self, size, kind):
        require(self._counters["logical_bytes"] + size <= self._limits.max_logical_bytes, "Cumulative logical range budget exceeded")
        self._counters["logical_bytes"] += size
        self._counters["metadata_bytes" if kind.startswith('metadata') else "numerical_bytes"] += size

    def _output_guard(self):
        require(len(K.canonical(self._events).encode()) + self._fingerprint_bytes + 4096 <= self._limits.max_output_bytes,
                "Combined range audit/fingerprint output budget exceeded")

    def _json(self, key):
        f = self._files[key]
        require(f.record['identity']['bytes'] <= self._limits.max_json_bytes, "JSON metadata exceeds budget")
        return json.loads(f.read(0, f.record['identity']['bytes'], 'metadata_json'))

    def _npy(self, key, dtype, shape):
        if key in self._npys: return self._npys[key]
        f = self._files[key]
        prefix = f.read(0, 10, 'metadata_npy_header')
        require(prefix[:6] == b'\x93NUMPY' and prefix[6:8] in (b'\x01\x00', b'\x02\x00'), "Unsupported NPY header")
        n = struct.unpack('<H', prefix[8:10])[0] if prefix[6] == 1 else struct.unpack('<I', f.read(8, 4, 'metadata_npy_header'))[0]
        start = 10 if prefix[6] == 1 else 12
        require(n <= self._limits.max_header_bytes, "NPY header exceeds budget")
        h = ast.literal_eval(f.read(start, n, 'metadata_npy_header').decode('latin1'))
        require(set(h) == {'descr','fortran_order','shape'} and h['fortran_order'] is False
                and isinstance(h['shape'],tuple) and all(type(x) is int and x >= 0 for x in h['shape'])
                and h['shape'] == tuple(shape) and np.dtype(h['descr']) == np.dtype(dtype), "Original NPY geometry/dtype differs")
        offset = start+n
        require(offset + math.prod(shape)*np.dtype(dtype).itemsize == f.record['identity']['bytes'], "NPY physical length differs")
        self._npys[key] = (offset, np.dtype(dtype), tuple(shape))
        return self._npys[key]

    def _array_range(self, key, start, stop, kind, ordinal=None, cells=None):
        offset, dtype, shape = self._npys[key]
        integer(start, "range start"); integer(stop, "range stop", start, shape[0])
        return np.frombuffer(self._files[key].read(offset+start*dtype.itemsize, (stop-start)*dtype.itemsize,
                                                 kind, ordinal, cells), dtype=dtype).copy()

    def _load_metadata(self):
        self._layout = self._json('layout'); complete = self._json('complete')
        require(complete.get('complete') is True and complete.get('layout_sha256') == self._contract['files']['layout']['sha256'], "Flat completion/layout differs")
        for key in ('rows','tokens','nnz'):
            integer(self._layout[key], key)
            require(complete.get(key) == self._layout[key], "Flat completion count differs")
        require(self._layout['tokens'] == self._layout['rows']*64 and
                self._layout.get('index_dtype') == 'uint16' and self._layout.get('value_dtype') == 'float16_bits_uint16'
                and self._layout.get('pointer_dtype') == 'int64', "Flat original storage contract differs")
        previous = (0,0,0); self._parts = {}
        for part in self._layout['parts']:
            for k in ('row_start','row_end','token_start','token_end','nnz_start','nnz_end'): integer(part[k], k)
            require((part['row_start'],part['token_start'],part['nnz_start']) == previous
                    and part['token_start'] == part['row_start']*64 and part['token_end'] == part['row_end']*64
                    and part['row_end'] > part['row_start'] and part['nnz_end'] >= part['nnz_start']
                    and part['stem'] not in self._parts, "Flat parts not contiguous/unique")
            previous = (part['row_end'],part['token_end'],part['nnz_end']); self._parts[part['stem']] = part
        require(previous == (self._layout['rows'],self._layout['tokens'],self._layout['nnz']), "Flat last part differs")
        for key, filename in [('indptr','indptr.npy'),('indices','indices_uint16.mmap'),('values','values_uint16.mmap')]:
            expected = self._contract['files'][key]
            product = complete.get('products',{}).get(expected['identity']['path'])
            require(product == expected['sha256'], 'Flat product hash differs from reviewed completion receipt')
        self._npy('indptr','<i8',(self._layout['tokens']+1,))
        self._npy('primary','<u8',(self._layout['rows'],)); self._npy('invalid','<u8',(self._layout['rows'],))
        for key in ('indices','values'):
            # Certified trailing padding is retained; addressable logical data never includes it.
            require(self._files[key].record['identity']['bytes'] >= 2*self._layout['nnz'], "Truncated flat payload")
        self._missing = {}
        for r in self._contract['images']:
            part = self._parts.get(r['embedding_file'][:-3]); require(part is not None, "Shard absent from flat layout")
            require(part['row_start'] <= r['global_index'] < part['row_end'] and
                    r['row_index_in_file'] == r['global_index']-part['row_start'], "Native/global/shard-local identity differs")
            stem = r['embedding_file'][:-3]
            require(Path(self._contract['files'][r['dense_file']]['identity']['path']).name == stem+'.vitl.patch8x8_1024.pt'
                    and Path(self._contract['files'][r['missing_file']]['identity']['path']).name == stem+'.vitl.rows.json',
                    'Physical dense/availability shard basename differs')
            key = r['missing_file']
            if key not in self._missing:
                rec = self._json(key); self._missing[key] = rec
                for name in ('rows','n_done','n_missing'): integer(rec[name], name)
                miss = rec.get('missing_rows')
                require(isinstance(miss,list) and all(type(x) is int and 0 <= x < rec['rows'] for x in miss)
                        and len(miss) == len(set(miss)) == rec['n_missing'] and rec['n_done']+rec['n_missing'] == rec['rows'],
                        "Dense missing-row ledger is incomplete or invalid")
                require(rec.get('contract') == CONTRACT, "Dense extraction contract differs")
            require(self._missing[key]['rows'] == part['row_end']-part['row_start'], "Dense rows receipt/shard differs")
        self._verify_csr_boundaries()

    def _verify_csr_boundaries(self):
        # Layout identity applies even where a boundary cell is not selected or
        # its dense target is missing. Check only global/admitted-part metadata;
        # do not fetch unapproved coefficients or scan the whole pointer bank.
        expected = {0: 0, self._layout['tokens']: self._layout['nnz']}
        for stem in {r['embedding_file'][:-3] for r in self._contract['images']}:
            part = self._parts[stem]
            for token_key, nnz_key in (('token_start', 'nnz_start'), ('token_end', 'nnz_end')):
                token, nnz = part[token_key], part[nnz_key]
                require(token not in expected or expected[token] == nnz, "Conflicting CSR layout boundary")
                expected[token] = nnz
        for token, nnz in sorted(expected.items()):
            pointer = int(self._array_range('indptr', token, token+1, 'metadata_csr_boundary')[0])
            require(pointer == nnz, "CSR boundary pointer differs from declared layout extent")

    @property
    def dimension(self): return self._dimension

    @property
    def accounts(self): return dict(self._accounts)

    def binding(self):
        return json.loads(K.canonical(dict(version=VERSION, scope=self._admission['scope'], family='region',
                    contract_sha256=self._contract_sha, admission_sha256=digest_text(self._admission),
                    code_binding=self._admission['code_binding'],runtime_binding=self._admission['runtime_binding'], cell_population=self._contract['cell_population'])))

    def _torch(self, key):
        """Bound ZIP directory/pickle sizes before torch's safe CPU mmap loader."""
        import torch
        f = self._files[key]; size = f.record['identity']['bytes']
        require(size <= self._limits.max_mapped_file_bytes, "Mapped source file exceeds budget")
        tail_start = max(0,size-65557); tail = f.read(tail_start,size-tail_start,'metadata_zip_footer')
        pos = tail.rfind(b'PK\x05\x06'); require(pos >= 0 and len(tail)-pos >= 22, "Missing ZIP end directory")
        sig,disk,cd_disk,n_disk,n_total,cd_size,cd_offset,comment = struct.unpack('<4s4H2LH',tail[pos:pos+22])
        require(len(tail)-pos == 22+comment and disk == cd_disk == 0 and n_disk == n_total, "Unsupported ZIP archive")
        require(n_total < 65535 and cd_size < 0xffffffff and cd_offset < 0xffffffff, "Unqualified ZIP64 large directory")
        require(cd_size <= self._limits.max_header_bytes and n_total <= self._limits.max_zip_members
                and cd_offset+cd_size <= tail_start+pos, "ZIP metadata exceeds admitted bounds")
        # Standard torch archives may carry ZIP64 end records even with small concrete EOCD values.
        with zipfile.ZipFile(f.record['identity']['resolved']) as z:
            members = z.infolist(); require(len(members) == n_total, "ZIP member count differs")
            require(len({x.filename for x in members}) == len(members) and
                    all(x.compress_type == zipfile.ZIP_STORED and not x.flag_bits & 1 for x in members), "Torch storage must be unencrypted and directly mapped")
            meta = [x for x in members if x.filename.endswith('/data.pkl')]
            require(len(meta) == 1 and meta[0].file_size <= self._limits.max_header_bytes, "Torch pickle metadata exceeds budget")
            root=meta[0].filename[:-len('data.pkl')]
            known={'data.pkl','byteorder','version','.data/serialization_id','.format_version','.storage_alignment'}
            storage=[];metadata=[]
            for item in members:
                require(item.filename.startswith(root),'Torch ZIP contains another root')
                name=item.filename[len(root):]
                if name.startswith('data/') and name[5:].isdigit():storage.append(item)
                else:
                    require(name in known,'Unqualified Torch metadata member')
                    metadata.append(item)
            meta_size=sum(item.file_size for item in metadata)
            require(meta_size <= self._limits.max_header_bytes,'Combined Torch metadata exceeds budget')
            # Charge a conservative loader allowance, not a claim of exact OS reads.
            loader_allowance=cd_size+meta_size+len(members)*(30+65535+65535)+65557
            require(self._counters['logical_bytes']+loader_allowance <= self._limits.max_logical_bytes,
                    'Torch metadata read allowance exceeds logical budget')
        f.check(); self.guard()
        # Deserialization reads only metadata; numerical storages are mmap-backed. Exact logical copies below are audited.
        blob = torch.load(f.record['identity']['resolved'], map_location='cpu', weights_only=True, mmap=True)
        self._counters['torch_metadata_loads'] += 1; self._counters['torch_mapped_bytes'] += size
        self.charge(loader_allowance,'metadata_torch_loader_allowance')
        f.check(); self.guard()
        return blob

    def _dense_shard(self, r):
        key = r['dense_file']
        if self._dense is None or self._dense[0] != key:
            self._dense = None
            self._dense = (key,self._torch(key))
        data = self._dense[1]; part = self._parts[r['embedding_file'][:-3]]; n = part['row_end']-part['row_start']
        import torch
        require(data.get('contract') == CONTRACT and data.get('row_contract') ==
                'rows positionally identical to training_data_v2_7b/'+r['embedding_file'], "Dense internal row contract differs")
        q, scale = data.get('q'), data.get('scale')
        require(isinstance(q,torch.Tensor) and isinstance(scale,torch.Tensor) and q.dtype == torch.int8 and scale.dtype == torch.float16
                and tuple(q.shape) == (n,64,self._dimension) and tuple(scale.shape) == (n,64)
                and q.is_contiguous() and scale.is_contiguous() and q.storage_offset() == scale.storage_offset() == 0,
                "Dense original dtype/shape/stride differs")
        require(isinstance(data.get('sample_keys'),list) and isinstance(data.get('image_type'),list)
                and len(data['sample_keys']) == len(data['image_type']) == n, "Dense identity metadata differs")
        l = r['row_index_in_file']
        require(data['sample_keys'][l] == r['sample_key'] and data['image_type'][l] == r['image_type'], "Dense identity differs before numerical copy")
        return q,scale

    def _read(self, ordinal):
        integer(ordinal,'requested ordinal',0,len(self._contract['images'])-1)
        self.guard(); r=self._contract['images'][ordinal]; cells=r['cells']; g=r['global_index']; l=r['row_index_in_file']
        for f in self._files.values(): f.check()
        primary=int(self._array_range('primary',g,g+1,'metadata_mask',ordinal)[0])
        invalid=int(self._array_range('invalid',g,g+1,'metadata_mask',ordinal)[0])
        require(primary == r['expected_primary_bits'] and invalid == r['expected_invalid_bits'], "C0/original mask bits differ")
        dense_q,dense_scale=self._dense_shard(r)  # Internal identity before any selected numerical array copy.
        present=np.full(len(cells), l not in self._missing[r['missing_file']]['missing_rows'],dtype=bool)
        target=np.zeros((len(cells),self._dimension),dtype=np.int8);scale=np.zeros(len(cells),dtype=np.float16)
        pointers=[0]; ids=[];values=[];part=self._parts[r['embedding_file'][:-3]]; total=0; previous_hi=part['nnz_start']
        for j,cell in enumerate(cells):
            if present[j]:
                require(self._dimension+2 <= self._limits.max_range_bytes, "Dense cell range exceeds budget")
                self.charge(self._dimension+2,'numerical_dense')
                target[j]=dense_q[l,cell].numpy();scale[j]=dense_scale[l,cell].numpy()
                self._events.append(dict(file=r['dense_file'],kind='numerical_dense_cell',ordinal=ordinal,
                                        local_row=l,cells=[cell],q_bytes=self._dimension,scale_bytes=2))
                t=g*64+cell; ptr=self._array_range('indptr',t,t+2,'metadata_csr_pointer',ordinal,[cell]);lo,hi=map(int,ptr)
                require(previous_hi <= lo <= hi <= part['nnz_end'], "CSR pointer outside original part")
                previous_hi=hi; nnz=hi-lo; require(nnz <= self._limits.max_nnz_per_cell and total+nnz <= self._limits.max_nnz_per_image,
                    "CSR memory budget exceeded; rebudget without dropping cells")
                ii=np.frombuffer(self._files['indices'].read(2*lo,2*nnz,'numerical_csr',ordinal,[cell]),dtype='<u2').copy()
                vv=np.frombuffer(self._files['values'].read(2*lo,2*nnz,'numerical_csr',ordinal,[cell]),dtype='<u2').copy().view('<f2')
                require(not len(ii) or (int(ii.max()) < self._dictionary_size and len(np.unique(ii)) == len(ii)), "Invalid/duplicate atom IDs")
                require(np.isfinite(vv).all() and (vv >= 0).all(), "Invalid original coefficients")
                ids.append(ii);values.append(vv);total+=nnz
            # Missing dense rows are explicitly absent; empty adapter placeholders do not describe original codes.
            pointers.append(total)
        require(np.isfinite(scale[present]).all() and (scale[present] >= 0).all(), "Invalid original quantization scale")
        self._output_guard()
        for f in self._files.values(): f.check()
        self.guard()
        return R.ImageInput(ordinal,r['image_uid'],target,scale,np.array(pointers,np.int64),
                            np.concatenate(ids) if ids else np.empty(0,np.uint16),
                            np.concatenate(values) if values else np.empty(0,np.float16),
                            np.array([bool(r['retained_bits'] & (1<<cell)) for cell in cells],bool),present,
                            {n:np.array(w,np.float64) for n,w in r['weights'].items()})

    def fingerprint(self):
        require(self._entries is None, "Fingerprint pass already frozen")
        entries=[]
        try:
            for ordinal,r in enumerate(self._contract['images']):
                record=self._read(ordinal); self._counters['fingerprint_images']+=1
                entries.append(R.ManifestEntry(ordinal,r['image_uid'],len(r['cells']),
                        tuple((k,r['keys'][k]) for k in self._contract['key_names']),R.input_digest(record)))
            receipt=dict(version=VERSION,source=self.binding(),entries=[asdict(x) for x in entries],manifest_sha256=R.manifest_digest(entries))
            require(len(K.canonical(receipt).encode()) <= self._limits.max_output_bytes, "Fingerprint receipt exceeds output budget")
            self._fingerprint_bytes=len(K.canonical(receipt).encode());self._output_guard()
            self._entries=tuple(entries)
            return receipt
        except BaseException:
            self._failed=True; raise

    def restore_fingerprints(self, receipt):
        """Restore a bounded fingerprint receipt, never an observation/array cache."""
        self.guard(); require(self._entries is None, "Fingerprint pass already frozen")
        text=K.canonical(receipt)
        require(len(text.encode()) <= self._limits.max_output_bytes, "Fingerprint receipt exceeds budget")
        receipt=json.loads(text)
        require(receipt.get('version') == VERSION and receipt.get('source') == self.binding(), "Fingerprint source/admission changed")
        records=receipt.get('entries'); require(isinstance(records,list) and len(records)==len(self._contract['images']), "Fingerprint image count differs")
        entries=[]
        for ordinal,(item,r) in enumerate(zip(records,self._contract['images'])):
            expected=dict(ordinal=ordinal,image_uid=r['image_uid'],slots=len(r['cells']),
                          keys=[[k,r['keys'][k]] for k in self._contract['key_names']])
            require(set(item)==set(expected)|{'input_sha256'} and all(item[k]==v for k,v in expected.items())
                    and hex_digest(item['input_sha256']), "Fingerprint roster/order differs")
            entries.append(R.ManifestEntry(ordinal,r['image_uid'],len(r['cells']),tuple(tuple(x) for x in item['keys']),item['input_sha256']))
        require(R.manifest_digest(entries)==receipt.get('manifest_sha256'), "Fingerprint manifest digest differs")
        self._fingerprint_bytes=len(text.encode());self._output_guard()
        self._entries=tuple(entries)

    def manifest(self):
        self.guard();require(self._entries is not None,"Fingerprint pass required before manifest")
        return iter(self._entries)

    def read(self, ordinal):
        self.guard();require(self._entries is not None,"Fingerprint pass required before compute reads")
        try:
            record=self._read(ordinal)
            require(R.input_digest(record) == self._entries[ordinal].input_sha256,"Original input changed between passes")
            self._counters['compute_images']+=1
            return record
        except BaseException:
            self._failed=True; raise

    def load_decoder(self, account_name):
        try:
            return self._load_decoder(account_name)
        except BaseException:
            self._failed=True; raise

    def _load_decoder(self, account_name):
        self.guard();require(account_name in self._accounts,"Unapproved decoder account")
        self._files['parameters'].check()
        if account_name in self._decoders:return self._decoders[account_name]
        data=self._torch('parameters')
        import torch
        w,b=data.get('W_dec'),data.get('b_dec')
        require(isinstance(w,torch.Tensor) and isinstance(b,torch.Tensor) and w.dtype == b.dtype == torch.float32
                and tuple(w.shape) == (self._dictionary_size,self._dimension) and tuple(b.shape) == (self._dimension,)
                and w.is_contiguous() and b.is_contiguous(),"Original decoder dtype/shape differs")
        nbytes=(w.numel()+b.numel())*4
        require(nbytes*(len(self._decoders)+1) <= self._limits.max_dictionary_bytes,"Owned decoder copies exceed budget")
        self.charge(nbytes,'numerical_decoder')
        decoder=K.ProductionDecoder(w.numpy(),b.numpy(),self._accounts[account_name],max_rows=64,
                    max_nnz=self._limits.max_nnz_per_image,max_nnz_per_row=self._limits.max_nnz_per_cell,
                    max_dictionary_bytes=self._limits.max_dictionary_bytes)
        self._files['parameters'].check();self.guard()
        self._decoders[account_name]=decoder;self._counters['decoder_loads']+=1
        return decoder

    def costs(self):
        # Metadata-only diagnostics remain available after failure/close.
        result=dict(status="failed" if self._failed else ("closed" if self._closed else "open"),counters=dict(self._counters),wall_seconds=time.monotonic()-self._started,
                    peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    cpu_seconds=time.process_time()-self._cpu_started,
                    process_io_delta={k:v-self._io_started[k] for k,v in R._io().items()},
                    source_binding=self.binding(),logical_range_events=json.loads(K.canonical(self._events)),
                    physical_io_not_inferred_from_logical_ranges=True, torch_loader_byte_charge_is_conservative_allowance=True,
                    logical_counters_exclude_small_source_code_hashing=True, output_files_written=0,
                    missing_placeholders_do_not_assert_source_codes_empty=True)
        require(len(K.canonical(result).encode()) + self._fingerprint_bytes <= self._limits.max_output_bytes,
                "Combined diagnostic/fingerprint output exceeds budget")
        return result
