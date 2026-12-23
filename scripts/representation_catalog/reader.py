"""Unified per-image access and small resumable exports, without bulk copies."""
from __future__ import annotations
from contextlib import ExitStack, nullcontext
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from .catalog import Catalog, sha256, storage_check
from graph_pipeline.attention_lane.scene_graph_contract import cells_of, digest


def verify_regional_codes(row, bank):
    """Reproduce scene_graph_pass.AtomArchive.cells on the retained E cells."""
    if bank["status"] != "available":
        return
    codes = bank["arrays"]
    ptr = codes["indptr"]
    cells = {}
    for cell in np.flatnonzero(cells_of(row["E_bits_hex"])):
        start, end = ptr[cell:cell+2]
        if start < end:
            cells[str(cell)] = [codes["indices"][start:end].tolist(),
                                codes["values"][start:end].astype(np.float32).tolist()]
    if digest(cells) != row["atom_codes_sha256"]:
        raise ValueError("Regional coefficients differ from the original scene graph")


def separate_arrays(value, prefix='', arrays=None):
    """JSON descriptors preserve dtype/shape; numerical bytes remain in NPZ."""
    arrays = {} if arrays is None else arrays
    if isinstance(value, np.ndarray):
        arrays[prefix] = value
        return {'array': prefix, 'shape': list(value.shape), 'dtype': str(value.dtype)}, arrays
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, dict):
        return {str(k): separate_arrays(v, f'{prefix}/{k}'.strip('/'), arrays)[0] for k,v in value.items()}, arrays
    if isinstance(value, (list,tuple)):
        return [separate_arrays(v, f'{prefix}/{i}', arrays)[0] for i,v in enumerate(value)], arrays
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, float) and not np.isfinite(value):
        value = None
    return value, arrays


class RepresentationReader:
    def __init__(self, catalog, bank_config=None, layer_dir=None):
        from .banks import RepresentationBanks
        self.catalog = Catalog(catalog)
        try:
            self.banks = RepresentationBanks(bank_config)
        except BaseException:
            self.catalog.close()
            raise
        self.layer_dir = layer_dir
        self._stack = ExitStack()
        self._active_key = None
        self._packed = None

    def _open_shard(self, path, *, sha256):
        """Keep one hash-verified shard shared across spatial and attention reads."""
        from graph_pipeline.attention_lane.packed_rows import PackedRows
        key = (path, sha256)
        if self._active_key != key:
            self._active_key = self._packed = None
            self._stack.close()
            self._packed = self._stack.enter_context(PackedRows(path, sha256=sha256))
            self._active_key = key
        # PackedRows checks the file and path on every access.
        return nullcontext(self._packed)

    def close(self):
        self._active_key = self._packed = None
        try:
            self._stack.close()
        finally:
            try:
                self.banks.close()
            finally:
                self.catalog.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def read_image(self, *, global_index=None, image_uid=None):
        from .attention import read_attention
        from .spatial import read_spatial
        from .layer_cache import read_layers
        row = self.catalog.resolve(global_index=global_index, image_uid=image_uid)
        if row['status'] != 'ok':
            raise ValueError(f"Image extraction status is {row['status']}: {row.get('reason')}")
        banks = self.banks.read_image(row['global_index'], row['embedding_file'], row['row_index_in_file'],
                                      sample_key=row['sample_key'],image_type=row['image_type'],image_uid=row['image_uid'])
        verify_regional_codes(row, banks['region_sparse'])
        attention = read_attention(self.catalog.source/'store', row['embedding_file'], row['array_row'],
                                   reader_factory=self._open_shard)
        identity = attention['metadata']['provenance']
        if identity['image_uid'] != row['image_uid'] or int(identity['global_index']) != row['global_index']:
            raise ValueError('Attention identity does not match catalog')
        spatial = read_spatial(self.catalog.source, row['embedding_file'], row['global_index'], row['image_uid'],
                               reader_factory=self._open_shard)
        layers = read_layers(self.layer_dir,row,attention)
        return {'schema':'landscape_representation_image_v1', 'identity':row,
                'banks':banks, 'attention':attention, 'layers':layers, 'spatial':spatial,
                'decoder_access':{'method':'RepresentationReader.banks.decoder_rows(kind, atom_ids)',
                                  'scene_and_region_are_distinct_dictionaries':True},
                'scope':'Existing measured representations; unavailable intermediate tokens remain explicit.'}

    def export(self, indices, output, max_bytes=256 << 20):
        indices = list(indices)
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError('Export byte limit must be positive')
        if not 1 <= len(indices) <= 1024 or len(set(indices)) != len(indices):
            raise ValueError('Export requires 1..1024 distinct indices')
        output = Path(output)
        storage_check(output, reserve_bytes=max(2 << 30, 2*max_bytes))
        output.mkdir(parents=True, exist_ok=True)
        total, records, coverage = 0, [], {}
        code = {p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')
                if not p.name.startswith('test_')}
        packed = Path(__file__).resolve().parents[2]/'graph_pipeline/attention_lane/packed_rows.py'
        code['packed_rows.py'] = sha256(packed)
        code['scene_graph_contract.py'] = sha256(packed.with_name('scene_graph_contract.py'))
        for index in indices:
            # Revalidate every selected source even on resume. This performs
            # bounded row reads, never expands or duplicates a bulk bank.
            value = self.read_image(global_index=index)
            identity = value['identity']
            if identity['global_index'] != index:
                raise ValueError('Selected image and export index differ')
            meta, arrays = separate_arrays(value)
            for family, data in value['banks'].items():
                key = family + ':' + data['status']
                coverage[key] = coverage.get(key,0) + 1
            key = 'layers:' + value.get('layers',{}).get('status','unavailable')
            coverage[key] = coverage.get(key,0) + 1
            receipt_path = output/f'{index}.receipt.json'
            paths = {ext:output/f'{index}.{ext}' for ext in ['npz','json']}
            binding = {'identity':identity, 'code':code, 'bank_config':getattr(self.banks,'config',None)}
            binding['sources'] = meta
            # Metadata describes shape and dtype. Check the actual numerical
            # bytes too, even when a bank has the same size and timestamp.
            binding['array_sha256'] = {k: hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
                                       for k, a in arrays.items()}
            # Normalize path-like config values through the same serialization contract.
            binding = separate_arrays(binding)[0]
            if receipt_path.exists():
                rec = json.loads(receipt_path.read_text())
                if (rec.get('complete') is not True or rec['binding'] != binding
                        or any(sha256(paths[k]) != rec['sha256'][k] for k in paths)):
                    raise ValueError(f'Stale/corrupt export {index}; choose a new directory')
            else:
                raw_bytes = sum(a.nbytes for a in arrays.values())
                meta_bytes = (json.dumps(meta, indent=2, allow_nan=False)+'\n').encode()
                receipt_estimate = len(json.dumps(binding,indent=2,allow_nan=False).encode()) + 65536
                container_estimate = raw_bytes + raw_bytes//1000 + len(arrays)*2048 + 65536
                if total + container_estimate + len(meta_bytes) + receipt_estimate > max_bytes:
                    raise ValueError('Bounded export byte limit reached')
                temp = output/f'.{index}.{os.getpid()}.npz.tmp'
                with temp.open('wb') as f:
                    np.savez_compressed(f, **arrays)
                os.replace(temp, paths['npz'])
                temp = output/f'.{index}.{os.getpid()}.json.tmp'
                temp.write_bytes(meta_bytes); os.replace(temp, paths['json'])
                rec = {'complete':True, 'binding':binding, 'sha256':{k:sha256(p) for k,p in paths.items()},
                       'array_bytes':raw_bytes, 'array_count':len(arrays)}
                temp = receipt_path.with_suffix('.tmp')
                temp.write_text(json.dumps(rec, indent=2, allow_nan=False)+'\n'); os.replace(temp, receipt_path)
            total += sum(p.stat().st_size for p in paths.values()) + receipt_path.stat().st_size
            if total > max_bytes:
                raise ValueError('Existing exports exceed requested byte limit')
            records.append({'global_index':index,'image_uid':identity['image_uid'],
                            'receipt':str(receipt_path),'array_count':rec['array_count']})
        result = {'complete':True,'count':len(records),'written_bytes':total,'records':records,
                  'bank_coverage':coverage,'intermediate_patch_tokens':'not_retained; use optional layers command',
                  'scope':'Export completion does not imply every representation has full coverage.'}
        manifest = output/'export.json'
        payload = (json.dumps(result,indent=2)+'\n').encode()
        if total + len(payload) > max_bytes:
            raise ValueError('Export manifest exceeds requested byte limit')
        if not manifest.exists() or manifest.read_bytes() != payload:
            temp = output/f'.export.{os.getpid()}.tmp'
            temp.write_bytes(payload)
            os.replace(temp, manifest)
        return result
