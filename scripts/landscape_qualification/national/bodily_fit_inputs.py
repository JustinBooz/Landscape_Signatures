"""Bound full-union fit attachments and stream original H right-hand sides.

Construction reads receipts, a small graph manifest and file metadata only.
It never opens H, d1, captures, imagery or the frozen model. Each action gets a
fresh ``chunks_factory()`` generator. The moment/fit-map payload is checked by
immutable size, nanosecond mtime, device and inode on every use, not rehashed
on each action; its completion receipts supply the original chunk digests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from scripts.landscape_qualification.national.bodily_q_action import AttachmentChunk


BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
            'bodily_network_field_20270101/solver_revision/model_completion_20270101')
UNION = BASE / 'union_domain_operator_v1'
FIT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/trials/'
           '_geographic_cache/f93f49af27b63acfa930de473379a31e945f760efdcb928ef05809a6eca4670d')
STAGE = BASE / 'fit_rhs_column_cache_v1'
GRAPH = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
             'bodily_network_field_20270101/graph_union_v1/manifest.json')
FROZEN_B = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/trials/'
                '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475/state.pt')
GRAPH_SHA256 = 'bed1667a047bf5f6af2a08593a3e4a331604684f39bd9d10aab10559365c97db'


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _identity(path: Path) -> dict:
    st = path.stat()
    return dict(path=str(path.resolve()), bytes=st.st_size, mtime_ns=st.st_mtime_ns,
                device=st.st_dev, inode=st.st_ino)


def _receipt(path: Path, max_bytes: int = 64_000) -> dict:
    if path.stat().st_size > max_bytes:
        raise ValueError(f'oversized metadata receipt: {path}')
    return json.loads(path.read_text())


class FullGraphFitInputs:
    """Immutable fit-input binding; RHS output memory is always caller-owned."""

    def __init__(self, *, union_root: Path = UNION, fit_root: Path = FIT,
                 stage_root: Path = STAGE, graph_manifest: Path = GRAPH,
                 frozen_B_state: Path = FROZEN_B,
                 expected_graph_sha256: str = GRAPH_SHA256,
                 fit_rows: int = 6_707_421, release_rows: int = 9_570_939,
                 nodes: int = 23_816_751, width: int = 2_112,
                 chunks: int = 96, max_rhs_columns: int = 64):
        self.union_root = Path(union_root)
        self.fit_root = Path(fit_root)
        self.stage_root = Path(stage_root)
        self.graph_manifest = Path(graph_manifest)
        self.frozen_B_state = Path(frozen_B_state)
        self.fit_rows, self.release_rows = fit_rows, release_rows
        self.nodes, self.width, self.chunks = nodes, width, chunks
        self.max_rhs_columns = max_rhs_columns
        if min(fit_rows, release_rows, nodes, width, chunks, max_rhs_columns) < 1:
            raise ValueError('positive full-fit dimensions and block width required')
        if _sha(self.graph_manifest) != expected_graph_sha256:
            raise ValueError('full graph manifest SHA-256 differs from registration')
        reg_path = self.union_root / 'registration.json'
        domain_path = self.union_root / 'domain/complete.json'
        moments_path = self.union_root / 'moments/complete.json'
        observation_path = self.union_root / 'observation/receipt.json'
        operator_path = self.union_root / 'operator/receipt.json'
        stage_path = self.stage_root / 'tiles.json'
        fit_manifest_path = self.fit_root / 'manifest.json'
        reg = _receipt(reg_path)
        domain = _receipt(domain_path)
        moments = _receipt(moments_path)
        observation = _receipt(observation_path)
        operator = _receipt(operator_path)
        stage = _receipt(stage_path)
        fit_manifest = _receipt(fit_manifest_path)
        if reg.get('graph_manifest_sha256') != expected_graph_sha256:
            raise ValueError('registered graph SHA-256 differs')
        if reg.get('graph_nodes') != nodes or reg.get('population') != release_rows:
            raise ValueError('registered graph or release population differs')
        if domain.get('status') != 'complete' or domain.get('rows') != release_rows or domain.get('chunks') != chunks:
            raise ValueError('full domain incomplete or population differs')
        if moments.get('status') != 'complete' or moments.get('rows') != release_rows or moments.get('chunks') != chunks:
            raise ValueError('full moments incomplete or population differs')
        if moments.get('domain_binding') != domain.get('binding'):
            raise ValueError('moments/domain binding differs')
        if (operator.get('status') != 'complete' or operator.get('node_count') != nodes or
                observation.get('status') != 'complete_full_observation_system' or
                observation.get('n_nodes') != nodes or
                observation.get('original_fit_rows') != fit_rows or
                observation.get('unresolved_fit_rows') != 0 or
                observation.get('unresolved_G') != 0):
            raise ValueError('full operator/observation incomplete or inconsistent')
        if observation.get('binding', {}).get('chunks') != chunks:
            raise ValueError('observation chunk count differs')
        graph_id = domain['binding']['graph_manifest']
        if (moments.get('graph_manifest') != graph_id or
                observation['binding'].get('graph_manifest') != graph_id or
                _identity(self.graph_manifest)['bytes'] != graph_id.get('bytes') or
                _identity(self.graph_manifest)['mtime_ns'] != graph_id.get('mtime_ns')):
            raise ValueError('full graph manifest identity differs across inputs')
        if (stage.get('status') != 'complete' or stage.get('target_order') != 'F' or
                stage.get('binding', {}).get('source_shape') != [fit_rows, width] or
                stage.get('binding', {}).get('source_dtype') != 'float32' or
                Path(stage.get('target', '')).resolve() != (self.stage_root / 'h_columns.npy').resolve() or
                Path(stage['binding'].get('source', '')).resolve() != (self.fit_root / 'h.npy').resolve()):
            raise ValueError('complete bound full-column H stage required')
        logical_sha = stage.get('logical_sha256')
        if not isinstance(logical_sha, str) or len(logical_sha) != 64:
            raise ValueError('stage lacks full logical C-order SHA-256')
        if len(moments.get('output_chunk_sha256', [])) != chunks or len(observation.get('chunks', [])) != chunks:
            raise ValueError('moment/observation chunk digest count differs')
        for i, item in enumerate(observation['chunks']):
            if item.get('chunk') != i or item.get('moment_sha256') != moments['output_chunk_sha256'][i]:
                raise ValueError(f'moment/observation digest differs at chunk {i}')
        self.G = float(observation['original_G'])
        if not math.isfinite(self.G) or self.G <= 0:
            raise ValueError('full original G must be finite and positive')
        if fit_manifest.get('meta', {}).get('K') != width:
            raise ValueError('frozen fit cache width differs')
        self.paths = dict(graph_manifest=self.graph_manifest, registration=reg_path,
                          domain=domain_path, moments=moments_path,
                          observation=observation_path, operator=operator_path,
                          stage_receipt=stage_path, fit_manifest=fit_manifest_path,
                          stage_target=self.stage_root / 'h_columns.npy',
                          stage_source=self.fit_root / 'h.npy',
                          cells=self.fit_root / 'cells.npy',
                          weight=self.fit_root / 'weight.npy',
                          delta=self.fit_root / 'delta.npy',
                          frozen_B_state=self.frozen_B_state)
        for i in range(chunks):
            self.paths[f'moment_{i:05d}'] = self.union_root / 'moments' / f'chunk_{i:05d}.npz'
            self.paths[f'fit_rows_{i:05d}'] = self.union_root / 'observation' / f'fit_rows_{i:05d}.npy'
        self.file_identities = {key: _identity(path) for key, path in self.paths.items()}
        if self.file_identities['stage_source']['bytes'] != stage['binding']['source_size']:
            raise ValueError('staged H source byte count differs')
        if self.file_identities['stage_source']['mtime_ns'] != stage['binding']['source_mtime_ns']:
            raise ValueError('staged H source mtime differs')
        for name in ('weight', 'delta'):
            expected = observation.get('fit_metadata_bindings', {}).get(name)
            if expected is None or self.file_identities[name]['bytes'] != expected['bytes']:
                raise ValueError(f'frozen {name} binding differs')
        self.moment_sha256 = tuple(moments['output_chunk_sha256'])
        self.fit_row_sha256 = tuple(item['mapping_sha256'] for item in observation['chunks'])
        metadata = dict(schema='bodily_full_graph_fit_inputs/1',
                        graph_sha256=expected_graph_sha256,
                        receipt_sha256={name: _sha(path) for name, path in self.paths.items()
                                        if name in {'registration','domain','moments','observation',
                                                    'operator','stage_receipt','fit_manifest'}},
                        stage_logical_sha256=logical_sha,
                        fit_B_sha256=fit_manifest['meta']['B_sha256'],
                        files=self.file_identities,
                        moment_sha256=self.moment_sha256,
                        fit_row_sha256=self.fit_row_sha256,
                        shape=dict(release_rows=release_rows, fit_rows=fit_rows,
                                   nodes=nodes, width=width, chunks=chunks),
                        original_G=self.G)
        self.binding = metadata
        self.binding_sha256 = hashlib.sha256(json.dumps(metadata, sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        self._fit_maps = None
        self._h_columns = None

    def _assert_file(self, name: str) -> None:
        if _identity(self.paths[name]) != self.file_identities[name]:
            raise ValueError(f'bound input changed: {name}')

    def _fit_arrays(self):
        for name in ('cells', 'weight', 'delta'):
            self._assert_file(name)
        if self._fit_maps is None:
            cells, weight, delta = (np.load(self.paths[name], mmap_mode='r', allow_pickle=False)
                                    for name in ('cells','weight','delta'))
            if cells.shape != (self.fit_rows, 64) or weight.shape != (self.fit_rows,) or delta.shape != (self.fit_rows,):
                raise ValueError('frozen fit metadata shapes differ')
            self._fit_maps = (cells, weight, delta)
        return self._fit_maps

    def _fit_chunks(self):
        cells_cache, weight_cache, delta_cache = self._fit_arrays()
        for i in range(self.chunks):
            moment_key, rows_key = f'moment_{i:05d}', f'fit_rows_{i:05d}'
            self._assert_file(moment_key); self._assert_file(rows_key)
            fitmap = np.load(self.paths[rows_key], mmap_mode='r', allow_pickle=False)
            with np.load(self.paths[moment_key], allow_pickle=False) as z:
                ptr = np.asarray(z['candidate_ptr'], np.int64)
                if fitmap.shape != (len(ptr)-1,):
                    raise ValueError(f'fit map shape mismatch at chunk {i}')
                mask = np.asarray(fitmap >= 0)
                ids = np.asarray(fitmap[mask], np.int64)
                if len(ids) and (ids.min() < 0 or ids.max() >= self.fit_rows):
                    raise ValueError(f'fit cache index outside original population at chunk {i}')
                counts = np.diff(ptr)
                keep = np.repeat(mask, counts)
                selected_counts = counts[mask]
                selected_ptr = np.empty(len(ids)+1, np.int64); selected_ptr[0] = 0
                np.cumsum(selected_counts, out=selected_ptr[1:])
                moments = dict(candidate_ptr=selected_ptr, u=z['u'][keep], v=z['v'][keep],
                               first=z['first'][keep], second=z['second'][keep])
            self._assert_file(moment_key); self._assert_file(rows_key)
            cells = np.asarray(cells_cache[ids], np.float64)
            g = np.asarray(weight_cache[ids], np.float64) * np.asarray(delta_cache[ids], np.float64)
            yield AttachmentChunk.from_mapping(moments, cells, g), ids

    def chunks_factory(self):
        """Fresh all-original-fit AttachmentChunk stream for each coupled action."""
        for chunk, _ in self._fit_chunks():
            yield chunk

    def fill_rhs_block(self, out: np.ndarray, first_column: int, *, candidate_tile: int = 8192):
        """Overwrite caller's float64 ``(nodes, block_width)`` with original fit RHS.

        Invoke for consecutive blocks covering ``range(width)``. The function
        reads only the selected Fortran-order H columns, never a full H copy.
        """
        out = np.asarray(out)
        if out.ndim != 2 or out.shape[0] != self.nodes or out.dtype != np.float64 or not out.flags.writeable:
            raise ValueError('caller must supply writable float64 (nodes, block_width) RHS')
        block = out.shape[1]
        if block < 1 or block > self.max_rhs_columns or first_column < 0 or first_column + block > self.width:
            raise ValueError('RHS column block outside registered full width or memory cap')
        if candidate_tile < 1:
            raise ValueError('candidate_tile must be positive')
        self._assert_file('stage_target'); self._assert_file('stage_source')
        if self._h_columns is None:
            h = np.load(self.paths['stage_target'], mmap_mode='r', allow_pickle=False)
            if h.shape != (self.fit_rows, self.width) or h.dtype != np.float32 or not h.flags.f_contiguous:
                raise ValueError('staged full-column H shape/order/dtype differs')
            self._h_columns = h
        out[:] = 0.0
        cols = slice(first_column, first_column + block)
        for chunk, ids in self._fit_chunks():
            ptr = chunk.candidate_ptr
            for lo in range(0, len(chunk.u), candidate_tile):
                hi = min(len(chunk.u), lo + candidate_tile)
                row = np.searchsorted(ptr[1:], np.arange(lo, hi), side='right')
                hrows = np.asarray(self._h_columns[ids[row], cols], np.float64)
                weighted = hrows * (chunk.g[row] / self.G)[:, None]
                np.add.at(out, chunk.u[lo:hi], weighted * chunk.first[lo:hi, 0, None])
                np.add.at(out, chunk.v[lo:hi], weighted * chunk.first[lo:hi, 1, None])
        self._assert_file('stage_target'); self._assert_file('stage_source')
        return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--union-root', type=Path, default=UNION)
    p.add_argument('--fit-root', type=Path, default=FIT)
    p.add_argument('--stage-root', type=Path, default=STAGE)
    p.add_argument('--graph-manifest', type=Path, default=GRAPH)
    p.add_argument('--frozen-b-state', type=Path, default=FROZEN_B)
    p.add_argument('--graph-sha256', default=GRAPH_SHA256)
    args = p.parse_args()
    adapter = FullGraphFitInputs(union_root=args.union_root, fit_root=args.fit_root,
        stage_root=args.stage_root, graph_manifest=args.graph_manifest,
        frozen_B_state=args.frozen_b_state, expected_graph_sha256=args.graph_sha256)
    print(json.dumps(dict(binding_sha256=adapter.binding_sha256,
        original_G=adapter.G, shape=adapter.binding['shape'],
        stage_logical_sha256=adapter.binding['stage_logical_sha256'],
        frozen_B_state=str(adapter.frozen_B_state)), indent=2))


if __name__ == '__main__':
    main()
