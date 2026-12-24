"""Write a generated world in the producer's on-disk shape, for the bounded shard reader.

GENERATED CONTENT ONLY. The directory carries a marker that the generated-fixture reader requires and the actual
reader refuses. File names, receipts, digests, Parquet tables, the stored NPZ and the flat regional bank follow
the layout the historical readers consume (``representation_catalog/spatial.py``, ``banks.py``); columns the
roster does not use are present but small. Members this instrument must never read carry sentinels.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from .contract import Contract
from .shards import (CELLS, FIXTURE_MARKER, FIXTURE_SCHEMA, GRID, LAYERS, ROWS_PER_IMAGE, SCHEMA, codes_digest, plan,
                     Limits)
from .synthetic import GENERATION, copy_header

IMAGES_PER_SHARD = 16
_NODE = {'exists': 'bool', 'area_share': 'f8', 'patches': 'i8', 'centroid_row': 'f8', 'centroid_col': 'f8',
         'row_min': 'i8', 'row_max': 'i8', 'col_min': 'i8', 'col_max': 'i8', 'pieces': 'i8',
         'largest_piece_share': 'f8', 'boundary_share': 'f8', 'nonE_attention_share': 'f8',
         'cls_attention_heads': 'list'}
_EDGE = {'both_exist': 'bool', 'touches': 'bool', 'shared_boundary_4c': 'f8', 'contact_8c_only': 'bool',
         'semantic_cos': 'f8', 'relative_depth': 'str', 'occludes': 'str', 'a_above_b_in_image': 'bool',
         'a_left_of_b': 'bool', 'attention_a_to_b': 'f8', 'attention_b_to_a': 'f8',
         'attention_a_to_b_head_sd': 'f8', 'attention_b_to_a_head_sd': 'f8'}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _table(rows, fields):
    import pyarrow as pa
    kinds = {'bool': pa.bool_(), 'f8': pa.float64(), 'i8': pa.int64(), 'str': pa.string(),
             'list': pa.list_(pa.float64())}
    return pa.table({name: pa.array([r.get(name) for r in rows], type=kinds[kind]) for name, kind in fields.items()})


def _write(path, rows, fields, rows_per_group):
    import pyarrow.parquet as pq
    pq.write_table(_table(rows, fields), path, row_group_size=rows_per_group, compression='zstd',
                   write_statistics=True)


def write_fixture(world, root, *, images_per_row_group=1):
    """Write ``world`` under ``root``; returns paths, the re-indexed ledger header and the fixture inventory.

    Native rows are re-indexed to be contiguous (``global_index`` = position in the regional bank), as the flat
    bank layout requires. Protected rows are written too, exactly like development rows: nothing but the
    admission keeps the reader away from them.
    """
    root = Path(root)
    graph_root, bank_root = root / GENERATION, root / 'region_bank'
    for folder in (graph_root / 'store', graph_root / 'graphs', bank_root):
        folder.mkdir(parents=True)
    header, reader = copy_header(world.header), world.reader
    shards = {}
    for position, row in enumerate(header['images']):
        shard, local = divmod(position, IMAGES_PER_SHARD)
        row.update(global_index=position, embedding_file=f'synthetic_{shard:04d}.pt', row_index_in_file=local)
        shards.setdefault(f'synthetic_{shard:04d}', []).append(row)
    pointers, indices, values, parts = [0], [], [], []
    for stem, rows in shards.items():
        sidecar, scenes, nodes, edges, relations = [], [], [], [], []
        support = np.zeros((len(rows), 137), np.uint8)
        stored_index = np.zeros(len(rows), np.int64)
        for local, row in enumerate(rows):
            uid, index = row['image_uid'], row['global_index']
            row['array_row'] = len(rows) - 1 - local               # the store is not in shard-row order
            cells, retained = reader.cells(uid)
            content = reader.content(uid)
            kept = {}
            for cell in np.flatnonzero(cells):
                lo, hi = int(content['indptr'][cell]), int(content['indptr'][cell + 1])
                if lo < hi:
                    kept[str(int(cell))] = [content['indices'][lo:hi].tolist(),
                                            content['values'][lo:hi].astype(np.float32).tolist()]
            pointers += (content['indptr'][1:] + len(indices)).tolist()
            indices += content['indices'].tolist()
            values += content['values'].tolist()
            identity = {'global_index': index, 'image_uid': uid, 'embedding_file': row['embedding_file'],
                        'row_index_in_file': local, 'sample_key': f'generated-{uid[:12]}', 'image_type': 'generated',
                        'pixel_sha256': hashlib.sha256(f'pixels {uid}'.encode()).hexdigest(),
                        'atom_codes_sha256': codes_digest(kept), 'support_patches': int(retained.sum())}
            sidecar.append({**identity, 'array_row': row['array_row'], 'status': 'ok',
                            'E_bits_hex': f'{sum(1 << int(c) for c in np.flatnonzero(cells)):016x}'})
            scenes.append({**identity, 'schema': SCHEMA, 'status': 'ok'})
            spatial = reader.spatial(uid)
            nodes += [{**r, 'global_index': index} for r in spatial['nodes']]
            edges += [{**r, 'global_index': index} for r in spatial['edges']]
            triples = {(r['layer'], r['node_middle'], r['node_a'], r['node_b']): r for r in spatial['relations']}
            for layer in LAYERS:                                    # the producer stores every triple of 8 slots
                for middle in range(7, 15):
                    for a, b in itertools.combinations([h for h in range(7, 15) if h != middle], 2):
                        relations.append({'global_index': index, **triples.get(
                            (layer, middle, a, b),
                            {'layer': layer, 'node_middle': middle, 'node_a': a, 'node_b': b, 'depth_between': None})})
            support[row['array_row']] = np.packbits(np.concatenate([retained, np.zeros(7, bool)]), bitorder='big')
            stored_index[row['array_row']] = index
        store = graph_root / 'store'
        np.savez(store / f'{stem}.npz', global_index=stored_index, support=support,
                 labels=np.full((len(rows), 4, GRID), 255, np.uint8),              # present, never read here
                 cell_depth=np.full((len(rows), 33, 33), np.nan, np.float32))       # sentinel: never read here
        ident = {'global_index': 'i8', 'image_uid': 'str', 'embedding_file': 'str', 'row_index_in_file': 'i8',
                 'sample_key': 'str', 'image_type': 'str', 'pixel_sha256': 'str', 'atom_codes_sha256': 'str',
                 'support_patches': 'i8'}
        per = images_per_row_group
        _write(store / f'{stem}.sidecar.parquet', sidecar,
               {**ident, 'array_row': 'i8', 'status': 'str', 'E_bits_hex': 'str'}, per)
        graphs = graph_root / 'graphs'
        _write(graphs / f'{stem}.scenes.parquet', scenes, {**ident, 'schema': 'str', 'status': 'str'}, per)
        _write(graphs / f'{stem}.nodes.parquet', nodes, {'global_index': 'i8', 'layer': 'i8', 'heap_id': 'i8', **_NODE},
               per * ROWS_PER_IMAGE['nodes'])
        _write(graphs / f'{stem}.edges.parquet', edges,
               {'global_index': 'i8', 'layer': 'i8', 'node_a': 'i8', 'node_b': 'i8', **_EDGE},
               per * ROWS_PER_IMAGE['edges'])
        _write(graphs / f'{stem}.relations.parquet', relations,
               {'global_index': 'i8', 'layer': 'i8', 'node_middle': 'i8', 'node_a': 'i8', 'node_b': 'i8',
                'depth_between': 'bool'}, per * ROWS_PER_IMAGE['relations'])
        np.savez(graphs / f'{stem}.part_atoms.npz', sentinel=np.full(8, -1, np.int64))   # named, never opened
        receipt = {'schema': SCHEMA, 'complete': True, 'stem': stem, 'sidecar_sha256': _sha(store / f'{stem}.sidecar.parquet'),
                   'npz_sha256': _sha(store / f'{stem}.npz')}
        (store / f'{stem}.receipt.json').write_text(json.dumps(receipt, sort_keys=True))
        (graphs / f'{stem}.receipt.json').write_text(json.dumps({
            'schema': SCHEMA, 'complete': True, 'stem': stem, 'atoms_format': 'part_atom_csr_v1',
            'dependencies': {'sidecar_sha256': receipt['sidecar_sha256'], 'store_sha256': receipt['npz_sha256']},
            **{f'{name}_sha256': _sha(graphs / f'{stem}.{name}.parquet') for name in ROWS_PER_IMAGE},
            'part_atoms_sha256': _sha(graphs / f'{stem}.part_atoms.npz')}, sort_keys=True))
        parts.append({'stem': stem, 'row_start': rows[0]['global_index'], 'row_end': rows[-1]['global_index'] + 1})
    total = len(header['images'])
    (graph_root / 'verify_complete.json').write_text(json.dumps({
        'schema': SCHEMA, 'complete': True, 'all_rows_covered': True, 'bad_count': 0, 'uid_mismatches': 0,
        'rows_covered': total, 'scope': 'generated fixture'}, sort_keys=True))
    (graph_root / FIXTURE_MARKER).write_text(json.dumps({
        'schema': FIXTURE_SCHEMA, 'contains_measurements': False, 'seed': world.seed,
        'note': 'Generated by city.producer_fixture; no image, model output or measured observation.'}, sort_keys=True))
    np.save(bank_root / 'indptr.npy', np.asarray(pointers, np.int64))
    np.asarray(indices, np.uint16).tofile(bank_root / 'indices_uint16.mmap')
    np.asarray(values, np.float16).view(np.uint16).tofile(bank_root / 'values_uint16.mmap')
    (bank_root / 'layout.json').write_text(json.dumps({
        'cells': CELLS, 'dictionary_size': world.n_atoms, 'dictionary_sha256': world.binding['dictionary_sha256'],
        'tokens': total * CELLS, 'nnz': len(indices), 'parts': parts}, sort_keys=True))
    return {'graph_root': graph_root, 'bank_root': bank_root, 'header': header, 'shards': sorted(shards)}


def write_job(world, root, *, roles=('development',), roster=None, limits=None, images_per_row_group=1,
              profile='generated_engineering'):
    """A complete generated job: fixture, ledger, lineage plan, stand-in approval and the job document.

    Returns the job path and its SHA-256. Only shards that hold an admitted row enter the lineage.
    """
    from .supervisor import JOB_SCHEMA
    root = Path(root)
    fixture = write_fixture(world, root / 'source', images_per_row_group=images_per_row_group)
    contract = Contract(fixture['header'])
    admitted = sorted(u for u, r in contract.images.items() if r['role'] in roles)
    shards = sorted({contract.images[u]['embedding_file'][:-3] for u in admitted})
    lineage, lineage_sha, _ = plan(fixture['graph_root'], fixture['bank_root'], shards,
                                   Limits(**(limits or {})), expect_fixture=True)
    approval, approval_sha = world.approval(contract, roles, source={
        'generation': lineage['generation'], 'catalogue_sha256': lineage_sha,
        'dictionary_sha256': lineage['bank']['dictionary_sha256'],
        'dictionary_size': lineage['bank']['dictionary_size']})
    documents = {'contract': json.dumps(fixture['header'], sort_keys=True).encode(),
                 'lineage': json.dumps(lineage, sort_keys=True).encode(), 'approval': approval}
    job = {'schema': JOB_SCHEMA, 'kind': 'synthetic_fixture', 'profile': profile,
           'graph_root': str(fixture['graph_root']), 'bank_root': str(fixture['bank_root']),
           'roles': list(roles), 'roster': dict(roster or {}), 'run_root': str(root / 'operation'),
           'lineage_plan_sha256': lineage_sha, 'approval_sha256': approval_sha}
    for name, data in documents.items():
        (root / f'{name}.json').write_bytes(data)
        job[name] = {'path': str(root / f'{name}.json'), 'file_sha256': hashlib.sha256(data).hexdigest(),
                     'bytes': len(data)}
    data = json.dumps(job, sort_keys=True, indent=1).encode()
    (root / 'job.json').write_bytes(data)
    return root / 'job.json', hashlib.sha256(data).hexdigest()
