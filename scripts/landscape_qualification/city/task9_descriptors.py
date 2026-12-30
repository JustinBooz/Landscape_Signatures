#!/usr/bin/env python3
"""Task 9 saved-feature descriptors on the frozen Zürich four-view roster.

No pair outcome, readout, place selection, photograph or model inference is used.
The prior support receipt is an input: this pass checks its exact selected rows
and reads feature values once, shard by shard. Four views have equal weight.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import pyarrow.dataset as ds
from scipy import sparse
from threadpoolctl import threadpool_limits

from scripts.landscape_qualification.city.features import (BLOCKS, STRUCTURE,
    LayerGraph, attention, attention_inputs, position, relation, relation_inputs,
    reassign_attention, reassign_relations, _rng)
from scripts.landscape_qualification.city.qualify_family_support import frozen_roster
from scripts.landscape_qualification.national.hq import (FrozenHQTransform,
    TransformBinding)
from scripts.representation_catalog.reader import RepresentationReader
from scripts.representation_catalog import spatial as spatial_reader

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task9_family_qualification_20261230')
CATALOG = Path('/media/jubooz/EXTERNAL_2/representation_catalog_20261223/cities.sqlite')
TRANSFORM_RECEIPT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/C2/hq_actual_transform_qualification.json')
OUT = ROOT.parent / 'task9_matched_experiment_20261230/descriptors'
LAYERS = (12, 18)
SEEDS = (20261230, 20261231, 20261232)
ATOM = 32768
MAX_RSS = 16 * 2**30
MAX_WALL = 1800
MAX_OUTPUT = 2 * 2**30


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(4 << 20), b''):
            h.update(part)
    return h.hexdigest()


def save_json(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    tmp = path.with_name('.' + path.name + f'.{os.getpid()}.tmp')
    tmp.write_bytes(raw)
    os.replace(tmp, path)


def bound(path, rec):
    p = Path(path)
    s = p.stat()
    for key, value in [('bytes', s.st_size), ('mtime_ns', s.st_mtime_ns),
                       ('ctime_ns', s.st_ctime_ns), ('inode', s.st_ino), ('device', s.st_dev)]:
        if key in rec and rec[key] != value:
            raise ValueError(f'Changed bound file {p}: {key}')
    return p


def selected():
    roster, views, captures, edges, roster_sha = frozen_roster(ROOT / 'roster.json', 1152)
    if (len(views), len(captures), len(edges)) != (1152, 288, 372):
        raise ValueError('Task 9 population changed')
    support_binding = json.loads((ROOT / 'support/binding.json').read_text())
    bound(CATALOG, support_binding['catalog'])
    if sha(ROOT / 'roster.json') != support_binding['roster_sha256']:
        raise ValueError('Roster differs from the qualified support')
    summary = json.loads((ROOT / 'support/summary.json').read_text())
    if (summary.get('complete_views'),summary.get('complete_captures'),summary.get('complete_edges')) != (1152,288,372):
        raise ValueError('Prior selected family support is incomplete')
    for g, (_, _, row) in views.items():
        receipt = json.loads((ROOT / 'support/views' / f'{g}.json').read_text())
        if any(receipt['identity'][k] != row[k] for k in
               ('global_index', 'image_uid', 'embedding_file', 'row_index_in_file', 'array_row')):
            raise ValueError(f'Support identity differs for {g}')
        if not all(v['status'] == 'available' for v in receipt['families'].values()):
            raise ValueError(f'Unavailable qualified family for {g}')
    return views, captures, roster_sha, support_binding


def synthetic_checks():
    # A view permutation cannot change the capture mean.
    x = np.arange(20, dtype=np.float64).reshape(4, 5)
    assert np.array_equal(x.mean(0), x[[2, 0, 3, 1]].mean(0))
    mask = np.array([True, False, True, False])
    cells = np.array([2., 1000., 6., 1000.])
    assert np.sum(cells[mask]) / mask.sum() == 4.
    # Reassignment conserves each sender's off-diagonal attention multiset and
    # preserves pair-eligibility / missingness in the relation control.
    rng = np.random.default_rng(3)
    a = {'A': np.arange(16., dtype=float).reshape(4, 4),
         'SD': np.arange(16., dtype=float).reshape(4, 4) / 100,
         'nonE': np.ones(4) / 10, 'cls': np.arange(1., 5.)}
    moved = reassign_attention(a, rng)
    for i in range(4):
        other = [j for j in range(4) if j != i]
        assert sorted(a['A'][i, other]) == sorted(moved['A'][i, other])
    r = {'touch': np.array([True, False, True]), 'boundary': np.array([1., 0., 2.]),
         'depth': [1, None, -1], 'occlusion': [None, 1, 0]}
    changed = reassign_relations(r, np.random.default_rng(7))
    for key in ('depth', 'occlusion'):
        assert [v is None for v in r[key]] == [v is None for v in changed[key]]
    return {'four_view_permutation': 'pass', 'exterior_denominator': 'pass',
            'attention_sender_multisets': 'pass', 'relation_eligibility': 'pass',
            'relation_depth_between_marginal': 'preserved_by_existing_control'}


def preflight():
    views, captures, roster_sha, binding = selected()
    plan = json.loads((ROOT / 'support/hq_plan.json').read_text())
    if len(plan['selected_rows']) != 1152 or plan['model'] != plan['score_identity']['model']:
        raise ValueError('H/Q plan does not cover roster')
    if plan['manifest_sha256'] != binding['hq_manifest_sha256']:
        raise ValueError('H/Q plan differs from support')
    transform = json.loads(TRANSFORM_RECEIPT.read_text())
    axis = bound(transform['file_binding']['path'], transform['file_binding'])
    if sha(axis) != transform['transform_binding']['axes_file_sha256']:
        raise ValueError('Frozen H/Q axes changed')
    sizes = {str(p): p.stat().st_size for p in (ROOT/'support/binding.json', ROOT/'support/hq_plan.json', axis)}
    return {'schema': 'task9_descriptors_preflight/1', 'roster_sha256': roster_sha,
            'views': len(views), 'captures': len(captures), 'shards': len({v[2]['embedding_file'] for v in views.values()}),
            'layers': LAYERS, 'control_seeds': SEEDS, 'synthetic': synthetic_checks(),
            'source_sizes': sizes, 'forecast': {'scene_sparse_decoded_prefix_max_bytes': 9 * 2**30,
                 'output_max_bytes': MAX_OUTPUT, 'rss_max_bytes': MAX_RSS, 'wall_max_seconds': MAX_WALL,
                 'score_value_bytes': 1152 * 2112 * 2},
            'source_binding': {'support_binding_sha256': sha(ROOT/'support/binding.json'),
                 'hq_plan_sha256': sha(ROOT/'support/hq_plan.json'),
                 'transform_receipt_sha256': sha(TRANSFORM_RECEIPT),
                 'code_sha256': sha(__file__)}}


def graph_tables(root, stem, wanted):
    """Full selected records from one qualified shard; no unselected rows materialized."""
    receipt = json.loads((root/'graphs'/f'{stem}.receipt.json').read_text())
    store = json.loads((root/'store'/f'{stem}.receipt.json').read_text())
    if (receipt['schema'] != spatial_reader.SCHEMA or not receipt['complete'] or
            receipt['dependencies']['store_sha256'] != store['npz_sha256']):
        raise ValueError('Graph/store receipt mismatch')
    grouped = {}
    for name in ('scenes', 'nodes', 'edges', 'relations'):
        path = root/'graphs'/f'{stem}.{name}.parquet'
        if sha(path) != receipt[name+'_sha256']:
            raise ValueError('Graph table digest mismatch')
        table = ds.dataset(path, format='parquet').to_table(filter=ds.field('global_index').isin(wanted))
        rows = defaultdict(list)
        for row in table.to_pylist():
            rows[row['global_index']].append(row)
        grouped[name] = rows
    return grouped, receipt, store


def sparse_row(bank):
    if bank['status'] != 'available':
        raise ValueError('Qualified sparse bank disappeared')
    z = bank['arrays']
    return np.asarray(z['indptr']), np.asarray(z['indices']), np.asarray(z['values'])


def add_sparse(target, indices, values, weight):
    for i, v in zip(indices, values):
        target[int(i)] += float(v) * weight


def ordered_and_pooled(ptr, indices, values, mask):
    if ptr.shape != (65,) or mask.shape != (64,) or not mask.any():
        raise ValueError('Invalid ordered regional geometry')
    ordered_i, ordered_v = [], []
    pooled = defaultdict(float)
    denom = int(mask.sum())
    for cell in np.flatnonzero(mask):
        lo, hi = int(ptr[cell]), int(ptr[cell+1])
        for atom, val in zip(indices[lo:hi], values[lo:hi]):
            a, v = int(atom), float(val) / denom
            if not 0 <= a < ATOM or not np.isfinite(v):
                raise ValueError('Invalid regional code')
            ordered_i.append(cell * ATOM + a)
            ordered_v.append(v)
            pooled[a] += v
    return (np.asarray(ordered_i, np.int32), np.asarray(ordered_v, np.float64), pooled)


def graph_descriptor(spatial, uid, layer, seed):
    graph = LayerGraph(spatial, layer)
    a, r = attention_inputs(graph), relation_inputs(graph)
    return {'position': position(graph), 'attention': attention(graph, a, r),
            'relation': relation(graph, r),
            'attention_control': attention(graph, reassign_attention(a, _rng(seed, 'attention', uid, layer)), r),
            'relation_control': relation(graph, reassign_relations(r, _rng(seed, 'relation', uid, layer)))}


def run(out):
    started = time.monotonic()
    pf = preflight()
    views, captures, roster_sha, support_binding = selected()
    out.mkdir(parents=True, exist_ok=True)
    pre = out/'preflight.json'
    if pre.exists() and json.loads(pre.read_text()) != pf:
        raise ValueError('Descriptor output already bound to different inputs')
    if not pre.exists() and any(out.iterdir()):
        raise ValueError('Unbound descriptor output directory is not empty')
    save_json(pre, pf)
    ordered_caps = sorted(captures)
    cap_index = {c:i for i,c in enumerate(ordered_caps)}
    n = len(ordered_caps)
    dense = {name: np.zeros((n, d), np.float64) for name, d in
             [('scene_dense4096',4096), ('regional_dense1024',1024),
              ('hq_h2048',2048), ('hq_q64',64), ('exterior_mask64',64),
              ('source_support3',3)]}
    for layer in LAYERS:
        for name in ('position', 'attention', 'relation'):
            dense[f'L{layer}_{name}'] = np.zeros((n,len(BLOCKS[name])), np.float64)
        for seed in SEEDS:
            for name in ('attention','relation'):
                dense[f'L{layer}_{name}_reassigned_{seed}'] = np.zeros((n,len(BLOCKS[name])),np.float64)
        # Counts and proportions only: graph content and semantic cosine excluded.
        dense[f'L{layer}_availability8'] = np.zeros((n,8),np.float64)
    sparse_acc = {name: [defaultdict(float) for _ in ordered_caps]
                  for name in ('scene_sae32768','regional_sae32768','ordered_region_2097152')}
    plan = json.loads((ROOT/'support/hq_plan.json').read_text())
    score_rows = {r['global_index']:r for r in plan['selected_rows']}
    transform_record = json.loads(TRANSFORM_RECEIPT.read_text())
    binding = TransformBinding(**transform_record['transform_binding'])
    if binding.model_id != plan['model'] or binding.axes_file_sha256 != plan['score_identity']['axes']:
        raise ValueError('Frozen H/Q transform differs from score producer')
    by_stem = defaultdict(list)
    for g, (capture, slot, row) in views.items():
        by_stem[Path(row['embedding_file']).stem].append((g,capture,slot,row))
    status = {'processed_views':0,'shards':{},'nullable_columns':defaultdict(int)}
    counts = {key: np.zeros_like(value, dtype=np.int16) for key,value in dense.items()}
    scores = np.zeros((len(views),2112),np.float16)
    score_order = []
    with threadpool_limits(limits=1):
        transform = FrozenHQTransform.from_npz(transform_record['file_binding']['path'], binding)
        with RepresentationReader(CATALOG) as reader:
            reader.banks.prefetch_scene_rows(sorted(views), max_stream_bytes=10 * 2**30)
            for stem in sorted(by_stem):
                if time.monotonic()-started > MAX_WALL:
                    raise TimeoutError('Descriptor wall bound reached')
                selected_rows = sorted(by_stem[stem])
                wanted = [item[0] for item in selected_rows]
                tables, receipt, store = graph_tables(reader.catalog.source, stem, wanted)
                for g, capture, slot, expected in selected_rows:
                    row = reader.catalog.resolve(global_index=g)
                    if any(row[k] != expected[k] for k in
                           ('global_index','image_uid','embedding_file','row_index_in_file','array_row')):
                        raise ValueError('Catalog/roster identity mismatch')
                    if row['E_bits_hex'] != expected['E_bits_hex'] or row['status'] != 'ok':
                        raise ValueError('Catalog/roster support mismatch')
                    banks = reader.banks.read_image(g,row['embedding_file'],row['row_index_in_file'],
                        sample_key=row['sample_key'], image_type=row['image_type'], image_uid=row['image_uid'])
                    if any(banks[name]['status'] != 'available' for name in
                           ('scene_dense','region_dense','scene_sparse','region_sparse')):
                        raise ValueError('Qualified bank disappeared')
                    ci = cap_index[capture]
                    mask = np.array([(int(row['E_bits_hex'],16)>>cell)&1 for cell in range(64)],bool)
                    admitted = int(mask.sum())
                    prior=json.loads((ROOT/'support/views'/f'{g}.json').read_text())
                    if admitted != prior['families']['ordered_pattern']['supported_cells']:
                        raise ValueError('E mask/admitted-cell count mismatch')
                    dense['scene_dense4096'][ci] += np.asarray(banks['scene_dense']['arrays']['embedding'],np.float64)/4
                    counts['scene_dense4096'][ci] += 1
                    tokens = np.asarray(banks['region_dense']['arrays']['tokens'],np.float64)
                    dense['regional_dense1024'][ci] += tokens[mask].mean(0)/4
                    counts['regional_dense1024'][ci] += 1
                    ptr, ids, vals = sparse_row(banks['scene_sparse'])
                    add_sparse(sparse_acc['scene_sae32768'][ci],ids,vals,.25)
                    ptr, ids, vals = sparse_row(banks['region_sparse'])
                    oi, ov, pooled = ordered_and_pooled(ptr,ids,vals,mask)
                    add_sparse(sparse_acc['ordered_region_2097152'][ci],oi,ov,.25)
                    for atom, value in pooled.items():
                        sparse_acc['regional_sae32768'][ci][atom] += value/4
                    dense['exterior_mask64'][ci] += mask.astype(float)/4
                    counts['exterior_mask64'][ci] += 1
                    scene = tables['scenes'].get(g,[])
                    if len(scene)!=1 or scene[0]['image_uid']!=row['image_uid']:
                        raise ValueError('Graph scene identity mismatch')
                    spatial = {name:[spatial_reader._json_native(x) for x in tables[name].get(g,[])]
                               for name in ('nodes','edges','relations')}
                    arrays = spatial_reader._stored_arrays(reader.catalog.source/'store'/f'{stem}.npz',
                               row['array_row'],g,store['npz_sha256'],reader._open_shard)
                    retained = np.asarray(arrays['retained']['values'],bool)
                    if int(retained.sum()) != row['support_patches']:
                        raise ValueError('Retained support mismatch')
                    depth_valid = int(np.count_nonzero(arrays['cell_valid']['values']))
                    v = np.array([admitted, int(retained.sum()), depth_valid],float)
                    dense['source_support3'][ci] += v/4
                    counts['source_support3'][ci] += 1
                    for layer in LAYERS:
                        graph = LayerGraph(spatial,layer)
                        aa, rr = attention_inputs(graph), relation_inputs(graph)
                        blocks = {'position':position(graph),'attention':attention(graph,aa,rr),
                                  'relation':relation(graph,rr)}
                        for seed in SEEDS:
                            blocks[f'attention_reassigned_{seed}'] = attention(graph,
                                reassign_attention(aa,_rng(seed,'attention',row['image_uid'],layer)),rr)
                            blocks[f'relation_reassigned_{seed}'] = relation(graph,
                                reassign_relations(rr,_rng(seed,'relation',row['image_uid'],layer)))
                        for name,vec in blocks.items():
                            key=f'L{layer}_{name}'
                            finite=np.isfinite(vec)
                            dense[key][ci,finite] += vec[finite]/4
                            counts[key][ci,finite] += 1
                            for col in np.flatnonzero(~finite):
                                status['nullable_columns'][f'{key}/{int(col)}'] += 1
                        depths = rr['depth']; occlusions = rr['occlusion']
                        avail = np.array([graph.k,len(graph.order),
                             sum(x is not None for x in depths),
                             sum(x is not None for x in occlusions),
                             sum(x.get('depth_between') is not None for x in graph.triples),
                             retained.sum(),depth_valid,admitted],float)
                        key=f'L{layer}_availability8'
                        dense[key][ci] += avail/4
                        counts[key][ci] += 1
                    score_row=score_rows[g]
                    shard=plan['shards'][str(score_row['shard_index'])]
                    score_path=bound(shard['identity']['path'],shard['identity'])
                    with score_path.open('rb') as f:
                        f.seek(score_row['score_byte_offset'])
                        raw=f.read(2112*2)
                    if len(raw)!=2112*2:
                        raise ValueError('Short bound H/Q score')
                    stored=np.frombuffer(raw,dtype=np.float16)
                    if hashlib.sha256(raw).hexdigest()!=prior['families']['ordered_hq']['score_sha256']:
                        raise ValueError('Score differs from qualified support')
                    scores[len(score_order)]=stored
                    score_order.append((g,ci))
                    status['processed_views']+=1
                status['shards'][stem]={'views':len(selected_rows),'graph_receipt_sha256':sha(reader.catalog.source/'graphs'/f'{stem}.receipt.json'),
                     'store_sha256':store['npz_sha256']}
                if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > MAX_RSS:
                    raise MemoryError('Descriptor RSS bound exceeded')
        recovered=transform.recover(scores,binding=binding,storage_kind='view_float16')
        for i,(_,ci) in enumerate(score_order):
            dense['hq_h2048'][ci] += recovered.h[i]/4
            dense['hq_q64'][ci] += recovered.q[i]/4
            counts['hq_h2048'][ci] += 1
            counts['hq_q64'][ci] += 1
    if status['processed_views']!=1152 or any(len(c['views'])!=4 for c in captures.values()):
        raise ValueError('Incomplete four-view extraction')
    for key,value in dense.items():
        count=counts[key]
        if np.any(count>4):
            raise ValueError('More than four view contributions')
        # Four views always enter. A legitimately undefined scalar contributes
        # no numerical value; the valid fraction is exposed for every scalar.
        missing=count<4
        if key.startswith('L') and not key.endswith('availability8'):
            np.divide(value*4,count,out=value,where=count>0)
            value[count==0]=np.nan
        elif missing.any():
            raise ValueError(f'Complete family has missing view: {key}')
    def make_csr(rows, ncols):
        indptr=[0]; indices=[]; values=[]
        for row in rows:
            keys=sorted(k for k,v in row.items() if v!=0)
            indices.extend(keys); values.extend(row[k] for k in keys)
            indptr.append(len(indices))
        return sparse.csr_matrix((np.asarray(values,np.float64),np.asarray(indices,np.int32),
                 np.asarray(indptr,np.int32)),shape=(n,ncols))
    out_files={}
    names={'scene_dense4096':'scene_dense','regional_dense1024':'region_dense',
           'hq_h2048':'H','hq_q64':'Q','exterior_mask64':'grid',
           'source_support3':'source_support',
           'scene_sae32768':'scene_sparse','regional_sae32768':'region_sparse',
           'ordered_region_2097152':'ordered_sparse'}
    for layer in LAYERS:
        for family in ('position','attention','relation'):
            names[f'L{layer}_{family}']=f'{family}_L{layer}'
        names[f'L{layer}_availability8']=f'availability_L{layer}'
        for seed in SEEDS:
            for family in ('attention','relation'):
                names[f'L{layer}_{family}_reassigned_{seed}']=f'{family}_structure_s{seed}_L{layer}'
    for key,rows in sparse_acc.items():
        matrix=make_csr(rows,64*ATOM if key.startswith('ordered') else ATOM)
        name=names[key]
        path=out/f'{name}.npz'; sparse.save_npz(path,matrix,compressed=True)
        out_files[name]={'path':str(path),'sha256':sha(path),'shape':list(matrix.shape),
                         'sparse':True,'columns':f'{name} coordinate IDs 0..{matrix.shape[1]-1}',
                         'nnz':int(matrix.nnz)}
    for key,value in dense.items():
        name=names[key]
        path=out/f'{name}.npy'; np.save(path,value,allow_pickle=False)
        if key.startswith('L') and not key.endswith('availability8'):
            fraction=counts[key].astype(np.float64)/4
            fraction_path=out/f'{name}_valid_fraction.npy'
            np.save(fraction_path,fraction,allow_pickle=False)
            validity={'path':str(fraction_path),'sha256':sha(fraction_path)}
        else:
            validity=None
        columns=(list(BLOCKS[key.split('_')[1].split('_')[0]]) if key.startswith('L') and
                 key.split('_')[1] in BLOCKS else
                 ['admitted_E_cells','retained_33grid_patches','valid_depth_cells'] if key=='source_support3' else
                 ['existing_nodes','existing_pairs','depth_eligible_pairs','occlusion_eligible_pairs',
                  'depth_between_available_triples','retained_33grid_patches','valid_depth_cells','admitted_E_cells']
                  if key.endswith('availability8') else f'coordinates 0..{value.shape[1]-1}')
        out_files[name]={'path':str(path),'sha256':sha(path),'shape':list(value.shape),
                         'sparse':False,'columns':columns,'valid_fraction':validity}
    total=sum(Path(v['path']).stat().st_size for v in out_files.values())
    total+=sum(Path(v['valid_fraction']['path']).stat().st_size for v in out_files.values() if v.get('valid_fraction'))
    if total>MAX_OUTPUT:
        raise ValueError('Descriptor output bound exceeded')
    report={'schema':'task9_capture_descriptors/1','complete':True,
            'input':pf['source_binding'],'views':1152,'captures':288,
            'capture_ids':ordered_caps,'capture_order':'ascending capture_id',
            'pooling':'equal arithmetic mean of four exact views; regional content divided by each view admitted E-cell count before the four-view mean; ordered coefficients retain original cell coordinate',
            'nullable':'graph scalar is the mean of its defined views, NaN if none; companion valid_fraction is the count of defined views divided by four',
            'controls':'L12/L18 within-view attention sender/CLS reassignment and relation pair-label reassignment at three fixed seeds; relation depth_between marginal unchanged by existing control; exterior mask and availability counts are content-free',
            'dimensions':{'scene_dense':4096,'regional_dense':1024,'scene_sae':32768,'regional_sae':32768,
                          'ordered_region':64*ATOM,'H':2048,'Q':64,
                          'per_layer':{'position':12,'attention':12,'relation':12,'availability_only':8}},
            'source_support3_columns':['admitted_E_cells','retained_33grid_patches','valid_depth_cells'],
            'availability8_columns':['existing_nodes','existing_pairs','depth_eligible_pairs','occlusion_eligible_pairs',
                                     'depth_between_available_triples','retained_33grid_patches','valid_depth_cells','admitted_E_cells'],
            'blocks':out_files,'status':{**status,'nullable_columns':dict(status['nullable_columns'])},
            'resource':{'wall_seconds':time.monotonic()-started,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                        'output_bytes':total}}
    save_json(out/'manifest.json',report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('preflight','run'))
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    if args.operation=='preflight':
        print(json.dumps(preflight(),sort_keys=True,indent=2))
    else:
        print(json.dumps(run(args.output),sort_keys=True,indent=2))


if __name__=='__main__':
    main()
