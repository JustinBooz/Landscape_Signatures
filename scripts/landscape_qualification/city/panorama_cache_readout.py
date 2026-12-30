"""Bounded Step 9 CPU readout of the frozen four-capture Task 9 cache fixture.

This is a measurement adapter, not a landscape comparison. Source values remain
in their native dense, sparse, attention and within-face graph domains. The
fixed polynomial moments and implicit cross-channel kernels are exploratory
finite-resolution summaries; no model is fitted here.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np
import pyarrow.dataset as ds
from scipy import sparse

from graph_pipeline.attention_lane.packed_rows import PackedRows, _directory, _identity
from scripts.landscape_qualification.national.panorama_geometry import spherical_moments
from scripts.representation_catalog.reader import RepresentationReader

REPO = Path(__file__).resolve().parents[3]
FAMILY = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task9_family_qualification_20261230')
CATALOG = Path('/media/jubooz/EXTERNAL_2/representation_catalog_20261223/cities.sqlite')
OUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_cache_adapter_20261230/readout')
GRAPH = REPO / 'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929'
IDS = (1616803, 1727117, 1857349, 1876312)
LAYERS = (12, 18)
ATOM = 32768
# Right-handed, up-positive transform (x, -y, -z) of Equilib rays.
# Equi2Pers uses Rz(-yaw); the transformed slot centers are +X,+Y,-X,-Y.
FACE_YAW = np.arange(4, dtype=np.float64) * (np.pi / 2)
BAND = math.atan(1 / math.sqrt(2))
DECLARED_AREA = 4 * math.pi / math.sqrt(3)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path: Path, value: dict) -> None:
    tmp = path.with_name('.' + path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def io_counters() -> dict[str, int]:
    value={}
    for line in Path('/proc/self/io').read_text().splitlines():
        key, raw=line.split(':',1)
        if key in ('rchar','read_bytes'):
            value[key]=int(raw)
    return value


def checked_preflight() -> tuple[dict, list[dict]]:
    pre = json.loads((OUT / 'preflight.json').read_text())
    if pre['schema'] != 'step9_cache_fixture_preflight/1' or tuple(pre['capture_ids']) != IDS:
        raise ValueError('Fixture preflight or capture selection changed')
    for entry in pre['source_files']:
        st = Path(entry['path']).stat()
        if (st.st_size != entry['bytes'] or st.st_mtime_ns != entry['mtime_ns']
                or st.st_ino != entry['inode'] or st.st_dev != entry['device']):
            raise ValueError('Source changed: ' + entry['path'])
    roster = json.loads((FAMILY / 'roster.json').read_text())
    images = FAMILY / 'images.jsonl'
    if images.stat().st_size != roster['files']['images.jsonl']['bytes'] or sha(images) != roster['files']['images.jsonl']['sha256']:
        raise ValueError('Frozen Task 9 roster changed')
    selected = [json.loads(s) for s in images.read_text().splitlines() if json.loads(s)['capture_id'] in IDS]
    selected.sort(key=lambda r: (r['capture_id'], r['view_in_capture']))
    if len(selected) != 16 or [r['global_index'] for r in selected] != [r['global_index'] for r in pre['views']]:
        raise ValueError('Selected views differ from preflight')
    for r, p in zip(selected, pre['views']):
        for k in p:
            value = r['original_metadata']['suffix'] if k == 'suffix' else r[k]
            if value != p[k]:
                raise ValueError('Selected identity differs: ' + k)
    return pre, selected


def local_rays(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Face centers and clipped solid angle in the common level-camera band.

    A regional value is treated as constant over its 90-degree face cell.
    Gauss-Legendre integration applies the exact v antiderivative after
    clipping each u slice to |elevation| <= atan(1/sqrt(2)).
    """
    # Equilib pixel indices have cx=cy=259 for the 518 raster. The regional
    # bin center in those indices is (j+.5)*518/n-.5, hence the half-pixel term.
    # Footprint areas below deliberately use nominal continuous [-1,1] bins.
    centers = (np.arange(n, dtype=np.float64) + .5) * (2 / n) - 1 - .5/259
    col, row = np.meshgrid(centers, centers)
    u, v = col.ravel(), -row.ravel()  # image row increases down
    areas = np.zeros(n * n)
    q,wq=np.polynomial.legendre.leggauss(24)
    tan_band=math.tan(BAND)
    for i in range(n):
        for j in range(n):
            u0,u1=-1+j*2/n,-1+(j+1)*2/n
            v0,v1=-1+i*2/n,-1+(i+1)*2/n
            us=(u0+u1)/2+(u1-u0)/2*q
            cap=tan_band*np.sqrt(1+us*us)
            lo=np.maximum(v0,-cap); hi=np.minimum(v1,cap)
            nonempty=hi>lo
            def primitive(v):
                return v/((1+us*us)*np.sqrt(1+us*us+v*v))
            integrand=np.where(nonempty,primitive(hi)-primitive(lo),0)
            areas[i*n+j]=float((u1-u0)/2*np.dot(wq,integrand))
    longitude = -np.arctan(u)
    # Equilib's z_down=False constructor makes upper image rows negative Z.
    latitude = np.arctan2(v, np.sqrt(1 + u*u))
    return longitude, latitude, areas


def positions(n: int, face_order=(0, 1, 2, 3), yaw=0.0):
    phi, lat, area = local_rays(n)
    return (np.concatenate([phi + FACE_YAW[s] + yaw for s in face_order]),
            np.tile(lat, 4), np.tile(area, 4))


def moments_dense(values, observed, *, n, face_order=(0, 1, 2, 3), yaw=0.0):
    phi, lat, weight = positions(n, face_order, yaw)
    return spherical_moments(phi, lat, weight, np.asarray(values, np.float64),
                             max_elevation_order=2, max_azimuth_order=2,
                             observed=np.asarray(observed, bool), declared_area=DECLARED_AREA)


def moments_sparse(values: sparse.csr_matrix, observed, *, n, face_order=(0, 1, 2, 3), yaw=0.0):
    """All native atom channels; never form a cell-by-dictionary dense array."""
    phi, lat, weight = positions(n, face_order, yaw)
    mask = np.asarray(observed, bool)
    area = float(weight[mask].sum())
    if area <= 0 or area > DECLARED_AREA*(1+1e-12):
        raise ValueError('Invalid observed sparse area')
    z = np.sin(lat[mask]); xy = np.cos(lat[mask]) * np.exp(-1j*phi[mask])
    result = np.zeros((values.shape[1], 3, 3), np.complex128)
    selected = values[mask]
    for ell in range(3):
        leg = np.polynomial.legendre.Legendre.basis(ell)(z)
        for m in range(3):
            basis = weight[mask] * leg * xy**m / area
            result[:, ell, m] = np.asarray(selected.T @ basis).ravel()
    return result, area / DECLARED_AREA


def kernel2(a: np.ndarray, b: np.ndarray) -> float:
    """Hilbert product of complete same-frequency cross-channel outer products."""
    if a.shape != b.shape:
        raise ValueError('Moment shapes differ')
    return float(sum(abs(np.vdot(a[:, :, m].ravel(), b[:, :, m].ravel()))**2 for m in (1, 2)))


def kernel3(a: np.ndarray, b: np.ndarray) -> float:
    """Real Hilbert product of the complete (1,1,2) channel tensor."""
    if a.shape != b.shape:
        raise ValueError('Moment shapes differ')
    z1 = np.vdot(a[:, :, 1].ravel(), b[:, :, 1].ravel())
    z2 = np.vdot(a[:, :, 2].ravel(), b[:, :, 2].ravel())
    return float(np.real(z1*z1*np.conj(z2)))


def flat_readout(moment_values: np.ndarray) -> dict:
    a = np.asarray(moment_values, np.complex128)
    return {'shape': list(a.shape), 'content_l0_m0_norm': float(np.linalg.norm(a[:, 0, 0])),
            'vertical_l1_m0_norm': float(np.linalg.norm(a[:, 1, 0])),
            'vertical_l2_m0_norm': float(np.linalg.norm(a[:, 2, 0])),
            'implicit_full_cross_k2_self': kernel2(a, a),
            'implicit_full_cross_k3_self': kernel3(a, a)}


class PriorBoundPackedRows(PackedRows):
    """Selected-row mmap after prior SHA verification and unchanged live stat.

    Only the newly admitted remaining-capture pass uses this. The first two
    attempts already completed both store SHA scans; the preflight checks exact
    device/inode/size/mtime for every source in this new process.
    """

    def __enter__(self):
        if self._file is not None:raise ValueError('Shard already open')
        self._file=self.path.open('rb')
        try:
            self._identity=_identity(os.fstat(self._file.fileno()))
            self._fields=_directory(self._file)
            self._check()
            return self
        except BaseException:
            self._close()
            raise


def graph_tables(stem: str, wanted: list[int], *, fresh_hash=True) -> dict[str, dict[int, list[dict]]]:
    receipt = json.loads((GRAPH/'graphs'/f'{stem}.receipt.json').read_text())
    stored = json.loads((GRAPH/'store'/f'{stem}.receipt.json').read_text())
    if not receipt['complete'] or receipt['dependencies']['store_sha256'] != stored['npz_sha256']:
        raise ValueError('Graph/store receipt mismatch')
    result = {}
    cols = {
        'scenes': ['global_index','image_uid','status'],
        'nodes': ['global_index','layer','heap_id','exists','centroid_row','centroid_col','area_share'],
        'edges': ['global_index','layer','node_a','node_b','both_exist','attention_a_to_b','attention_b_to_a',
                  'touches','shared_boundary_4c','relative_depth','occludes'],
        'relations': ['global_index','layer','node_middle','node_a','node_b','depth_between']}
    for name, columns in cols.items():
        path = GRAPH/'graphs'/f'{stem}.{name}.parquet'
        if fresh_hash and sha(path) != receipt[name+'_sha256']:
            raise ValueError('Graph table digest differs: ' + name)
        table = ds.dataset(path, format='parquet').to_table(
            filter=ds.field('global_index').isin(wanted), columns=columns)
        grouped = defaultdict(list)
        for item in table.to_pylist():
            grouped[item['global_index']].append(item)
        result[name] = grouped
    return result


def graph_readout(rows: dict, layer: int) -> dict:
    nodes = {r['heap_id']:r for r in rows['nodes'] if r['layer']==layer and r['exists']}
    edges = [r for r in rows['edges'] if r['layer']==layer and r['both_exist']]
    triples = [r for r in rows['relations'] if r['layer']==layer]
    vals = []
    missing = {'relative_depth':0,'occludes':0,'depth_between':0}
    depth_values=[];occlusion_values=[]
    for e in edges:
        a,b=nodes[e['node_a']],nodes[e['node_b']]
        # Endpoints use saved node centroids in the producer's 33-grid frame.
        ua,ub=(2*(float(x['centroid_col'])+.5)/33-1-1/518 for x in (a,b))
        va,vb=(2*(float(x['centroid_row'])+.5)/33-1-1/518 for x in (a,b))
        dphi=-math.atan(ub)+math.atan(ua)
        ea,eb=(-math.atan2(v,math.sqrt(1+u*u)) for u,v in ((ua,va),(ub,vb)))
        touch=float(bool(e['touches'])); boundary=float(e['shared_boundary_4c'])
        depth=e['relative_depth']; occ=e['occludes']
        if depth is not None and depth not in ('a_nearer','b_nearer','indeterminate'):
            raise ValueError('Unexpected depth-order label')
        if occ is not None and occ not in ('a_occludes_b','b_occludes_a','none'):
            raise ValueError('Unexpected occlusion label')
        for sign,src_e,dst_e,mass in ((1,ea,eb,float(e['attention_a_to_b'])),
                                       (-1,eb,ea,float(e['attention_b_to_a']))):
            phase=math.sin(dphi)*sign
            # Signed 0 denotes the producer's observed indeterminate category,
            # not an equal-depth measurement; None remains outside its denominator.
            dep=({'a_nearer':1,'b_nearer':-1,'indeterminate':0}[depth]*sign
                 if depth is not None else 0)
            oc=({'a_occludes_b':1,'b_occludes_a':-1,'none':0}[occ]*sign
                if occ is not None else 0)
            # Both orientations retain source/target geometry and its coupling
            # to directed attention, adjacency, observed depth and occlusion.
            vals.append([src_e,dst_e,math.cos(dphi),phase,mass,touch,boundary,
                         mass*src_e,mass*dst_e,mass*math.cos(dphi),mass*phase,
                         mass*touch,dep*phase if depth is not None else 0,
                         oc*phase if occ is not None else 0])
            if depth is not None:depth_values.append(dep)
            if occ is not None:occlusion_values.append(oc)
        for k in ('relative_depth','occludes'):
            missing[k]+=e[k] is None
    missing['depth_between']=sum(t['depth_between'] is None for t in triples)
    between=[t['depth_between'] for t in triples if t['depth_between'] is not None]
    arr=np.asarray(vals,np.float64)
    if arr.ndim!=2 or arr.shape[1]!=14:
        raise ValueError('Graph edge geometry missing')
    if any(not np.isfinite(x) for x in between):raise ValueError('Nonfinite ternary depth-between')
    return {'existing_nodes':len(nodes),'within_face_edges':len(edges),'ternaries':len(triples),
            'directed_edge_columns':['source_elevation','target_elevation','cos_delta_azimuth','sin_delta_azimuth',
                                     'attention_source_to_target','touches','shared_boundary_4c',
                                     'attention_x_source_elevation','attention_x_target_elevation',
                                     'attention_x_cos_delta','attention_x_sin_delta','attention_x_touches',
                                     'depth_order_x_sin_delta','occlusion_order_x_sin_delta'],
            'directed_edge_mean':arr.mean(0).tolist(),
            'observed_depth_order_directed':len(depth_values),
            'determined_depth_order_directed':sum(x != 0 for x in depth_values),
            'indeterminate_depth_order_directed':sum(x == 0 for x in depth_values),
            'observed_occlusion_directed':len(occlusion_values),
            'determined_occlusion_directed':sum(x != 0 for x in occlusion_values),
            'no_occlusion_directed':sum(x == 0 for x in occlusion_values),
            'depth_between_observed':len(between),
            'depth_between_true':sum(bool(x) for x in between),
            'unknown_counts':missing,'cross_face_edges':'unmeasured'}


def attention_edges(labels: np.ndarray, observed: np.ndarray, pp: np.ndarray) -> dict:
    """Directed mass against saved within-face part positions; slot invariant."""
    rr, cc = np.divmod(np.arange(1089),33)
    centers = {}
    for part in range(8):
        take = observed & (labels == part)
        if take.any():
            u = 2*(float(cc[take].mean())+.5)/33-1-1/518
            v = 2*(float(rr[take].mean())+.5)/33-1-1/518
            centers[part] = (-math.atan(u), -math.atan2(v,math.sqrt(1+u*u)))
    vals=[]
    for source in centers:
        for target in centers:
            if source == target:continue
            pa,ea=centers[source]; pb,eb=centers[target]
            mass=float(pp[source,target])
            if not np.isfinite(mass):raise ValueError('Nonfinite measured attention')
            vals.append((mass, ea, eb, math.cos(pb-pa), math.sin(pb-pa)))
    if not vals:raise ValueError('No directed occupied attention edges')
    arr=np.asarray(vals,np.float64)
    return {'directed_within_face_edges':len(vals),
            'mass_weighted_endpoint_elevations_and_phase':(arr[:,0,None]*arr[:,1:]).sum(0).tolist(),
            'mass_total':float(arr[:,0].sum()),'cross_face_edges':'unmeasured'}


def read_fixture() -> dict:
    start=time.monotonic(); io0=io_counters(); pre, rows=checked_preflight()
    configuration={'schema':'step9_cache_adapter_run_config/1','capture_ids':list(IDS),
        'selected_global_indices':[r['global_index'] for r in rows],
        'face_yaws_rad':FACE_YAW.tolist(),'face_yaw_semantics':'right-handed up-positive (x,-y,-z) from Equilib; zero is source ERP +X; absolute compass unbound',
        'face_local_axes':'image right is negative descriptor Y, upper image positive descriptor Z; 90 degree horizontal/vertical FOV',
        'cell_footprint':'24-node Gauss-Legendre u integration of exact clipped v solid-angle primitive; constant saved cell feature; center ray position',
        'moments':'polynomial L<=2 M<=2, float64; area divided by observed area; declared 4pi/sqrt3 common band',
        'cross_channel':'full implicit K2 and real K3(1,1,2), no chosen channel subset',
        'missing':'unobserved cells/patches omitted, not zero; within-face observed edges only',
        'source_preflight_sha256':sha(OUT/'preflight.json')}
    config_path=OUT/'run_config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=configuration:
        raise ValueError('Existing fixture run configuration differs')
    if not config_path.exists():save_json(config_path,configuration)
    bystem=defaultdict(list)
    for row in rows:
        stem=Path(row['embedding_file']).stem
        bystem[stem].append(row)
    records={}
    with RepresentationReader(CATALOG) as reader:
        for stem, selected in sorted(bystem.items()):
            wanted=[r['global_index'] for r in selected]
            graph=graph_tables(stem,wanted)
            receipt=json.loads((GRAPH/'store'/f'{stem}.receipt.json').read_text())
            with PackedRows(GRAPH/'store'/f'{stem}.npz',sha256=receipt['npz_sha256']) as packed:
                for row in selected:
                    g=row['global_index']; catalog=reader.catalog.resolve(global_index=g)
                    if any(catalog[k]!=row[k] for k in ('image_uid','array_row','embedding_file','row_index_in_file')):
                        raise ValueError('Selected catalog identity differs')
                    if len(graph['scenes'][g])!=1 or graph['scenes'][g][0]['image_uid']!=row['image_uid']:
                        raise ValueError('Graph scene identity differs')
                    dense=reader.banks._region_dense(g,row['embedding_file'],row['row_index_in_file'])
                    sparse_bank=reader.banks._region_sparse(g,row['embedding_file'],row['row_index_in_file'])
                    scene=reader.banks._scene_dense(g)
                    if any(x['status']!='available' for x in (dense,sparse_bank,scene)):
                        raise ValueError('Previously qualified bank disappeared')
                    if dense['provenance']['sample_key']!=row['sample_key']:
                        raise ValueError('Regional dense identity differs')
                    fields=('labels','cls_part','pp','pp_sd','cnt','support')
                    att=packed.read_row(row['array_row'],global_index=g,fields=fields)
                    mask=np.array([(int(row['E_bits_hex'],16)>>i)&1 for i in range(64)],bool)
                    tokens=np.asarray(dense['arrays']['tokens'],np.float64)
                    ptr=sparse_bank['arrays']['indptr']; ids=sparse_bank['arrays']['indices']; act=sparse_bank['arrays']['values']
                    rr=[];cc=[];vv=[]
                    for cell in range(64):
                        for atom,val in zip(ids[ptr[cell]:ptr[cell+1]],act[ptr[cell]:ptr[cell+1]]):
                            rr.append(cell);cc.append(int(atom));vv.append(float(val))
                    codes=sparse.csr_matrix((vv,(rr,cc)),shape=(64,ATOM))
                    support=np.unpackbits(att['support'],bitorder='big')[:1089].astype(bool)
                    if support.sum()!=catalog['support_patches']:
                        raise ValueError('Attention native patch support differs')
                    selected_graph={name:graph[name][g] for name in ('nodes','edges','relations')}
                    records[(row['capture_id'],row['view_in_capture'])]={
                        'row':row,'tokens':tokens,'codes':codes,'mask':mask,'scene':np.asarray(scene['arrays']['embedding'],np.float64),
                        'att':att,'support':support,'graph':selected_graph}
    result={'schema':'step9_cache_adapter_fixture/1','capture_ids':list(IDS),'views':16,
            'source_preflight_sha256':sha(OUT/'preflight.json'),'source_binding':'previous Task9 receipts; full store and graph SHA verified once per shard/table; selected native identities verified',
            'families':{},'pair_kernels':{},'cost':{}}
    saved={}; moment_files={}
    for cid in IDS:
        views=[records[(cid,s)] for s in range(4)]
        mask=np.concatenate([v['mask'] for v in views])
        dm=moments_dense(np.concatenate([v['tokens'] for v in views]),mask,n=8)
        sm,cov=moments_sparse(sparse.vstack([v['codes'] for v in views]).tocsr(),mask,n=8)
        if abs(cov-dm.coverage)>1e-12:raise ValueError('Dense/sparse angular support differs')
        # Native face-global references carry only four positioned observations.
        face=moments_dense(np.stack([v['scene'] for v in views]),[True]*4,n=1)
        moment_arrays={'regional_dense':dm.values,'regional_sparse':sm,
                       'scene_dense_face_reference':face.values}
        if cid==IDS[0]:
            # One exact selected input slice supports independent numerical
            # review without reopening the multi-GB source integrity path.
            selected_codes=sparse.vstack([v['codes'] for v in views]).tocsr()
            input_path=OUT/'selected_input_first_capture.npz'
            np.savez_compressed(input_path,regional_dense=np.concatenate([v['tokens'] for v in views]).astype(np.float32),
                                regional_sparse_data=selected_codes.data.astype(np.float32),
                                regional_sparse_indices=selected_codes.indices.astype(np.int32),
                                regional_sparse_indptr=selected_codes.indptr.astype(np.int32),
                                regional_sparse_shape=np.array(selected_codes.shape,np.int32),
                                exterior_mask=mask,cell_longitude=positions(8)[0],
                                cell_latitude=positions(8)[1],cell_solid_angle=positions(8)[2],
                                scene_dense=np.stack([v['scene'] for v in views]).astype(np.float16))
            fixture_meta={'schema':'step9_cache_selected_input/1','capture_id':cid,
                          'source_view_identity':[{k:v['row'][k] for k in ('global_index','image_uid','array_row','embedding_file','row_index_in_file','sample_key')} for v in views],
                          'attention':[{str(layer):{'support':v['support'].tolist(),
                                                       'labels':v['att']['labels'][(6,12,18,24).index(layer)].tolist(),
                                                       'cnt':v['att']['cnt'][(6,12,18,24).index(layer)].tolist(),
                                                       'pp':np.asarray(v['att']['pp'][(6,12,18,24).index(layer)],np.float64).tolist(),
                                                       'cls_part':np.asarray(v['att']['cls_part'][(6,12,18,24).index(layer)],np.float64).tolist()}
                                        for layer in LAYERS} for v in views],
                          'graph':[{key:v['graph'][key] for key in ('nodes','edges','relations')} for v in views],
                          'array_file':str(input_path),'array_sha256':sha(input_path)}
            meta_path=OUT/'selected_input_first_capture.json';save_json(meta_path,fixture_meta)
            result['selected_input']={'array_path':str(input_path),'array_sha256':sha(input_path),
                                      'metadata_path':str(meta_path),'metadata_sha256':sha(meta_path)}
        item={'regional_dense':flat_readout(dm.values),'regional_sparse':flat_readout(sm),
              'ordered_pattern':{'moments':'same genuine regional sparse field, retained in position-sensitive block',
                                 'content_mean':'separate sparse m=0,l=0 block'},
              'scene_dense_face_reference':flat_readout(face.values),
              'coverage':{'observed_area_fraction':dm.coverage,'admitted_cells':int(mask.sum()),
                          'unsupported_cells':int((~mask).sum())},
              'attention':{},'spatial_relationships':{}}
        for layer in LAYERS:
            ai=(6,12,18,24).index(layer)
            patch_fields=[]; att_summary=[]; graph_summary=[]
            for v in views:
                att=v['att']; labels=att['labels'][ai]
                observed=v['support'] & (labels!=255)
                counts=np.bincount(labels[observed],minlength=8)
                cls=np.asarray(att['cls_part'][ai],np.float64).mean(0)
                # This scalar field is label-permutation invariant. It retains
                # measured CLS mass and native patch support, with part mass
                # distributed within its observed part for position summary.
                field=np.zeros((1089,2),np.float64)
                field[observed,0]=1
                field[observed,1]=cls[labels[observed]]/counts[labels[observed]]
                patch_fields.append(field)
                occupied=att['cnt'][ai]>0
                pp=np.asarray(att['pp'][ai],np.float64)
                # Direct sender/receiver masses are kept with native part labels
                # only inside this face; no cross-crop part matching is asserted.
                att_summary.append({'part_count':int(occupied.sum()),'directed_mass':float(pp[np.ix_(occupied,occupied)].sum()),
                                    'cls_mass':float(np.asarray(att['cls_part'][ai],np.float64)[:,occupied].sum()),
                                    'unknown_patches':int((~observed).sum()),
                                    'directed_geometry':attention_edges(labels,observed,pp)})
                graph_summary.append(graph_readout(v['graph'],layer))
            # Part IDs are local to each face and cannot be globally equated.
            patches=np.concatenate(patch_fields)
            patchmask=np.concatenate([v['support'] & (v['att']['labels'][ai]!=255) for v in views])
            lm=moments_dense(patches,patchmask,n=33)
            moment_arrays[f'attention_patch_support_cls_L{layer}']=lm.values
            item['attention'][str(layer)]={'native_patch_support':flat_readout(lm.values[0:1]),
                'native_cls_mass':flat_readout(lm.values[1:2]),
                'within_face_values':att_summary,
                'equal_face_directed_geometry':np.mean([x['directed_geometry']['mass_weighted_endpoint_elevations_and_phase'] for x in att_summary],axis=0).tolist(),
                'cross_face_attention':'unmeasured'}
            item['spatial_relationships'][str(layer)]={'within_face_graphs':graph_summary,
                'equal_face_directed_edge_mean':np.mean([x['directed_edge_mean'] for x in graph_summary],axis=0).tolist(),
                'equal_face_depth_between_share':float(np.mean([x['depth_between_true']/x['depth_between_observed']
                                      if x['depth_between_observed'] else np.nan for x in graph_summary])),
                'cross_face_edges':'unmeasured','depth_scale':'independent monocular face depth, not stitched'}
        moment_path=OUT/f'moments_{cid}.npz'
        np.savez_compressed(moment_path,**moment_arrays)
        moment_files[str(cid)]={'path':str(moment_path),'sha256':sha(moment_path),'bytes':moment_path.stat().st_size}
        result['families'][str(cid)]=item
        saved[cid]={'dense':dm.values,'sparse':sm,'scene':face.values}
    # Fixed identity-free fixture pairs: first-second and third-fourth.
    for a,b in ((IDS[0],IDS[1]),(IDS[2],IDS[3])):
        result['pair_kernels'][f'{a}:{b}']={kind:{'K2':kernel2(saved[a][kind],saved[b][kind]),
                                                  'K3':kernel3(saved[a][kind],saved[b][kind])}
                                           for kind in ('dense','sparse','scene')}
    result['moment_files']=moment_files
    io1=io_counters()
    result['cost']={'wall_seconds':time.monotonic()-start,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    'rchar_bytes':io1['rchar']-io0['rchar'],'physical_read_bytes':io1['read_bytes']-io0['read_bytes'],
                    'output_bytes_estimate':len(json.dumps(result))}
    return result


def extract_remaining_packets() -> dict:
    """Persist only the other three raw selected captures under prior bindings."""
    start=time.monotonic(); io0=io_counters()
    pre,all_rows=checked_preflight()
    rows=[r for r in all_rows if r['capture_id']!=IDS[0]]
    if len(rows)!=12:raise ValueError('Remaining selected view count differs')
    rows_by_stem=defaultdict(list)
    for row in rows:
        stem_key=Path(row['embedding_file']).stem
        rows_by_stem[stem_key].append(row)
    records={}
    with RepresentationReader(CATALOG) as reader:
        for stem,selected in sorted(rows_by_stem.items()):
            wanted=[r['global_index'] for r in selected]
            graph=graph_tables(stem,wanted,fresh_hash=False)
            receipt=json.loads((GRAPH/'store'/f'{stem}.receipt.json').read_text())
            with PriorBoundPackedRows(GRAPH/'store'/f'{stem}.npz',sha256=receipt['npz_sha256']) as packed:
                for row in selected:
                    g=row['global_index'];catalog=reader.catalog.resolve(global_index=g)
                    if any(catalog[k]!=row[k] for k in ('image_uid','array_row','embedding_file','row_index_in_file')):
                        raise ValueError('Selected catalog identity differs')
                    prior=json.loads((FAMILY/'support/views'/f'{g}.json').read_text())
                    if prior['identity']['image_uid']!=row['image_uid'] or any(x['status']!='available' for x in prior['families'].values()):
                        raise ValueError('Prior qualified selected row differs')
                    if len(graph['scenes'][g])!=1 or graph['scenes'][g][0]['image_uid']!=row['image_uid']:
                        raise ValueError('Graph scene identity differs')
                    dense=reader.banks._region_dense(g,row['embedding_file'],row['row_index_in_file'])
                    sparse_bank=reader.banks._region_sparse(g,row['embedding_file'],row['row_index_in_file'])
                    scene=reader.banks._scene_dense(g)
                    if any(x['status']!='available' for x in (dense,sparse_bank,scene)):
                        raise ValueError('Previously qualified bank disappeared')
                    if dense['provenance']['sample_key']!=row['sample_key']:
                        raise ValueError('Regional dense sample identity differs')
                    att=packed.read_row(row['array_row'],global_index=g,
                                        fields=('labels','cls_part','pp','pp_sd','cnt','support'))
                    support=np.unpackbits(att['support'],bitorder='big')[:1089].astype(bool)
                    if int(support.sum())!=catalog['support_patches']:
                        raise ValueError('Packed native patch support differs')
                    ptr=sparse_bank['arrays']['indptr'];ids=sparse_bank['arrays']['indices'];act=sparse_bank['arrays']['values']
                    rr=[];cc=[];vv=[]
                    for cell in range(64):
                        for atom,val in zip(ids[ptr[cell]:ptr[cell+1]],act[ptr[cell]:ptr[cell+1]]):
                            rr.append(cell);cc.append(int(atom));vv.append(float(val))
                    codes=sparse.csr_matrix((vv,(rr,cc)),shape=(64,ATOM))
                    records[(row['capture_id'],row['view_in_capture'])]={
                        'row':row,'tokens':np.asarray(dense['arrays']['tokens'],np.float32),'codes':codes,
                        'mask':np.array([(int(row['E_bits_hex'],16)>>i)&1 for i in range(64)],bool),
                        'scene':np.asarray(scene['arrays']['embedding'],np.float16),'att':att,
                        'support':support,'graph':{name:graph[name][g] for name in ('nodes','edges','relations')}}
    packet_files={}
    for cid in IDS[1:]:
        views=[records[(cid,s)] for s in range(4)]
        codes=sparse.vstack([v['codes'] for v in views]).tocsr()
        path=OUT/f'selected_input_{cid}.npz'
        np.savez_compressed(path,regional_dense=np.concatenate([v['tokens'] for v in views]),
                            regional_sparse_data=codes.data.astype(np.float32),
                            regional_sparse_indices=codes.indices.astype(np.int32),
                            regional_sparse_indptr=codes.indptr.astype(np.int32),
                            regional_sparse_shape=np.array(codes.shape,np.int32),
                            exterior_mask=np.concatenate([v['mask'] for v in views]),
                            cell_longitude=positions(8)[0],cell_latitude=positions(8)[1],
                            cell_solid_angle=positions(8)[2],
                            scene_dense=np.stack([v['scene'] for v in views]))
        meta={'schema':'step9_cache_selected_input/1','capture_id':cid,
              'source_view_identity':[{k:v['row'][k] for k in ('global_index','image_uid','array_row','embedding_file','row_index_in_file','sample_key')} for v in views],
              'attention':[{str(layer):{'support':v['support'].tolist(),
                                       'labels':v['att']['labels'][(6,12,18,24).index(layer)].tolist(),
                                       'cnt':v['att']['cnt'][(6,12,18,24).index(layer)].tolist(),
                                       'pp':np.asarray(v['att']['pp'][(6,12,18,24).index(layer)],np.float64).tolist(),
                                       'cls_part':np.asarray(v['att']['cls_part'][(6,12,18,24).index(layer)],np.float64).tolist()}
                            for layer in LAYERS} for v in views],
              'graph':[{key:v['graph'][key] for key in ('nodes','edges','relations')} for v in views],
              'array_file':str(path),'array_sha256':sha(path)}
        mp=OUT/f'selected_input_{cid}.json';save_json(mp,meta)
        packet_files[str(cid)]={'array_path':str(path),'array_sha256':sha(path),
                                'metadata_path':str(mp),'metadata_sha256':sha(mp)}
    io1=io_counters()
    report={'schema':'step9_remaining_selected_packets/1','capture_ids':list(IDS[1:]),
            'source_preflight_sha256':sha(OUT/'preflight.json'),
            'integrity_mode':'prior digest + unchanged live identity; no fresh full-file hash',
            'prior_verification':'Task9 support receipts and two failed full-read attempts; second attempt passed both selected shard/store/table SHA checks before descriptor error',
            'packets':packet_files,
            'cost':{'wall_seconds':time.monotonic()-start,
                    'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    'rchar_bytes':io1['rchar']-io0['rchar'],'physical_read_bytes':io1['read_bytes']-io0['read_bytes']}}
    save_json(OUT/'remaining_packets.json',report)
    return report


def replay_capture(cid: int) -> dict:
    """Complete one retained four-view capture entirely on CPU packet inputs."""
    start=time.monotonic(); io0=io_counters()
    if cid not in IDS:raise ValueError('Capture outside frozen fixture')
    meta_path=OUT/('selected_input_first_capture.json' if cid==IDS[0] else f'selected_input_{cid}.json')
    meta=json.loads(meta_path.read_text())
    array_path=Path(meta['array_file'])
    if sha(array_path)!=meta['array_sha256'] or meta['capture_id']!=cid:
        raise ValueError('Retained selected packet differs')
    with np.load(array_path,allow_pickle=False) as z:
        dense=z['regional_dense'].astype(np.float64)
        codes=sparse.csr_matrix((z['regional_sparse_data'].astype(np.float64),
                                 z['regional_sparse_indices'],z['regional_sparse_indptr']),
                                shape=tuple(z['regional_sparse_shape']))
        mask=z['exterior_mask'].astype(bool)
        scene=z['scene_dense'].astype(np.float64)
        for name, expected in [('cell_longitude',positions(8)[0]),
                               ('cell_latitude',positions(8)[1]),
                               ('cell_solid_angle',positions(8)[2])]:
            np.testing.assert_allclose(z[name],expected,atol=1e-14,rtol=0)
    if dense.shape!=(256,1024) or codes.shape!=(256,ATOM) or mask.shape!=(256,) or scene.shape!=(4,4096):
        raise ValueError('Retained first-capture shape differs')
    dm=moments_dense(dense,mask,n=8)
    sm,cov=moments_sparse(codes,mask,n=8)
    if abs(cov-dm.coverage)>1e-12:raise ValueError('Dense/sparse coverage differs')
    face=moments_dense(scene,np.ones(4,bool),n=1)
    moment_arrays={'regional_dense':dm.values,'regional_sparse':sm,'scene_dense_face_reference':face.values}
    item={'regional_dense':flat_readout(dm.values),'regional_sparse':flat_readout(sm),
          'ordered_pattern':{'moments':'same genuine regional sparse field, retained in position-sensitive block',
                             'content_mean':'separate sparse m=0,l=0 block'},
          'scene_dense_face_reference':flat_readout(face.values),
          'coverage':{'observed_area_fraction':dm.coverage,'admitted_cells':int(mask.sum()),
                      'unsupported_cells':int((~mask).sum())},
          'attention':{},'spatial_relationships':{}}
    enum_counts={'relative_depth':defaultdict(int),'occludes':defaultdict(int),'depth_between':defaultdict(int)}
    for layer in LAYERS:
        patch_fields=[];patch_masks=[];att_summary=[];graph_summary=[]
        for face_slot in range(4):
            source=meta['attention'][face_slot][str(layer)]
            labels=np.asarray(source['labels'],np.uint8)
            support=np.asarray(source['support'],bool)
            cnt=np.asarray(source['cnt'])
            pp=np.asarray(source['pp'],np.float64)
            cls=np.asarray(source['cls_part'],np.float64)
            if labels.shape!=(1089,) or support.shape!=(1089,) or cnt.shape!=(8,) or pp.shape!=(8,8) or cls.shape!=(16,8):
                raise ValueError('Retained native attention shape differs')
            observed=support & (labels!=255)
            counts=np.bincount(labels[observed],minlength=8)
            field=np.zeros((1089,2),np.float64)
            field[observed,0]=1
            field[observed,1]=cls.mean(0)[labels[observed]]/counts[labels[observed]]
            patch_fields.append(field);patch_masks.append(observed)
            occupied=cnt>0
            att_summary.append({'part_count':int(occupied.sum()),'directed_mass':float(pp[np.ix_(occupied,occupied)].sum()),
                                'cls_mass':float(cls[:,occupied].sum()),'unknown_patches':int((~observed).sum()),
                                'directed_geometry':attention_edges(labels,observed,pp)})
            graph=meta['graph'][face_slot]
            for edge in graph['edges']:
                if edge['layer']==layer:
                    for key in ('relative_depth','occludes'):
                        enum_counts[key][str(edge[key])]+=1
            for rel in graph['relations']:
                if rel['layer']==layer:enum_counts['depth_between'][str(rel['depth_between'])]+=1
            graph_summary.append(graph_readout(graph,layer))
        lm=moments_dense(np.concatenate(patch_fields),np.concatenate(patch_masks),n=33)
        moment_arrays[f'attention_patch_support_cls_L{layer}']=lm.values
        item['attention'][str(layer)]={'native_patch_support':flat_readout(lm.values[0:1]),
            'native_cls_mass':flat_readout(lm.values[1:2]),
            'within_face_values':att_summary,
            'equal_face_directed_geometry':np.mean([x['directed_geometry']['mass_weighted_endpoint_elevations_and_phase'] for x in att_summary],axis=0).tolist(),
            'cross_face_attention':'unmeasured'}
        shares=[x['depth_between_true']/x['depth_between_observed'] if x['depth_between_observed'] else None
                for x in graph_summary]
        item['spatial_relationships'][str(layer)]={'within_face_graphs':graph_summary,
            'equal_face_directed_edge_mean':np.mean([x['directed_edge_mean'] for x in graph_summary],axis=0).tolist(),
            'equal_face_depth_between_share':float(np.mean([x for x in shares if x is not None])) if any(x is not None for x in shares) else None,
            'depth_between_face_coverage':sum(x is not None for x in shares),
            'cross_face_edges':'unmeasured','depth_scale':'independent monocular face depth, not stitched'}
    moment_path=OUT/f'moments_{cid}.npz'
    np.savez_compressed(moment_path,**moment_arrays)
    result={'schema':'step9_cache_capture_replay/1','capture_id':cid,
            'input_packet':{'arrays':str(array_path),'arrays_sha256':sha(array_path),
                            'metadata':str(meta_path),'metadata_sha256':sha(meta_path)},
            'moments':{'path':str(moment_path),'sha256':sha(moment_path),'bytes':moment_path.stat().st_size},
            'family_readout':item,'observed_enum_counts':{k:dict(v) for k,v in enum_counts.items()},
            'scope':'One actual cached four-face capture; CPU packet replay, not a landscape effect'}
    io1=io_counters()
    result['cost']={'wall_seconds':time.monotonic()-start,
                    'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    'rchar_bytes':io1['rchar']-io0['rchar'],'physical_read_bytes':io1['read_bytes']-io0['read_bytes']}
    save_json(OUT/f'capture_{cid}_replay.json',result)
    if cid==IDS[0]:save_json(OUT/'first_capture_replay.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('run','preflight','replay-first','extract-remaining','replay-all'))
    args=parser.parse_args()
    if args.operation=='preflight':
        pre,_=checked_preflight();print(json.dumps({'capture_ids':pre['capture_ids'],'source_files':len(pre['source_files'])}))
    elif args.operation=='replay-first':
        out=replay_capture(IDS[0])
        print(json.dumps({'capture_id':out['capture_id'],'families':list(out['family_readout']),
                          'cost':out['cost']}))
    elif args.operation=='extract-remaining':
        out=extract_remaining_packets()
        print(json.dumps({'capture_ids':out['capture_ids'],'cost':out['cost']}))
    elif args.operation=='replay-all':
        out=[replay_capture(cid) for cid in IDS]
        print(json.dumps({'capture_ids':[r['capture_id'] for r in out],
                          'wall_seconds':[r['cost']['wall_seconds'] for r in out]}))
    else:
        out=read_fixture();save_json(OUT/'result.json',out)
        print(json.dumps({'captures':len(out['families']),'views':out['views'],'cost':out['cost']}))


if __name__=='__main__':main()
