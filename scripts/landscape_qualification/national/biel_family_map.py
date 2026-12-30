"""Selected-source Biel five-family positional fixture; no model inference.

The full cohort may use the same parent-streaming interface after an independent
fixture check. This command deliberately defaults to the first two parents.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import resource
import time
import zipfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse

from scripts.landscape_qualification.city.panorama_cache_readout import local_rays, kernel2, kernel3

REPO = Path(__file__).resolve().parents[3]
BASE = Path('/media/jubooz/EXTERNAL_2/cloud_biel_full_20261005_bundle_copy')
BRIDGE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_panorama_graph_20261230/operator_comparison/content_bridge')
DEFAULT_OUT = BRIDGE.parent.parent / 'family_map/fixture'
FULL_OUT = BRIDGE.parent.parent / 'family_map/full'
SLOTS = ('0_180.img1', '90_270.img1', '0_180.img2', '90_270.img2')
FIELDS = ('al_q', 'al_s', 'biel_atom_ids', 'biel_atom_values', 'support33',
          'labels', 'pp_heads', 'cls_part_heads')
DERIVED = ('global_index', 'e_cell', 'pos', 'part_labels', 'camera',
           'pair_a', 'pair_b', 'rel_depth', 'rel_occl', 'rel_touch', 'pair_attention')
DICT_SIZE = 32768
BAND = math.atan(1 / math.sqrt(2))
DECLARED_AREA = 4 * math.pi / math.sqrt(3)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')


def atomic_json(path, value):
    path=Path(path)
    tmp=path.with_name('.'+path.name+f'.{os.getpid()}.tmp')
    save_json(tmp,value)
    os.replace(tmp,path)


def file_identity(path):
    s = Path(path).stat()
    return dict(path=str(Path(path).resolve()), bytes=s.st_size, device=s.st_dev,
                inode=s.st_ino, mtime_ns=s.st_mtime_ns)


def check_identity(path, prior):
    if file_identity(path) != prior:
        raise ValueError('source file changed during selected-member read: ' + str(path))


def selected_members(path, row, fields):
    """Read exact .npy members; ZipFile.read verifies each selected member CRC."""
    identity = file_identity(path)
    arrays = {}
    receipts = []
    with zipfile.ZipFile(path) as z:
        for field in fields:
            name = f'{row}/{field}.npy'
            info = z.getinfo(name)
            data = z.read(info)
            arrays[field] = np.load(io.BytesIO(data), allow_pickle=False)
            receipts.append(dict(member=name, bytes=info.file_size,
                                 compressed_bytes=info.compress_size, crc32=info.CRC))
    check_identity(path, identity)
    return arrays, dict(file=identity, selected_members=receipts,
                        verification='selected member CRC and before/after file identity; unchanged bundle manifest')


def geometry33():
    phi, lat, area = local_rays(33)
    # An independent direct equation using producer Equi2Pers center indexing.
    row, col = np.divmod(np.arange(1089), 33)
    px = (col + .5) * 518 / 33 - .5
    py = (row + .5) * 518 / 33 - .5
    u, v = (px - 259) / 259, (py - 259) / 259
    direct_phi = np.arctan2(-u, np.ones_like(u))
    direct_lat = np.arctan2(-v, np.sqrt(1 + u*u))
    err = max(float(np.max(np.abs(phi-direct_phi))), float(np.max(np.abs(lat-direct_lat))))
    if err > 2e-14 or abs(4*area.sum()-DECLARED_AREA) > 1e-10:
        raise ValueError('33-grid producer-equation geometry mismatch')
    return np.concatenate([phi + k*np.pi/2 for k in range(4)]), np.tile(lat,4), np.tile(area,4), err


def moment_basis(phi, lat, weight, observed):
    active = np.asarray(observed, bool) & np.isfinite(weight) & (weight > 0)
    total = float(weight[active].sum())
    if not 0 < total <= DECLARED_AREA*(1+1e-10):
        raise ValueError('invalid observed angular area')
    z = np.sin(lat[active])
    horizontal = np.cos(lat[active]) * np.exp(-1j*phi[active])
    basis = np.empty((int(active.sum()), 9), np.complex128)
    for ell in range(3):
        leg = np.polynomial.legendre.Legendre.basis(ell)(z)
        for m in range(3):
            basis[:,3*ell+m] = weight[active] * leg * horizontal**m / total
    return active, basis, total


def sparse_codes(ids, values, active):
    ids = np.asarray(ids, np.int32).reshape(-1,64)
    vals = np.asarray(values, np.float16).reshape(-1,64).astype(np.float32)
    if ids.shape != vals.shape or ids.shape[0] != len(active):
        raise ValueError('sparse code shape mismatch')
    if not np.isfinite(vals).all() or np.any(vals < 0):
        raise ValueError('invalid sparse activation')
    positive = vals > 0
    if np.any(positive & ((ids < 0) | (ids >= DICT_SIZE))):
        raise ValueError('invalid active atom ID')
    for a, v in zip(ids[active], positive[active]):
        used = a[v]
        if len(used) != len(np.unique(used)):
            raise ValueError('duplicate positive atom ID within patch')
    rows, ranks = np.nonzero(positive & active[:,None])
    return sparse.csr_matrix((vals[rows,ranks], (rows,ids[rows,ranks])),
                             shape=(len(active), DICT_SIZE), dtype=np.float32)


def moments_for_parent(faces, phi, lat, area):
    support = np.concatenate([np.asarray(x['support33'],np.float32).reshape(-1) for x in faces])
    e = np.concatenate([np.asarray(x['e_cell'],bool).reshape(-1) for x in faces])
    if not np.array_equal(e, support >= .5):
        raise ValueError('derived E mask differs from support33 threshold')
    if not np.isfinite(support).all() or np.any((support < 0) | (support > 1+1e-5)):
        raise ValueError('invalid support33 fraction')
    weight = area * np.clip(support,0,1)
    active,basis,total = moment_basis(phi,lat,weight,e)
    dense = np.concatenate([np.asarray(x['al_q'],np.int8).astype(np.float32) *
                            np.asarray(x['al_s'],np.float16).astype(np.float32)[:,None] for x in faces])
    if dense.shape != (4356,1024) or not np.isfinite(dense[active]).all():
        raise ValueError('invalid aligned dense field')
    dm = (dense[active].astype(np.float64).T @ basis).reshape(1024,3,3)
    ids = np.concatenate([x['biel_atom_ids'] for x in faces])
    vals = np.concatenate([x['biel_atom_values'] for x in faces])
    codes = sparse_codes(ids,vals,active)
    sm = np.asarray(codes[active].T @ basis).reshape(DICT_SIZE,3,3)
    if not np.isfinite(dm).all() or not np.isfinite(sm).all():
        raise ValueError('nonfinite local moments')
    return dm,sm,dict(admitted_cells=int(active.sum()), support_area_sr=total,
                      coverage_declared_band=total/DECLARED_AREA,
                      positive_atom_assignments=int(codes.nnz),
                      face_admitted_cells=[int(np.asarray(x['e_cell'],bool).sum()) for x in faces])


def attention_and_relations(faces, phi, lat, area):
    """Layer-local part summaries; no native patch or cross-face attention claim."""
    result=[]
    for slot,x in enumerate(faces):
        labels=np.asarray(x['labels'])
        if labels.shape != (4,1089):
            raise ValueError('teacher labels shape differs')
        derived=np.asarray(x['part_labels'])
        if not np.array_equal(np.where(labels[1]==255,-1,labels[1]),derived):
            raise ValueError('derived layer12 part labels differ')
        support=np.asarray(x['support33'])
        patch_area=area[slot*1089:(slot+1)*1089]*support
        patch_phi=phi[slot*1089:(slot+1)*1089]
        patch_lat=lat[slot*1089:(slot+1)*1089]
        support_moment=np.zeros((3,3),np.complex128)
        zs=np.sin(patch_lat); hs=np.cos(patch_lat)*np.exp(-1j*patch_phi)
        for ell in range(3):
            leg=np.polynomial.legendre.Legendre.basis(ell)(zs)
            for m in range(3):
                support_moment[ell,m]=np.dot(patch_area,leg*hs**m)/DECLARED_AREA
        layers=[]; layer12_centroids=None
        for li,L in enumerate((6,12,18,24)):
            lab=np.where(labels[li]==255,-1,labels[li]).astype(np.int16)
            if np.any((lab < -1) | (lab > 7)):
                raise ValueError('invalid part labels')
            measured=np.asarray(x['cls_part_heads'][li],np.float64)
            pp=np.asarray(x['pp_heads'][li],np.float64)
            if measured.shape != (16,8) or pp.shape != (16,8,8) or not np.isfinite(measured).all() or not np.isfinite(pp).all():
                raise ValueError('invalid part attention')
            cent=[]; masses=[]; counts=[]
            for p in range(8):
                take=(lab==p) & (patch_area>0)
                counts.append(int(take.sum()))
                masses.append(float(patch_area[take].sum()))
                if take.any():
                    zz=np.sum(patch_area[take]*np.exp(1j*patch_phi[take]))
                    cent.append((float(np.angle(zz)),float(np.average(patch_lat[take],weights=patch_area[take]))))
                else:cent.append(None)
            if L==12:layer12_centroids=cent
            # Distribute measured CLS-to-part mass within each part according to
            # admitted angular area. This is explicitly a declared distribution.
            cls=np.zeros((16,3,3),np.complex128)
            for p,c in enumerate(cent):
                if c is None:continue
                take=(lab==p)&(patch_area>0)
                local=patch_area[take]/patch_area[take].sum()
                z=np.sin(patch_lat[take]); h=np.cos(patch_lat[take])*np.exp(-1j*patch_phi[take])
                for ell in range(3):
                    leg=np.polynomial.legendre.Legendre.basis(ell)(z)
                    for m in range(3):
                        cls[:,ell,m] += measured[:,p] * np.dot(local,leg*h**m)
            occupied=np.array([c is not None for c in cent]); edges=[]
            for a in range(8):
                for b in range(8):
                    if a==b or not (occupied[a] and occupied[b]):continue
                    delta=cent[b][0]-cent[a][0]
                    edges.append((a,b,float(np.mean(pp[:,a,b])),float(np.cos(delta)),float(np.sin(delta))))
            layers.append(dict(layer=L,part_counts=counts,part_angular_areas_sr=masses,
                               cls_mass_by_head=measured.sum(1).tolist(),
                               cls_part_distributed_moments_real=cls.real.tolist(),
                               cls_part_distributed_moments_imag=cls.imag.tolist(),
                               directed_part_edges=edges,head_count=16,
                               cross_face_attention='unmeasured'))
        pa=np.asarray(x['pair_a'],np.int64);pb=np.asarray(x['pair_b'],np.int64)
        rd=np.asarray(x['rel_depth'],np.int64);oc=np.asarray(x['rel_occl'],np.int64)
        tc=np.asarray(x['rel_touch'],np.int64);att=np.asarray(x['pair_attention'],np.float64)
        if any(z.shape!=(56,) for z in (pa,pb,rd,oc,tc,att)) or np.any((pa<0)|(pa>7)|(pb<0)|(pb>7)|(pa==pb)):
            raise ValueError('invalid ordered part relationship shape')
        if np.any((rd < -1)|(rd > 2)) or np.any((oc < -1)|(oc > 3)) or np.any((tc < -1)|(tc > 1)):
            raise ValueError('invalid relationship enum')
        present=np.isfinite(att)
        geometry=[]
        for j in np.flatnonzero(present):
            a,b=int(pa[j]),int(pb[j])
            if layer12_centroids[a] is None or layer12_centroids[b] is None:
                raise ValueError('present relationship lacks its layer12 part centroid')
            delta=layer12_centroids[b][0]-layer12_centroids[a][0]
            geometry.append((j,float(np.cos(delta)),float(np.sin(delta))))
        geom_index=np.array([g[0] for g in geometry],np.int64)
        cos_delta=np.array([g[1] for g in geometry],np.float64)
        sin_delta=np.array([g[2] for g in geometry],np.float64)
        depth_valid=rd[geom_index]>=0
        oc_valid=oc[geom_index]>=0
        depth_sign=np.where(rd[geom_index]==0,1,np.where(rd[geom_index]==1,-1,0))
        oc_sign=np.where(oc[geom_index]==0,1,np.where(oc[geom_index]==1,-1,0))
        relation=dict(layer=12,pairs_total=56,pairs_present=int(present.sum()),
                      depth_counts={str(k):int(np.sum(rd[present]==k)) for k in (-1,0,1,2)},
                      occlusion_counts={str(k):int(np.sum(oc[present]==k)) for k in (-1,0,1,2,3)},
                      touch_counts={str(k):int(np.sum(tc[present]==k)) for k in (-1,0,1)},
                      attention_mean=float(att[present].mean()) if present.any() else None,
                      cos_delta_mean=float(cos_delta.mean()) if len(cos_delta) else None,
                      sin_delta_mean=float(sin_delta.mean()) if len(sin_delta) else None,
                      attention_x_cos_delta_mean=float(np.mean(att[geom_index]*cos_delta)) if len(cos_delta) else None,
                      attention_x_sin_delta_mean=float(np.mean(att[geom_index]*sin_delta)) if len(sin_delta) else None,
                      depth_order_x_sin_delta_mean=float(np.mean(depth_sign[depth_valid]*sin_delta[depth_valid])) if depth_valid.any() else None,
                      occlusion_order_x_sin_delta_mean=float(np.mean(oc_sign[oc_valid]*sin_delta[oc_valid])) if oc_valid.any() else None,
                      depth_order_geometry_denominator=int(depth_valid.sum()),
                      occlusion_order_geometry_denominator=int(oc_valid.sum()),
                      depth_label={'-1':'unknown','0':'a_nearer','1':'b_nearer','2':'indeterminate'},
                      occlusion_label={'-1':'unknown','0':'a_occludes_b','1':'b_occludes_a','2':'none','3':'undetermined'},
                      touch_label={'-1':'unknown','0':'no','1':'yes'},
                      cross_face_edges='unmeasured')
        result.append(dict(face_slot=slot,
                           attention_support_moments_real=support_moment.real.tolist(),
                           attention_support_moments_imag=support_moment.imag.tolist(),
                           attention_support_area_sr=float(patch_area.sum()),
                           layers=layers,relations=relation))
    return result


def kernel_distances(a,b):
    d2=kernel2(a,a)+kernel2(b,b)-2*kernel2(a,b)
    d3=kernel3(a,a)+kernel3(b,b)-2*kernel3(a,b)
    for value in (d2,d3):
        if value < -1e-7*max(1,abs(kernel2(a,a)),abs(kernel2(b,b))):
            raise ValueError('negative invariant kernel distance beyond tolerance')
    return max(0.,d2),max(0.,d3)


def compact_local(face_local):
    """Keep raw per-face mass/support and separate relation components."""
    cls=np.empty((4,4,16,3,3),np.complex128)
    support=np.empty((4,3,3),np.complex128)
    faces=[]
    for fi,face in enumerate(face_local):
        support[fi]=np.asarray(face['attention_support_moments_real'])+1j*np.asarray(face['attention_support_moments_imag'])
        layer_records=[]
        for li,layer in enumerate(face['layers']):
            cls[fi,li]=np.asarray(layer['cls_part_distributed_moments_real'])+1j*np.asarray(layer['cls_part_distributed_moments_imag'])
            edges=np.asarray(layer['directed_part_edges'],np.float64)
            layer_records.append(dict(layer=layer['layer'],part_counts=layer['part_counts'],
                                      part_angular_areas_sr=layer['part_angular_areas_sr'],
                                      cls_mass_by_head=layer['cls_mass_by_head'],
                                      directed_part_edge_count=len(edges),
                                      directed_part_mass_sum=float(edges[:,2].sum()) if len(edges) else 0.,
                                      directed_part_mass_x_cos_sum=float(np.dot(edges[:,2],edges[:,3])) if len(edges) else 0.,
                                      directed_part_mass_x_sin_sum=float(np.dot(edges[:,2],edges[:,4])) if len(edges) else 0.,
                                      cross_face_attention='unmeasured'))
        faces.append(dict(face_slot=fi,attention_support_area_sr=face['attention_support_area_sr'],
                          layers=layer_records,relations=face['relations']))
    # Four source faces are separate view-normalized attention measurements.
    # Equal-face mean is explicit, while raw face masses remain in the record.
    return cls.mean(axis=0),support.sum(axis=0),faces


def source_binding():
    route=BRIDGE/'candidate_routes.parquet';binding=BRIDGE/'positioned_binding.json'
    contract=REPO/'v2/biel_family_mapping_contract_20261230.md'
    bound=json.loads(binding.read_text());bundle=json.loads((BASE/'manifest.json').read_text())
    if bound['status']!='complete' or bundle['status']!='complete' or bundle['rows']!=278751:
        raise ValueError('incomplete source binding')
    if sha(route)!=bound['candidate_routes_sha256']:
        raise ValueError('route hash differs')
    return dict(binding_sha256=sha(binding),route_sha256=sha(route),
                bundle_manifest_sha256=sha(BASE/'manifest.json'),assets_sha256=bundle['assets_sha256'],
                contract_sha256=sha(contract),adapter_sha256=sha(Path(__file__)),
                google_producer_sha256=sha(REPO/'scripts/archive_ingestion/reproject_fix.py'),
                teacher_core_sha256=sha(REPO/'scripts/cloud/biel/teacher_core.py'),
                teacher_adapter_sha256=sha(REPO/'scripts/cloud/biel/teacher_adapter.py'))


def route_parents():
    table=pq.read_table(BRIDGE/'candidate_routes.parquet').to_pylist()
    grouped=defaultdict(list)
    for r in table:grouped[r['parent_key']].append(r)
    if len(grouped)!=2600 or len(table)!=10400:
        raise ValueError('route population differs from frozen 2600/10400')
    for key,rows in grouped.items():
        rows.sort(key=lambda r:r['face_slot'])
        if [r['face_slot'] for r in rows]!=[0,1,2,3] or len({r['global_index'] for r in rows})!=4:
            raise ValueError('four distinct ordered faces required: '+key)
        if len({r['region'] for r in rows})!=1:
            raise ValueError('parent region differs across faces')
    return grouped


def read_parent(rows,mem):
    faces=[];receipts=[]
    expected=np.stack([np.arange(1089)//33,np.arange(1089)%33],1)/(33-1)
    for r in rows:
        path=BASE/r['teacher_relpath']
        z,receipt=selected_members(path,int(r['archive_row']),FIELDS)
        ix=int(r['global_index'])
        if int(mem['global_index'][ix])!=ix:raise ValueError('derived row identity differs')
        x={**z,**{name:np.asarray(mem[name][ix]).copy() for name in DERIVED}}
        if x['al_q'].shape!=(1089,1024) or x['al_s'].shape!=(1089,) or x['biel_atom_ids'].shape!=(1089,64) or x['biel_atom_values'].shape!=(1089,64):
            raise ValueError('teacher field shape differs')
        camera=x['camera']
        if not (np.isclose(camera[0],1) and np.isclose(camera[1],.5)
                and np.isclose(camera[3],3/8) and np.isclose(camera[5],1)):
            raise ValueError('camera does not bind known Google 90-degree level crop')
        if not np.allclose(x['pos'],expected,rtol=0,atol=1e-7):
            raise ValueError('derived pos differs from normalized row/col grid')
        faces.append(x)
        receipts.append(dict(face_slot=int(r['face_slot']),slot_name=SLOTS[int(r['face_slot'])],
                             observation_id=r['observation_id'],global_index=ix,
                             archive_row=int(r['archive_row']),archive=receipt,
                             camera=camera.tolist()))
    return faces,receipts


def run_full(out=FULL_OUT):
    """Resumable parent-streaming extraction. Caller must enter the memory gate."""
    start=time.monotonic();out=Path(out)
    binding=source_binding();groups=route_parents();parents=sorted(groups)
    phi,lat,area,geometry_error=geometry33()
    mem={name:np.load(BASE/'derived'/f'{name}.npy',mmap_mode='r',allow_pickle=False) for name in DERIVED}
    shapes=dict(dense=(2600,1024,3,3),sparse=(2600,DICT_SIZE,3,3),
                attention=(2600,4,16,3,3),support=(2600,3,3))
    bank_names={k:k+'_moments.npy' for k in shapes}
    state_path=out/'state.json';local_path=out/'local.jsonl';done_path=out/'done.npy'
    if (out/'manifest.json').exists():
        raise ValueError('complete immutable full extraction already exists')
    if not state_path.exists():
        if out.exists() and any(out.iterdir()):raise ValueError('unrecognized full output directory')
        out.mkdir(parents=True,exist_ok=True)
        index=pa.table(dict(parent_index=np.arange(2600,dtype=np.int32),parent_key=parents,
                            provider=['google']*2600,region=[groups[p][0]['region'] for p in parents],
                            face_observation_ids_json=[json.dumps([r['observation_id'] for r in groups[p]]) for p in parents],
                            source_headers_present=[True]*2600,quality_uncertain=[True]*2600))
        pq.write_table(index,out/'parent_index.parquet')
        for k,shape in shapes.items():
            arr=np.lib.format.open_memmap(out/bank_names[k],mode='w+',dtype=np.complex128,shape=shape)
            arr.flush();del arr
        done=np.lib.format.open_memmap(done_path,mode='w+',dtype=bool,shape=(2600,))
        done[:]=False;done.flush();del done
        local_path.touch()
        state=dict(schema='biel_family_full_state/1',status='running',binding=binding,
                   completed=0,local_offset=0,selected_member_logical_bytes=0,
                   derived_selected_row_logical_bytes=0,attempts=1,
                   started_utc=datetime.now(timezone.utc).isoformat(),
                   geometry_error_rad=geometry_error)
        atomic_json(state_path,state)
    else:
        state=json.loads(state_path.read_text())
        if state['schema']!='biel_family_full_state/1' or state['binding']!=binding:
            raise ValueError('full extraction binding differs on resume')
        state['attempts']+=1
        atomic_json(state_path,state)
    completed=int(state['completed'])
    done=np.load(done_path,mmap_mode='r+',allow_pickle=False)
    if len(done)!=2600 or not done[:completed].all():raise ValueError('done prefix differs')
    done[completed:]=False;done.flush()
    with local_path.open('r+b') as f:f.truncate(int(state['local_offset']))
    banks={k:np.load(out/name,mmap_mode='r+',allow_pickle=False) for k,name in bank_names.items()}
    for k,shape in shapes.items():
        if banks[k].shape!=shape or banks[k].dtype!=np.complex128:raise ValueError('bank shape/precision differs: '+k)
    for i in range(completed,2600):
        p=parents[i];faces,receipts=read_parent(groups[p],mem)
        dm,sm,support= moments_for_parent(faces,phi,lat,area)
        face_local=attention_and_relations(faces,phi,lat,area)
        cls,support_mom,_=compact_local(face_local)
        banks['dense'][i]=dm;banks['sparse'][i]=sm
        banks['attention'][i]=cls;banks['support'][i]=support_mom
        for bank in banks.values():bank.flush()
        row_digest=hashlib.sha256(b''.join(np.ascontiguousarray(v).tobytes() for v in (dm,sm,cls,support_mom))).hexdigest()
        rec=dict(parent_index=i,parent_key=p,region=groups[p][0]['region'],support=support,
                 dense_self_k2=kernel2(dm,dm),dense_self_k3=kernel3(dm,dm),
                 sparse_self_k2=kernel2(sm,sm),sparse_self_k3=kernel3(sm,sm),
                 attention_equal_face_mean=True,attention_support_panorama_sum=True,
                 face_local=face_local,source_faces=receipts,row_sha256=row_digest)
        line=(json.dumps(rec,sort_keys=True,allow_nan=False)+'\n').encode()
        with local_path.open('ab') as f:
            f.write(line);f.flush();os.fsync(f.fileno())
            offset=f.tell()
        done[i]=True;done.flush()
        state['completed']=i+1;state['local_offset']=offset
        state['selected_member_logical_bytes']+=sum(m['bytes'] for r in receipts for m in r['archive']['selected_members'])
        state['derived_selected_row_logical_bytes']+=sum(np.asarray(mem[k][int(r['global_index'])]).nbytes for k in DERIVED for r in groups[p])
        state['runtime_seconds_last_attempt']=time.monotonic()-start
        state['max_rss_kib_last_attempt']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        atomic_json(state_path,state)
        if (i+1)%100==0 or i+1==2600:
            print(json.dumps(dict(completed=i+1,total=2600,elapsed_seconds=time.monotonic()-start)),flush=True)
    for bank in banks.values():bank.flush()
    if not done.all():raise ValueError('incomplete done mask')
    state['status']='complete';atomic_json(state_path,state)
    outputs={name:dict(bytes=(out/name).stat().st_size,sha256=None,
                       integrity='per-parent row SHA-256 in local.jsonl; no second full bank scan')
             for name in bank_names.values()}
    for name in ('parent_index.parquet','local.jsonl','done.npy','state.json'):
        q=out/name;outputs[name]=dict(bytes=q.stat().st_size,sha256=sha(q))
    manifest=dict(schema='biel_family_full/1',status='complete',created_utc=datetime.now(timezone.utc).isoformat(),
                  binding=binding,parent_count=2600,face_count=10400,parents_sha256=hashlib.sha256('\n'.join(parents).encode()).hexdigest(),
                  source_field_precision={'al_q':'int8','al_s':'float16','biel_atom_values':'float16','moments':'complex128'},
                  bank_shapes={k:list(v) for k,v in shapes.items()},
                  geometry=dict(producer='Equi2Pers 518x518 fov_x90, roll/pitch zero',slot_names=SLOTS,
                                relative_yaw_degrees=[0,90,180,270],absolute_heading='unbound',
                                center_ray_max_abs_error_rad=geometry_error,declared_band_area_sr=DECLARED_AREA,
                                old_pixel_rerender='not_checked'),
                  selected_member_logical_bytes=state['selected_member_logical_bytes'],
                  derived_selected_row_logical_bytes=state['derived_selected_row_logical_bytes'],
                  attempts=state['attempts'],last_attempt_seconds=time.monotonic()-start,
                  max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  outputs=outputs,new_inference=False,new_training=False,
                  caveats=['K2/K3 configuration is conditional on four-view crop phase and angular support',
                           'part-distributed CLS is declared within-part distribution, not native patch attention',
                           'no cross-face attention/relations or absolute heading',
                           'camera student variant code may be unknown despite known 90-degree FOV',
                           'no photograph-grounded interpretation or transfer validation'])
    atomic_json(out/'manifest.json',manifest)
    return manifest


def run(out=DEFAULT_OUT, n_parents=2):
    if n_parents != 2:
        raise ValueError('this retained fixture is fixed to the first two parents; full cohort requires a streaming bank pass')
    start=time.monotonic();out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    route=BRIDGE/'candidate_routes.parquet';binding=BRIDGE/'positioned_binding.json'
    contract=REPO/'v2/biel_family_mapping_contract_20261230.md'
    bound=json.loads(binding.read_text());bundle=json.loads((BASE/'manifest.json').read_text())
    if bound['status']!='complete' or bundle['status']!='complete' or bundle['rows']!=278751:
        raise ValueError('incomplete source binding')
    if sha(route)!=bound['candidate_routes_sha256']:
        raise ValueError('route hash differs')
    table=pq.read_table(route).to_pydict();rows=[dict(zip(table,item)) for item in zip(*table.values())]
    parents=sorted(set(r['parent_key'] for r in rows))[:n_parents]
    if len(parents)!=n_parents:raise ValueError('too few parents')
    selected=sorted((r for r in rows if r['parent_key'] in parents),key=lambda r:(r['parent_key'],r['face_slot']))
    if len(selected)!=4*n_parents or len(set(r['global_index'] for r in selected))!=len(selected):
        raise ValueError('parent/face route invalid')
    phi,lat,area,geometry_error=geometry33()
    mem={name:np.load(BASE/'derived'/f'{name}.npy',mmap_mode='r',allow_pickle=False) for name in DERIVED}
    source=[];packet=defaultdict(list);faces_by_parent=defaultdict(list)
    for r in selected:
        path=BASE/r['teacher_relpath'];z,receipt=selected_members(path,int(r['archive_row']),FIELDS)
        ix=int(r['global_index'])
        if int(mem['global_index'][ix])!=ix:raise ValueError('derived row identity differs')
        x={**z,**{name:np.asarray(mem[name][ix]).copy() for name in DERIVED}}
        if x['al_q'].shape!=(1089,1024) or x['al_s'].shape!=(1089,) or x['biel_atom_ids'].shape!=(1089,64) or x['biel_atom_values'].shape!=(1089,64):
            raise ValueError('teacher field shape differs')
        if int(r['face_slot'])!=len(faces_by_parent[r['parent_key']]):raise ValueError('face order differs')
        if not (np.isclose(x['camera'][0],1) and np.isclose(x['camera'][1],.5) and np.isclose(x['camera'][3],3/8) and np.isclose(x['camera'][5],1)):
            raise ValueError('camera does not bind known Google 90-degree level crop')
        expected=np.stack([np.arange(1089)//33,np.arange(1089)%33],1)/(33-1)
        if not np.allclose(x['pos'],expected,rtol=0,atol=1e-7):
            raise ValueError('derived pos is not normalized row/col grid')
        for name,value in x.items():packet[name].append(value)
        faces_by_parent[r['parent_key']].append(x)
        source.append(dict(parent_key=r['parent_key'],face_slot=int(r['face_slot']),slot_name=SLOTS[int(r['face_slot'])],
                           observation_id=r['observation_id'],global_index=ix,archive_row=int(r['archive_row']),
                           archive=receipt,camera=x['camera'].tolist()))
    np.savez_compressed(out/'raw_packet.npz',**{k:np.stack(v) for k,v in packet.items()})
    local=[];moments={}
    for p in parents:
        dm,sm,support=moments_for_parent(faces_by_parent[p],phi,lat,area)
        moments[p]=(dm,sm)
        fname=f'moments_{parents.index(p)}.npz'
        np.savez_compressed(out/fname,dense=dm,sparse=sm)
        local.append(dict(parent_key=p,moment_file=fname,support=support,
                          dense_self_k2=kernel2(dm,dm),dense_self_k3=kernel3(dm,dm),
                          sparse_self_k2=kernel2(sm,sm),sparse_self_k3=kernel3(sm,sm),
                          face_local=attention_and_relations(faces_by_parent[p],phi,lat,area)))
    save_json(out/'local.json',local)
    a,b=(moments[p] for p in parents)
    pair=dict(parents=parents,
              dense_content_sq=float(np.sum(np.abs(a[0][:,:,0]-b[0][:,:,0])**2)),
              sparse_content_sq=float(np.sum(np.abs(a[1][:,:,0]-b[1][:,:,0])**2)),
              dense_configuration_k2_k3_sq=kernel_distances(a[0],b[0]),
              sparse_configuration_k2_k3_sq=kernel_distances(a[1],b[1]))
    save_json(out/'pair.json',pair)
    outputs={q.name:dict(bytes=q.stat().st_size,sha256=sha(q)) for q in out.iterdir() if q.is_file()}
    manifest=dict(schema='biel_family_fixture/1',status='complete',created_utc=datetime.now(timezone.utc).isoformat(),
                  parent_count=n_parents,face_count=len(selected),parents=parents,
                  source=dict(binding_sha256=sha(binding),route_sha256=sha(route),bundle_manifest_sha256=sha(BASE/'manifest.json'),
                              assets_sha256=bundle['assets_sha256'],contract_sha256=sha(contract),
                              adapter_sha256=sha(Path(__file__)),
                              google_producer_sha256=sha(REPO/'scripts/archive_ingestion/reproject_fix.py'),
                              teacher_core_sha256=sha(REPO/'scripts/cloud/biel/teacher_core.py'),
                              teacher_adapter_sha256=sha(REPO/'scripts/cloud/biel/teacher_adapter.py')),
                  geometry=dict(producer='Equi2Pers 518x518 fov_x90, roll/pitch zero',slot_names=SLOTS,
                                slot_yaw_degrees=[0,90,180,270],absolute_heading='unbound',
                                center_ray_max_abs_error_rad=geometry_error,declared_area_sr=DECLARED_AREA,
                                old_pixel_rerender='not_checked'),
                  source_faces=source,outputs=outputs,
                  selected_member_logical_bytes=sum(m['bytes'] for r in source for m in r['archive']['selected_members']),
                  derived_selected_row_logical_bytes=sum(sum(np.asarray(mem[k][int(r['global_index'])]).nbytes for k in DERIVED) for r in selected),
                  source_feature_values_read=True,new_inference=False,new_training=False,
                  runtime_seconds=time.monotonic()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  unresolved=['source per-face emitted metadata not separately rebound to route; camera FOV known but variant code -1/3 means unknown in student encoding',
                              'old retained Google pixels not rerendered',
                              'part-distributed CLS is a declared approximation, not patch attention',
                              'no cross-face attention or spatial edges',
                              'no photograph-grounded atom names or cross-domain dictionary equivalence'])
    save_json(out/'manifest.json',manifest)
    return manifest


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=DEFAULT_OUT)
    ap.add_argument('--parents',type=int,default=2)
    ap.add_argument('--full',action='store_true',help='full fixed cohort; caller owns memory-gated admission')
    a=ap.parse_args()
    result=run_full(FULL_OUT if a.output==DEFAULT_OUT else a.output) if a.full else run(a.output,a.parents)
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_faces','outputs')},indent=2))
