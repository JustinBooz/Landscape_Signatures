"""Candidate-only official STL polygon join; no primary radius or buffer selection.

Actual execution needs a separately frozen, corrected funnel file and its SHA. Its
role/view intersection is checked independently against integer track codes.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import stat
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pyogrio
import pyproj
import shapely
from pyproj import CRS, Transformer
from shapely.geometry import Point
from shapely.ops import transform
from shapely.strtree import STRtree
from shapely.validation import explain_validity

ROOT = Path(__file__).resolve().parents[3]
BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_repeat_overlap_20261228')
POLY = ROOT/'geodata/STL/landschaftstypologie_extracted/Shape/Landschaftstypologie_Schweiz'
FROZEN_FUNNEL = BASE/'next_metadata_scope/funnel/corrected_v1/run/all_edges.jsonl.gz'
FROZEN_FUNNEL_SHA = '53a55dafade91f935e82a6bcfb7e9a3c57d3d4c857f1b59381e1354459b9f625'
FROZEN_FUNNEL_COMPLETION_SHA = '8135bec2268277d919370aed7cb57e68d59da4622e7ab0a27c56e7f285375dcf'
INPUT = {
    'eligible_metadata.npz': (BASE/'actual_stream_v1_operation/run/eligible_metadata.npz', 40410906,
                              '865bdad8261bc6a9ce876125f526840225bceba38637aca4841c4373467465a2'),
    'candidate_edges.npy': (BASE/'shared_support_actual_v1_operation/run/candidate_edges.npy', 602020,
                            '120ec627e0a1b2ba575e76d14b96f7388840515cfdaf22304ec7d34c16dd6f38'),
    'candidate_edge_roles.parquet': (BASE/'candidate_roles_actual_v1_operation/run/candidate_edge_roles.parquet', 165547,
                                     '06ed98d02ad76da187e7f464c7889b889d6c116809ba39947a1bde25c4f85df5'),
    'candidate_endpoints.parquet': (BASE/'candidate_roles_actual_v1_operation/run/candidate_endpoints.parquet', 149056,
                                    'a2099cc2d5b77d199b3766e298127bc257dc9bfc75ae15605352b6ed2888afb5'),
}
POLY_INPUT = {'.shp':(2518372,'ed3e1e1390d97246bf256eea78defd962a17777afc52394d2dbbc66a1ef13e17'),
              '.shx':(3748,'dfd7b92d4b153e80fcf5b8b391ee9bad174f2a13567ff38948baea39857f9525'),
              '.dbf':(165066,'322b79822c23c114052e6ff8bf1947ba3263071e908ffb0821e107b0faebe3aa'),
              '.prj':(467,'3f1c2ed42e93ed4dd07ec5dc835719a9e53392290cbb2aad6f38ff0b0170c137')}
BUFFERS = (0, 1000, 2500, 5000, 10000, 20000)
MAX_READ = 112*1024*1024  # reserve 16 MiB of proposed 128 MiB for independent review
MAX_OUTPUT = 15*1024*1024  # reserve 1 MiB of proposed 16 MiB for independent review


def require(ok, message):
    if not ok: raise RuntimeError(message)


def canon(x): return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)


class Meter:
    def __init__(self): self.file_read=0; self.array_read=0; self.output=0
    def read(self, path, size=None, expected=None):
        path=Path(path)
        s=path.stat(follow_symlinks=False)
        require(stat.S_ISREG(s.st_mode) and not path.is_symlink(),f'nonregular input: {path}')
        if size is not None: require(s.st_size==size,f'input size changed: {path}')
        b=path.read_bytes(); self.file_read+=len(b); self.check()
        h=hashlib.sha256(b).hexdigest()
        if expected is not None: require(h==expected,f'input hash changed: {path}')
        return b,h
    def array(self, a): self.array_read+=a.nbytes; self.check(); return a
    def check(self):
        require(self.file_read+self.array_read<=MAX_READ,'logical read cap exceeded')
        require(self.output<=MAX_OUTPUT,'output cap exceeded')


def select_coordinates(blob, candidate_ids, meter):
    """Select exact int64 candidate IDs from sorted national capsule, no rounding."""
    ids=np.asarray(candidate_ids, dtype=np.int64)
    require(len(ids)==6633 or len(ids)<100,'candidate endpoint cardinality mismatch')
    require(len(np.unique(ids))==len(ids),'duplicate candidate endpoint ID')
    with np.load(io.BytesIO(blob),allow_pickle=False) as z:
        require(all(k in z.files for k in ('id','e','n')),'capsule coordinate keys missing')
        src_id=meter.array(z['id']); e=meter.array(z['e']); n=meter.array(z['n'])
    require(src_id.dtype==np.dtype('<i8') and e.dtype==np.dtype('<f8') and n.dtype==np.dtype('<f8'),'capsule coordinate dtype mismatch')
    require(len(src_id)==len(e)==len(n)==878456 or len(src_id)<100,'capsule coordinate length mismatch')
    require(np.all(src_id[1:]>src_id[:-1]),'capsule IDs not strictly sorted')
    pos=np.searchsorted(src_id,ids)
    require(np.all(pos<len(src_id)),'candidate endpoint absent from capsule')
    require(np.array_equal(src_id[pos],ids),'candidate endpoint absent from capsule')
    xy=np.column_stack((e[pos],n[pos]))
    require(np.isfinite(xy).all(),'candidate coordinate nonfinite')
    return {int(cid):(float(x),float(y)) for cid,(x,y) in zip(ids,xy)}


def polygon_records(gdf, source_geometries=None):
    """Keep valid polygons and explicit invalid source/transformed metadata."""
    require('TYP_NR' in gdf and 'ROW_ID' in gdf and 'geometry' in gdf,'official polygon schema missing')
    if source_geometries is None: source_geometries=list(gdf.geometry)
    require(len(source_geometries)==len(gdf),'source/transformed polygon count mismatch')
    valid=[]; invalid=[]
    for i,row in gdf.reset_index(drop=True).iterrows():
        geom=row.geometry; source=source_geometries[i]
        require(geom is not None and not geom.is_empty and source is not None and not source.is_empty,
                f'empty polygon feature {i}; no repair')
        require(not isinstance(row.TYP_NR,float) or math.isfinite(row.TYP_NR),f'nonfinite type {i}')
        p={'feature_index':int(i),'row_id':int(row.ROW_ID),'type_nr':int(row.TYP_NR)}
        if source.is_valid and geom.is_valid:
            valid.append({**p,'geometry':geom})
        else:
            invalid.append({**p,'source_valid':bool(source.is_valid),
              'source_reason':explain_validity(source),'transformed_valid':bool(geom.is_valid),
              'transformed_reason':explain_validity(geom),'bounds_2056':[float(x) for x in geom.bounds]})
    return valid,invalid


def assign_types(coordinates, polygons, invalid_polygons=()):
    """Intersects includes boundaries; distinct types, not polygon count, determine uniqueness."""
    geometries=[p['geometry'] for p in polygons]
    tree=STRtree(geometries)
    out={}
    for cid,(e,n) in coordinates.items():
        hits=[]
        for j in sorted(map(int,tree.query(Point(e,n),predicate='intersects'))):
            p=polygons[j]
            hits.append({'feature_index':p['feature_index'],'row_id':p['row_id'],'type_nr':p['type_nr']})
        types=sorted({h['type_nr'] for h in hits})
        unresolved=[{k:p[k] for k in ('feature_index','row_id','type_nr')}
                    for p in invalid_polygons if p['bounds_2056'][0]<=e<=p['bounds_2056'][2]
                    and p['bounds_2056'][1]<=n<=p['bounds_2056'][3]]
        status=('unresolved_invalid_polygon' if unresolved else
                ('unique' if len(types)==1 else ('no_match' if not types else 'multiple_distinct_types')))
        out[int(cid)]={'capture_id':int(cid),'e':float(e),'n':float(n),'polygon_hits':hits,
                       'distinct_type_ids':types,'invalid_bbox_candidates':unresolved,
                       'unique_type_id':types[0] if status=='unique' else None,'type_status':status}
    return out


def edge_types(edges, roles, endpoints, funnel=None):
    require(len(edges)==len(roles),'edge/role count mismatch')
    require(len(endpoints)==6633 or len(endpoints)<100,'endpoint count mismatch')
    if funnel is not None: require(len(funnel)==len(edges),'funnel edge count mismatch')
    result=[]
    for i,(edge,role) in enumerate(zip(edges,roles)):
        a,b=int(edge['id_a']),int(edge['id_b'])
        require(a==int(role['id_a']) and b==int(role['id_b']),f'edge/role ID mismatch {i}')
        for field in ('distance_m','seq_a','seq_b','creator_id'):
            if field in edge.dtype.names:
                equal=(float(edge[field])==float(role[field])) if field=='distance_m' else (int(edge[field])==int(role[field]))
                require(field in role and equal,
                        f'edge/role {field} mismatch {i}')
        require(a in endpoints and b in endpoints,f'missing endpoint type {i}')
        ea,eb=endpoints[a],endpoints[b]
        ta,tb=ea['unique_type_id'],eb['unique_type_id']
        rec={'edge_index':i,'id_a':a,'id_b':b,'distance_m':float(edge['distance_m']),
             'type_status_a':ea['type_status'],'type_status_b':eb['type_status'],
             'type_a':ta,'type_b':tb,'same_unique_type':ta is not None and ta==tb,
             'radius_5m':float(edge['distance_m'])<=5,'radius_10m':float(edge['distance_m'])<=10,
             'radius_20m':float(edge['distance_m'])<=20}
        if funnel is None:
            rec['scope_status']='unrun_no_frozen_corrected_funnel'
        else:
            f=funnel[i]
            require((a,b)==(int(f['id_a']),int(f['id_b'])) and float(edge['distance_m'])==float(f['distance_m']),f'funnel identity mismatch {i}')
            fit=int(role['capture_track_a'])==0 and int(role['capture_track_b'])==0
            train=role['territory_role_a']=='train' and role['territory_role_b']=='train'
            group=bool(role['group_all_in_train_a']) and bool(role['group_all_in_train_b'])
            known=not bool(role['group_unknown_member_coordinate_a']) and not bool(role['group_unknown_member_coordinate_b'])
            four=bool(f['four_views_native_exact_both'])
            scope=fit and train and group and known and four
            require(scope==bool(f['measured_intersection']) and fit==bool(f['train_track_both']),f'corrected funnel scope mismatch {i}')
            da,db=role['group_min_dist_reserved_m_a'],role['group_min_dist_reserved_m_b']
            finite=da is not None and db is not None and math.isfinite(float(da)) and math.isfinite(float(db))
            require(not scope or finite,f'nonfinite in-scope group distance {i}')
            rec['scope_status']='measured_fit_train_group_four_view'
            rec['in_scope']=scope
            rec['reserved_distance_status']=('available_in_scope' if scope else
                                             ('available_out_of_scope' if finite else 'unavailable_out_of_scope'))
            rec['strict_buffer_pass']={str(v):(bool(float(da)>v and float(db)>v) if scope else None) for v in BUFFERS}
        result.append(rec)
    return result


def summarize(rows, endpoints, with_funnel):
    s={'edges':len(rows),'endpoints':len(endpoints),'type_status_counts':dict(Counter(x['type_status'] for x in endpoints.values())),
       'scope_status':'measured' if with_funnel else 'unrun_no_frozen_corrected_funnel',
       'b_geo_status':'unselected_descriptive_buffer_grid','radii':{}}
    for radius in (5,10,20):
        rr=[x for x in rows if x[f'radius_{radius}m']]
        entry={'edges':len(rr),'same_unique_type':sum(x['same_unique_type'] for x in rr),
               'both_unique_type':sum(x['type_a'] is not None and x['type_b'] is not None for x in rr)}
        if with_funnel:
            entry['in_scope']=sum(x['in_scope'] for x in rr)
            entry['reserved_distance_status_counts']=dict(Counter(x['reserved_distance_status'] for x in rr))
            entry['strict_buffer_pass']={str(b):sum(x['strict_buffer_pass'][str(b)] is True for x in rr) for b in BUFFERS}
            entry['same_unique_type_strict_buffer_pass']={str(b):sum(x['same_unique_type'] and x['strict_buffer_pass'][str(b)] is True for x in rr) for b in BUFFERS}
        s['radii'][str(radius)]=entry
    return s


def actual(output, funnel_path, funnel_sha):
    start=time.monotonic(); meter=Meter(); out=Path(output)
    require(Path(funnel_path)==FROZEN_FUNNEL and funnel_sha==FROZEN_FUNNEL_SHA,
            'only root-frozen corrected funnel path and SHA accepted')
    require(not out.exists(),'output path exists');out.mkdir(parents=True)
    bound={};raw={}
    for name,(path,size,digest) in INPUT.items():
        raw[name],found=meter.read(path,size,digest);bound[name]={'sha256':found,'bytes':size}
    for suffix,(size,digest) in POLY_INPUT.items():
        _,found=meter.read(str(POLY)+suffix,size,digest);bound['official_polygon'+suffix]={'sha256':found,'bytes':size}
    for name,path,key in [('capsule',BASE/'actual_stream_v1_operation/run/completion.json','capsule_sha256'),
                          ('roles',BASE/'candidate_roles_actual_v1_operation/run/completion.json','output_sha256'),
                          ('edges',BASE/'shared_support_actual_v1_operation/run/completion.json','output_sha256')]:
        b,h=meter.read(path);bound[name+'_completion']={'sha256':h,'bytes':len(b)}
        obj=json.loads(b)
        expected=INPUT['eligible_metadata.npz'][2] if name=='capsule' else INPUT['candidate_edge_roles.parquet' if name=='roles' else 'candidate_edges.npy'][2]
        found=obj[key] if name=='capsule' else obj[key]['candidate_edge_roles.parquet' if name=='roles' else 'candidate_edges.npy']
        require(found==expected,f'{name} completion binding mismatch')
    fcb,fch=meter.read(FROZEN_FUNNEL.parent/'completion.json',expected=FROZEN_FUNNEL_COMPLETION_SHA)
    require(json.loads(fcb)['output_sha256']['all_edges.jsonl.gz']==FROZEN_FUNNEL_SHA,
            'corrected funnel completion binding mismatch')
    bound['corrected_funnel_completion']={'sha256':fch,'bytes':len(fcb)}
    role=pq.read_table(io.BytesIO(raw['candidate_edge_roles.parquet'])).to_pylist()
    ep_rows=pq.read_table(io.BytesIO(raw['candidate_endpoints.parquet']),columns=['capture_id']).to_pylist()
    ids=np.array([r['capture_id'] for r in ep_rows],dtype=np.int64)
    coordinates=select_coordinates(raw['eligible_metadata.npz'],ids,meter)
    edges=np.load(io.BytesIO(raw['candidate_edges.npy']),allow_pickle=False)
    require(len(edges)==13675,'edge count changed')
    info=pyogrio.read_info(str(POLY)+'.shp')
    require(CRS.from_user_input(info['crs'])==CRS.from_epsg(21781) and 'TYP_NR' in info['fields'] and int(info['features'])==456,'official polygon header mismatch')
    gdf=pyogrio.read_dataframe(str(POLY)+'.shp',columns=['ROW_ID','TYP_NR'])
    # Charge one full bundle each for read_info and read_dataframe in addition
    # to the exact hash pass; GDAL's internal seek/read count is opaque.
    meter.file_read+=2*sum(x[0] for x in POLY_INPUT.values());meter.check()
    require(CRS.from_user_input(gdf.crs)==CRS.from_epsg(21781),'polygon CRS changed')
    tf=Transformer.from_crs(21781,2056,always_xy=True)
    source_geometries=list(gdf.geometry)
    gdf['geometry']=[transform(tf.transform,g) for g in gdf.geometry]
    polygons,invalid=polygon_records(gdf,source_geometries)
    require(len(polygons)+len(invalid)==456,'polygon feature count changed')
    require(len(invalid)==1 and invalid[0]['feature_index']==233 and invalid[0]['row_id']==234
            and invalid[0]['type_nr']==26 and not invalid[0]['source_valid']
            and not invalid[0]['transformed_valid'],'invalid polygon diagnostic changed')
    endpoints=assign_types(coordinates,polygons,invalid)
    fb,fh=meter.read(funnel_path,expected=funnel_sha)
    bound['corrected_funnel']={'sha256':fh,'bytes':len(fb)}
    with gzip.GzipFile(fileobj=io.BytesIO(fb),mode='rb') as gz: decoded=gz.read()
    meter.array_read+=len(decoded);meter.check()
    funnel=[json.loads(x) for x in decoded.splitlines()]
    rows=edge_types(edges,role,endpoints,funnel)
    summary=summarize(rows,endpoints,True)
    summary['polygon_provenance']={'source_crs':'EPSG:21781','target_crs':'EPSG:2056',
      'transformer_definition':tf.definition,'transformer_description':tf.description,
      'pyproj_version':pyproj.__version__,'proj_version':pyproj.proj_version_str,
      'pyogrio_version':pyogrio.__version__,'shapely_version':shapely.__version__,
      'invalid_polygons':invalid,'valid_polygon_count':len(polygons),
      'invalid_bbox_affected_capture_count':sum(x['type_status']=='unresolved_invalid_polygon' for x in endpoints.values())}
    require([summary['radii'][str(b)]['edges'] for b in (5,10,20)]==[1213,4372,13675],'nested radius closure mismatch')
    for filename,items in [('endpoints.jsonl.gz',[endpoints[k] for k in sorted(endpoints)]),('edges.jsonl.gz',rows)]:
        with (out/filename).open('wb') as dest:
            with gzip.GzipFile(fileobj=dest,mode='wb',filename='',mtime=0,compresslevel=6) as gz:
                for item in items: gz.write((canon(item)+'\n').encode())
        meter.output+=(out/filename).stat().st_size;meter.check()
    sb=(canon(summary)+'\n').encode();require(meter.output+len(sb)<=MAX_OUTPUT,'summary cap exceeded')
    (out/'summary.json').write_bytes(sb);meter.output+=len(sb)
    outputs={}
    for filename in ('endpoints.jsonl.gz','edges.jsonl.gz','summary.json'):
        b,h=meter.read(out/filename);outputs[filename]={'sha256':h,'bytes':len(b)}
    complete={'schema':'repeat_candidate_official_type_join_v1','input_bindings':bound,'output_bindings':outputs,
              'file_read_bytes_including_readback':meter.file_read,'npz_array_and_funnel_decoded_bytes':meter.array_read,
              'logical_read_bytes':meter.file_read+meter.array_read,'output_bytes_before_completion':meter.output,
              'wall_seconds_before_completion':time.monotonic()-start,'no_outcome_or_feature_access':True,
              'b_geo_unselected':True,'no_matching_or_primary_radius':True}
    cb=(canon(complete)+'\n').encode();require(meter.output+len(cb)<=MAX_OUTPUT,'completion cap exceeded')
    (out/'completion.json').write_bytes(cb)
    print(canon({'summary':summary,'completion':str(out/'completion.json')}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--corrected-funnel',required=True)
    p.add_argument('--corrected-funnel-sha256',required=True);a=p.parse_args()
    require(len(a.corrected_funnel_sha256)==64,'corrected funnel SHA required')
    actual(a.output,a.corrected_funnel,a.corrected_funnel_sha256)
