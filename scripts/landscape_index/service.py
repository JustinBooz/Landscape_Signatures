#!/usr/bin/env python3
"""Local consumers of the frozen national image evidence; no representation fitting."""
from __future__ import annotations
import argparse, csv, hashlib, io, json, math, mimetypes, os, re, sys, threading, time
from collections import OrderedDict
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/one_off'))
sys.path.insert(0, str(Path(__file__).parent))
from national_review_photos import load_photos, MODEL
DATA = Path('/media/jubooz/EXTERNAL_2/national_image_structure_20261014')
CACHE = Path('/media/jubooz/EXTERNAL_2/landscape_index_20261019')
CATALOG = Path.home()/'.cache/landscape-signatures/national-structure-20261013/CATALOG.json'
SCOPE = 'Exploratory recurrence in the observed supported photographs; not validated landscape types, land-area prevalence or independent confirmation.'
SELECTION = 'Fixed identity hash; first page prefers source-family and 10 km block variation with distinct captures/acquisitions. Later pages use the remaining hash order. Display selection is not a prevalence sample or an image-quality filter; missing exact photographs are retained.'


def read(path): return json.loads(Path(path).read_text())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w') as f:
        json.dump(value,f,allow_nan=False);f.flush();os.fsync(f.fileno())
    tmp.replace(path)
def signature(path):
    s=Path(path).stat();return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
def active_features(scores,thresholds):
    scores=np.asarray(scores);thresholds=np.asarray(thresholds)
    if scores.ndim!=1 or thresholds.shape!=(2,len(scores)) or not np.isfinite(scores).all() or not np.isfinite(thresholds).all():
        raise ValueError('Finite one-dimensional scores and two thresholds per axis required')
    return np.column_stack((scores<=thresholds[0],scores>=thresholds[1])).reshape(-1)
def hashes(gids):
    with np.errstate(over='ignore'):
        x=np.asarray(gids,dtype=np.uint64)+np.uint64(20261019)
        x=(x^(x>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
        x=(x^(x>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
        return x^(x>>np.uint64(31))
def select_examples(meta,rows,offset=0,limit=6):
    rows=np.asarray(rows,dtype=np.int32)
    if offset<0 or not 1<=limit<=1000: raise ValueError('Invalid example page')
    if not len(rows):return rows
    gids=meta.global_index.to_numpy()[rows]
    order=rows[np.lexsort((gids,hashes(gids)))]
    # A stable six-row opening page, independent of subsequent requested page sizes.
    caps=meta.capture_id.to_numpy();groups=meta.group_id.to_numpy();blocks=meta.block.to_numpy();families=meta.family.to_numpy()
    selected=[];used_caps=set();used_groups=set();used_blocks=set()
    def take(r):
        selected.append(int(r));used_caps.add(int(caps[r]));used_groups.add(int(groups[r]));used_blocks.add(int(blocks[r]))
    for family in sorted(set(families[rows].tolist())):
        for r in order[families[order]==family]:
            if caps[r] not in used_caps and (groups[r]<0 or groups[r] not in used_groups):take(r);break
    for r in order:
        if len(selected)>=6:break
        if caps[r] not in used_caps and (groups[r]<0 or groups[r] not in used_groups) and blocks[r] not in used_blocks:take(r)
    for r in order:
        if len(selected)>=6:break
        if caps[r] not in used_caps and (groups[r]<0 or groups[r] not in used_groups):take(r)
    rest=order[~np.isin(order,np.asarray(selected,dtype=np.int32))]
    final=np.concatenate((np.asarray(selected,dtype=np.int32),rest))
    return final[offset:offset+limit]
def compare_rates(left_counts,right_counts,left_n,right_n):
    if left_n<=0 or right_n<=0:raise ValueError('Both places need observations')
    a=np.asarray(left_counts,dtype=np.float64)/left_n;b=np.asarray(right_counts,dtype=np.float64)/right_n
    return dict(left_rate=a,right_rate=b,difference=a-b)


class Index:
    def __init__(self,data=DATA,cache=CACHE,verify_masks=True):
        started=time.monotonic();self.data=Path(data);self.cache=Path(cache);self.cache.mkdir(parents=True,exist_ok=True)
        self.lock=threading.RLock();self.photo_lock=threading.Lock();self.attribution_lock=threading.Lock();self.file_signatures={};self._members=OrderedDict();self._raw_maps=OrderedDict()
        self.complete=read(self.data/'COMPLETE.json');self.binding=read(self.data/'BINDING.json')
        if not self.complete['complete'] or self.complete['model']!=MODEL or self.binding['model']!=MODEL:raise ValueError('Wrong national generation')
        for entry in self.complete['receipts'].values():self.verify(self.data/Path(entry['path']).name,entry['sha256'])
        metadata=read(self.data/'METADATA.json');self.population=metadata;self.families=metadata['family_names']
        controls=read(self.data/'CONTROLS_COMPLETE.json');self.categories=controls['categories']
        checks=[('metadata.parquet',self.binding['metadata_sha256']),('CANDIDATE_INDEX.parquet',controls['candidates']['sha256']),('thresholds.npy',read(self.data/'INDEX_COMPLETE.json')['thresholds']['sha256']),('primary_block_counts.npy',read(self.data/'MASK_CONTROLS_COMPLETE.json')['block_counts']['sha256'])]
        for name,digest in checks:self.verify(self.data/name,digest)
        self.meta=pd.read_parquet(self.data/'metadata.parquet')
        self.gids=self.meta.global_index.to_numpy();self.tiles=read(self.data/'TILES.json');self.starts=np.array([t['start_row'] for t in self.tiles]);self.thresholds=np.load(self.data/'thresholds.npy')[1]
        if len(self.meta)!=metadata['rows'] or np.any(self.gids[1:]<=self.gids[:-1]):raise ValueError('Invalid metadata population or image order')
        if sum(t['rows'] for t in self.tiles)!=len(self.meta):raise ValueError('Tile population mismatch')
        self.pairs=read(self.data/'NOMINATIONS.json')['pairs'];self.table=pd.read_parquet(self.data/'CANDIDATE_INDEX.parquet')
        if self.table.id.tolist()!=[r['id'] for r in self.pairs]:raise ValueError('Candidate/block row order differs')
        self.features=np.asarray([p['features'] for p in self.pairs],np.int32);self.ids={p['id']:i for i,p in enumerate(self.pairs)}
        self.catalog=read(CATALOG)
        if self.catalog['provenance']['model']!=MODEL:raise ValueError('Axis vocabulary model differs')
        self.axes=self.catalog['axes'];self.blocks=np.load(self.data/'blocks.npy');self.block_counts=np.load(self.data/'primary_block_counts.npy',mmap_mode='r');self.totals=np.bincount(self.meta.block,minlength=len(self.blocks))
        derived_blocks=np.floor(self.meta[['capture_e','capture_n']].to_numpy()/10000).astype(np.int32)
        if not np.array_equal(derived_blocks,self.blocks[self.meta.block]):raise ValueError('Block geography mismatch')
        del derived_blocks
        if self.block_counts.shape!=(len(self.pairs),len(self.blocks)) or not np.array_equal(self.block_counts.sum(axis=1),self.table.joint_views):raise ValueError('Geographic counts do not match national membership')
        self.records=[]
        for r in self.table.to_dict('records'):
            r['terms_a']=self.terms(r['axis_a'],r['pole_a']);r['terms_b']=self.terms(r['axis_b'],r['pole_b']);r['new_only']=bool(r['new_nomination'] and not r['prior_pair'])
            r['search']=' '.join([r['id'],str(r['axis_a']+1),str(r['axis_b']+1),*r['terms_a'],*r['terms_b']]).casefold();self.records.append(r)
        self.geo_rates=np.asarray(self.block_counts,dtype=np.float64)/self.totals
        self.geo_norms=np.linalg.norm(self.geo_rates,axis=1)
        self.maps={}
        for t in self.tiles:
            p=self.data/'bits'/f'{t["tile"]:05d}_t1.npy';rec=read(p.parent/f'{t["tile"]:05d}.json');bound=next(a for a in rec['artifacts'] if Path(a['path']).name==p.name)
            if verify_masks:self.verify(p,bound['sha256'])
            else:self.file_signatures[str(p)]=signature(p)
            self.maps[t['tile']]=np.load(p,mmap_mode='r')
        self.saved_photos={}
        for r in read(self.data/'ILLUSTRATIONS.json')['candidates']:
            for e in r['examples']:
                for v in e['photo']['views']:self.saved_photos[v['global_index']]=v
        self.verify(CATALOG,sha(CATALOG))
        self.manifest=dict(model=MODEL,source_complete_sha256=sha(self.data/'COMPLETE.json'),catalog_sha256=sha(CATALOG),startup_seconds=time.monotonic()-started,verified_primary_masks=bool(verify_masks),population=len(self.meta),patterns=len(self.pairs),source_signatures=self.file_signatures)
        write(self.cache/'STARTUP.json',self.manifest)
        from spatial import SpatialIndex
        self.spatial=SpatialIndex(self.meta,self.cache/'spatial',dict(model=MODEL,metadata_sha256=self.binding['metadata_sha256']))
        self.reference=None;self.reference_lock=threading.Lock();self._relation_cache=OrderedDict()
        self.atom_geography=None;self.atom_geography_lock=threading.Lock()
        self.geographic_predictor=None;self.geographic_lock=threading.Lock();self._geographic_cache=OrderedDict()
        print(json.dumps({k:v for k,v in self.manifest.items() if k!='source_signatures'}),flush=True)
    def verify(self,path,digest):
        before=signature(path)
        if sha(path)!=digest or signature(path)!=before:raise ValueError('Artifact changed: '+str(path))
        self.file_signatures[str(path)]=before
    def unchanged(self,path):
        if signature(path)!=self.file_signatures[str(path)]:raise ValueError('Bound input changed; restart after checking source: '+str(path))
    def terms(self,axis,pole):return [t['term'] for t in self.axes[int(axis)][pole]['terms'][:6]]
    def validate_id(self,cid):
        if cid not in self.ids:raise KeyError('Unknown pattern ID')
        return self.ids[cid]
    def row(self,gid):
        if gid<0:raise ValueError('Invalid image ID')
        row=int(np.searchsorted(self.gids,gid))
        if row>=len(self.gids) or int(self.gids[row])!=gid:raise KeyError('Image is not in the supported canonical population')
        return row
    def metadata(self,row):
        # Column access preserves uint64 support bits; a mixed-dtype Series would round them.
        r={k:self.meta[k].iat[int(row)] for k in self.meta.columns}
        return dict(global_index=int(r['global_index']),capture_id=int(r['capture_id']),group_id=int(r['group_id']),source=self.families[int(r['family'])],source_code=int(r['source_code']),e=float(r['capture_e']),n=float(r['capture_n']),support=int(r['n_usable'])/64,n_usable=int(r['n_usable']),usable_bits_hex=f"{int(r['usable_bits']):016x}",block=int(r['block']),image_url=None)
    def block(self,b,counts=None):
        e,n=self.blocks[b]*10000+5000
        r=dict(id=int(b),e=int(e),n=int(n),views=int(self.totals[b]))
        if counts is not None:r.update(matches=int(counts[b]),rate=float(counts[b]/self.totals[b]))
        return r
    def summary(self):
        starters=[self.metadata(self.row(g)) for g in [5674608,3692970,3875807] if g in self.saved_photos]
        return dict(model=MODEL,population=self.population,patterns=len(self.records),categories=self.categories,blocks=[self.block(i) for i in range(len(self.blocks))],starter_images=starters,scope=SCOPE,capabilities=dict(existing_images=True,uploads=True,upload_compute='serialized CPU',attribution='on_demand_verified_cells',place_resolution_m=10000,viewport_geography='recorded points and display aggregation',pattern_memberships=True,nearest_image_search='262144 reference captures'),selection_rule=SELECTION)
    def viewport(self,bbox,pattern='',pixels=1000):
        members=self.member_rows(pattern) if pattern else None
        result=self.spatial.map(bbox,members,pixels)
        result.update(pattern=pattern or None,model=MODEL,source_families=self.families)
        return result
    def atom_map(self,atom,bbox,pixels=1000):
        with self.atom_geography_lock:
            if self.atom_geography is None:
                from atom_geography import AtomGeography
                self.atom_geography=AtomGeography()
            return self.atom_geography.map(atom,bbox,pixels)
    def viewport_photos(self,bbox,pattern='',offset=0,limit=12,point=None):
        if offset<0 or not 1<=limit<=24:raise ValueError('Invalid photograph page')
        rows=self.spatial.rows(bbox)
        if point is not None:
            if len(point)!=2 or not np.all(np.isfinite(point)):raise ValueError('Invalid recorded location')
            rows=rows[(self.meta.capture_e.to_numpy()[rows]==point[0])&(self.meta.capture_n.to_numpy()[rows]==point[1])]
        if pattern:rows=rows[np.isin(rows,self.member_rows(pattern),assume_unique=True)]
        # Every original photograph remains pageable, with a cheap fixed identity order.
        rows=np.sort(rows)
        return dict(total=len(rows),offset=offset,items=[self.metadata(r) for r in rows[offset:offset+limit]],selection_rule='All qualifying photographs in ascending original image ID; no quality or source filter.',bbox=list(bbox),pattern=pattern or None)
    def describe_scores(self,scores):
        x=np.asarray(scores,dtype=float);events=active_features(x,self.thresholds)
        if x.shape!=(2112,):raise ValueError('Wrong national score dimensions')
        which=np.flatnonzero(np.all(events[self.features],axis=1));profile=[]
        for a,score in enumerate(x):
            pole='high' if score>=0 else 'low'
            profile.append(dict(axis=a,axis_number=a+1,score=float(score),pole=pole,terms=self.terms(a,pole),tail_active=bool(events[2*a:2*a+2].any()),relative_magnitude=float(abs(score)/max(abs(self.thresholds[0,a]),abs(self.thresholds[1,a]),1e-12))))
        profile.sort(key=lambda r:(-r['relative_magnitude'],r['axis']))
        patterns=sorted([self.records[i] for i in which],key=lambda r:(-r['joint_views'],r['id']))
        return dict(profile=profile,patterns=patterns,pattern_count=len(patterns),model=MODEL,scope=SCOPE)
    def query_scores(self,kind,key):
        if kind=='image':
            with self.lock:return self.scores(self.row(int(key))).copy()
        if kind!='upload':raise ValueError('Unknown query type')
        value=self.uploads.state(key)
        if value['status']!='complete':raise ValueError('This photograph has no completed supported profile')
        return np.asarray(value['result']['scores'],dtype=np.float64)
    def geolocation(self,scores):
        scores=np.asarray(scores,dtype=np.float64)
        if scores.shape!=(2112,) or not np.isfinite(scores).all():raise ValueError('Invalid national geographic input')
        with self.geographic_lock:
            from geolocation import GeographicPredictor
            if self.geographic_predictor is None:self.geographic_predictor=GeographicPredictor(MODEL)
            key=hashlib.sha256(scores.tobytes()).hexdigest()
            if key not in self._geographic_cache:
                self._geographic_cache[key]=self.geographic_predictor.predict(scores)
                while len(self._geographic_cache)>8:self._geographic_cache.popitem(last=False)
            self._geographic_cache.move_to_end(key)
            return self._geographic_cache[key]
    def relationships(self,scores,bbox=None):
        if bbox is not None:
            from spatial import bounds
            bbox=bounds(bbox).tolist()
        with self.reference_lock:
            try:
                key=hashlib.sha256(np.asarray(scores,dtype=np.float64).tobytes()+json.dumps(bbox).encode()).hexdigest()
                if key in self._relation_cache:
                    self._relation_cache.move_to_end(key)
                    return self._relation_cache[key]
                from relationships import ReferenceSearch
                if self.reference is None:self.reference=ReferenceSearch(MODEL)
                result=self.reference.search(scores,bbox=bbox)
                ids={r['capture_id'] for group in result['neighbors'].values() for r in group}
                rows=np.flatnonzero(np.isin(self.meta.capture_id.to_numpy(),list(ids)))
                representatives={}
                for row in rows:
                    cid=int(self.meta.capture_id.iat[int(row)])
                    if cid not in representatives:representatives[cid]=int(self.gids[row])
                for group in result['neighbors'].values():
                    for rec in group:rec['global_index']=representatives.get(rec['capture_id'])
                output=dict(status='available',**result)
                self._relation_cache[key]=output
                if len(self._relation_cache)>16:self._relation_cache.popitem(last=False)
                return output
            except (OSError,ValueError,KeyError) as e:return dict(status='unavailable',reason=str(e))
    def patterns(self,q='',category='',sort='views',offset=0,limit=30):
        if offset<0 or not 1<=limit<=100:raise ValueError('Invalid inventory page')
        if category and category not in self.categories:raise ValueError('Unknown outcome')
        if sort not in ('views','residual','id'):raise ValueError('Unknown sort')
        query=q.casefold().strip();items=[r for r in self.records if (not query or query in r['search']) and (not category or r['category']==category)]
        key={'views':lambda r:(-r['joint_views'],r['id']),'residual':lambda r:(-r['residual'],r['id']),'id':lambda r:r['id']}[sort]
        items=sorted(items,key=key)
        return dict(total=len(items),items=items[offset:offset+limit],sort=sort)
    def pattern(self,cid):
        i=self.validate_id(cid);rec=read(self.data/'candidates'/f'{cid}.json');conditions=[]
        for axis,pole,threshold in zip(rec['axes'],rec['poles'],rec['thresholds']):conditions.append(dict(axis=axis,axis_number=axis+1,pole=pole,threshold=threshold,terms=self.terms(axis,pole)))
        shared=np.any(self.features==self.features[i,0],axis=1)|np.any(self.features==self.features[i,1],axis=1);shared[i]=False
        const=[self.records[j] for j in np.flatnonzero(shared)];const=sorted(const,key=lambda r:(-r['joint_views'],r['id']))[:8]
        cosine=self.geo_rates@self.geo_rates[i]/np.maximum(self.geo_norms*self.geo_norms[i],1e-300);cosine[i]=-1
        geo=[dict(self.records[j],geographic_similarity=float(cosine[j])) for j in np.argsort(-cosine,kind='stable')[:8]]
        return dict(record=rec,summary=self.records[i],conditions=conditions,geography=[self.block(b,self.block_counts[i]) for b in range(len(self.blocks))],related=dict(constituents=const,geography=geo),relationship_scope='Constituents share an exact signed axis. Geographic relationship is cosine of observed block-frequency vectors; neither is photograph-membership overlap or semantic equivalence.',scope=SCOPE)
    def member_rows(self,cid,role='joint'):
        i=self.validate_id(cid)
        if role not in ('joint','a_only','b_only'):raise ValueError('Unknown membership role')
        key=(cid,role)
        with self.lock:
            for t in self.tiles:self.unchanged(self.data/'bits'/f'{t["tile"]:05d}_t1.npy')
            if key in self._members:self._members.move_to_end(key);return self._members[key]
            a,b=self.features[i];out=[]
            for t in self.tiles:
                bits=self.maps[t['tile']];mask=bits[a]&bits[b] if role=='joint' else bits[a]&~bits[b] if role=='a_only' else ~bits[a]&bits[b]
                rows=np.flatnonzero(np.unpackbits(np.ascontiguousarray(mask).view(np.uint8),bitorder='little')[:t['rows']])
                if len(rows):out.append((rows+t['start_row']).astype(np.int32))
            rows=np.concatenate(out) if out else np.empty(0,np.int32)
            if role=='joint' and len(rows)!=self.records[i]['joint_views']:raise ValueError('Membership count differs from committed result')
            self._members[key]=rows
            while sum(v.nbytes for v in self._members.values())>128*1024**2 or len(self._members)>12:self._members.popitem(last=False)
            return rows
    def examples(self,cid,role='joint',offset=0,limit=6,block=None):
        if offset<0 or not 1<=limit<=24:raise ValueError('Invalid example page')
        rows=self.member_rows(cid,role)
        if block is not None:
            blocks=self.valid_blocks([block]);rows=rows[np.isin(self.meta.block.to_numpy()[rows],blocks)]
        chosen=select_examples(self.meta,rows,offset,limit)
        result=dict(total=len(rows),items=[self.metadata(r) for r in chosen],selection_rule=SELECTION,pattern=cid,role=role,offset=offset)
        return result
    def scores(self,row):
        i=int(np.searchsorted(self.starts,row,side='right')-1);t=self.tiles[i];p=self.data/'tiles'/f'{t["tile"]:05d}.npy'
        if str(p) not in self.file_signatures:self.verify(p,read(p.with_suffix('.json'))['sha256'])
        self.unchanged(p)
        if i not in self._raw_maps:
            self._raw_maps[i]=np.load(p,mmap_mode='r')
            if len(self._raw_maps)>4:self._raw_maps.popitem(last=False)[1]._mmap.close()
        else:self._raw_maps.move_to_end(i)
        return np.asarray(self._raw_maps[i][row-t['start_row']],dtype=np.float64)
    def image(self,gid):
        with self.lock:
            row=self.row(gid);x=self.scores(row);events=active_features(x,self.thresholds);which=np.flatnonzero(np.all(events[self.features],axis=1))
            profile=[]
            for a,score in enumerate(x):
                pole='high' if score>=0 else 'low';rel=abs(score)/max(abs(self.thresholds[0,a]),abs(self.thresholds[1,a]),1e-12)
                profile.append(dict(axis=a,axis_number=a+1,score=float(score),pole=pole,terms=self.terms(a,pole),tail_active=bool(events[2*a:2*a+2].any()),relative_magnitude=float(rel)))
            profile.sort(key=lambda r:(-r['relative_magnitude'],r['axis']))
            matches=sorted([self.records[i] for i in which],key=lambda r:(-r['joint_views'],r['id']))
            image=self.metadata(row)
            if gid in self.saved_photos:image['image_url']=f'/seed-photos/{gid}.jpg'
            return dict(image=image,profile=profile,patterns=matches,pattern_count=len(matches),scope=SCOPE,profile_order='Absolute stored score divided by the larger absolute 10% pole threshold; descriptive display order, not explained-variance or semantic-importance rank.',attribution=dict(status='on_demand',url=f'/api/attribution/{gid}',reason='Select one direction for verified additive retained-cell contributions. The support mask alone is not attribution.'),model=MODEL)
    def attribution(self,gid,axis):
        if not 0<=axis<len(self.axes):raise ValueError('Direction index must be 0 through 2111')
        row=self.row(gid);expected=self.metadata(row)
        if not self.attribution_lock.acquire(blocking=False):
            return dict(status='busy',reason='One bounded cell explanation is running; retry when it finishes.')
        try:
            from national_pattern_parts import explain_axis
            with self.lock:
                rows=np.flatnonzero(self.meta.capture_id.to_numpy()==expected['capture_id'])
                if not 1<=len(rows)<=4:raise ValueError('Unexpected supported capture population')
                profile=np.stack([self.scores(int(r)) for r in rows]).mean(axis=0)
                stored=float(self.scores(row)[axis])
            result=explain_axis(expected['capture_id'],axis,profile,self.cache/'attribution',threads=2)
            view=next(v for c in result['captures'] for v in c['views'] if v['global_index']==gid)
            if view['n_usable']!=expected['n_usable'] or view['usable_bits_hex']!=expected['usable_bits_hex']:
                raise ValueError('Cell explanation footprint differs from the scored image')
            values=view['cell_values'];bits=int(expected['usable_bits_hex'],16)
            if len(values)!=64 or any((value is not None)!=bool((bits>>i)&1) for i,value in enumerate(values)):
                raise ValueError('Cell positions differ from the exact retained footprint')
            cells=np.array([v for v in values if v is not None],dtype=float)
            if not np.isfinite([result['offset'],view['projection'],view['stored_projection'],view['stored_float16_rounding_bound']]).all() or view['stored_projection']!=stored or abs(view['projection']-stored)>view['stored_float16_rounding_bound']+result['validation']['stored_numeric_slack']:
                raise ValueError('Cell projection differs from the original stored score')
            if len(cells)!=expected['n_usable'] or not np.isfinite(cells).all() or abs(cells.sum()+result['offset']-view['projection'])>1e-7:
                raise ValueError('Cell contributions do not add to the exact projection')
            return dict(status='available',global_index=gid,axis=axis,axis_number=axis+1,view=view,offset=result['offset'],stored_score=stored,meaning=result['meaning'],validation=result['validation'],provenance=result['provenance'],seconds=result['seconds'],cache_hit=result['cache_hit'])
        except (FileNotFoundError,OSError,ValueError,KeyError,StopIteration) as e:
            return dict(status='unavailable',global_index=gid,axis=axis,reason='The frozen inputs or additive reconstruction could not be verified. No substitute explanation is shown.',detail=str(e))
        finally:self.attribution_lock.release()
    def photo(self,gid):
        row=self.row(gid);expected=self.metadata(row)
        with self.photo_lock:
            if gid in self.saved_photos:
                v=self.saved_photos[gid];p=self.data/'photographs/images'/f'{gid}.jpg'
                if p.is_file() and sha(p)==v['image_sha256'] and v['n_usable']==expected['n_usable'] and v['usable_bits_hex']==expected['usable_bits_hex']:
                    return dict(status='available',global_index=gid,url=f'/seed-photos/{gid}.jpg',identity_status=v['identity_status'],support_note='Model-crop retained support, not attribution.')
            try:photo=load_photos([expected['capture_id']],self.cache/'photographs')[0]
            except (FileNotFoundError,OSError,ValueError,KeyError) as e:
                return dict(status='unavailable',global_index=gid,url=None,reason='Exact local photograph recovery is unavailable; no substitute selected.',error_type=type(e).__name__)
            found=next((v for v in photo['views'] if v['global_index']==gid),None)
            if found is None:return dict(status='unavailable',global_index=gid,url=None,reason='This exact view was not recovered; other views of the capture are not substituted.')
            if found['n_usable']!=expected['n_usable'] or found['usable_bits_hex']!=expected['usable_bits_hex']:raise ValueError('Recovered view support differs from scored view')
            return dict(found,global_index=gid,status='available',support_note=photo['support_note'])
    def valid_blocks(self,blocks):
        blocks=sorted(set(map(int,blocks)))
        if not blocks or len(blocks)>len(self.blocks) or blocks[0]<0 or blocks[-1]>=len(self.blocks):raise ValueError('Select observed block IDs')
        return blocks
    def place(self,blocks):
        blocks=self.valid_blocks(blocks)
        return self._place(tuple(blocks))
    @lru_cache(maxsize=12)
    def _place(self,blocks):
        rows=np.flatnonzero(np.isin(self.meta.block.to_numpy(),blocks));n=len(rows);families=np.bincount(self.meta.family.to_numpy()[rows],minlength=len(self.families))
        counts=self.block_counts[:,blocks].sum(axis=1);order=np.argsort(-counts.astype(np.int64),kind='stable')
        return dict(blocks=[self.block(b) for b in blocks],block_ids=list(blocks),views=n,captures=int(np.unique(self.meta.capture_id.to_numpy()[rows]).size),groups=int(np.unique(self.meta.group_id.to_numpy()[rows]).size),sources=[dict(source=s,views=int(v),share=float(v/n)) for s,v in zip(self.families,families)],patterns=[dict(self.records[i],local_views=int(counts[i]),local_rate=float(counts[i]/n),national_rate=self.records[i]['joint_views']/len(self.meta)) for i in order],examples=[self.metadata(r) for r in select_examples(self.meta,rows,0,6)],scope='Union of observed 10 km LV95 blocks. Frequencies are fractions of supported photographs, not land-area prevalence. Full source composition shown; no equal-source or causal interpretation.',scale_m=10000)
    def compare(self,left,right):
        left=self.valid_blocks(left);right=self.valid_blocks(right)
        if set(left)&set(right):raise ValueError('Choose disjoint block sets for comparison')
        a=self.place(left);b=self.place(right);lc=self.block_counts[:,left].sum(axis=1);rc=self.block_counts[:,right].sum(axis=1)
        rates=compare_rates(lc,rc,a['views'],b['views']);order=np.argsort(-np.abs(rates['difference']),kind='stable')
        differences=[dict(self.records[i],left_views=int(lc[i]),right_views=int(rc[i]),left_rate=float(rates['left_rate'][i]),right_rate=float(rates['right_rate'][i]),difference=float(rates['difference'][i])) for i in order]
        return dict(left=a,right=b,differences=differences,scope='Descriptive difference in observed-image frequency (left minus right). Source, support, viewpoints and acquisition density can differ. National sensitivity checks are not local-comparison validation; no causal or new significance claim.')
    def overlap(self,left,right):
        a=self.member_rows(left);b=self.member_rows(right)
        n=int(np.intersect1d(a,b,assume_unique=True).size);union=len(a)+len(b)-n
        return dict(left=left,right=right,intersection=n,union=union,jaccard=n/union if union else None,left_fraction=n/len(a) if len(a) else None,right_fraction=n/len(b) if len(b) else None,scope='Exact overlap of individual-photograph primary-threshold memberships across the full supported population. Not semantic equivalence.')
    def contrast(self,cid,left,right):
        left=self.valid_blocks(left);right=self.valid_blocks(right)
        if set(left)&set(right):raise ValueError('Choose disjoint places')
        members=self.member_rows(cid);blocks=self.meta.block.to_numpy();strata=self.meta.stratum.to_numpy();families=self.meta.family.to_numpy()
        data=[]
        for selected in (left,right):
            rows=np.flatnonzero(np.isin(blocks,selected));matches=members[np.isin(blocks[members],selected)]
            n=np.bincount(strata[rows],minlength=self.population['strata_count']);m=np.bincount(strata[matches],minlength=self.population['strata_count'])
            views=self.meta.n_views_capture.to_numpy()
            if np.any(views[rows]<=0):raise ValueError('Invalid supported capture-view count')
            weights=1./views[rows];matched_weights=1./views[matches]
            data.append(dict(n=n,m=m,count=len(rows),matched=len(matches),capture_rate=float(matched_weights.sum()/weights.sum()),family_n=np.bincount(families[rows],minlength=len(self.families)),family_m=np.bincount(families[matches],minlength=len(self.families))))
        a,b=data;common=(a['n']>0)&(b['n']>0);weights=(a['n']+b['n'])[common].astype(float)
        standard=dict(left_rate=None,right_rate=None,difference=None,left_coverage=float(a['n'][common].sum()/a['count']),right_coverage=float(b['n'][common].sum()/b['count']),strata=int(common.sum()))
        if len(weights):
            weights/=weights.sum();ar=float(weights@(a['m'][common]/a['n'][common]));br=float(weights@(b['m'][common]/b['n'][common]));standard.update(left_rate=ar,right_rate=br,difference=ar-br)
        sources=[]
        for i,source in enumerate(self.families):
            ln,rn=int(a['family_n'][i]),int(b['family_n'][i]);lm,rm=int(a['family_m'][i]),int(b['family_m'][i])
            sources.append(dict(source=source,left_n=ln,right_n=rn,left_matches=lm,right_matches=rm,left_rate=lm/ln if ln else None,right_rate=rm/rn if rn else None))
        ar=a['matched']/a['count'];br=b['matched']/b['count']
        return dict(pattern=cid,raw=dict(left_rate=ar,right_rate=br,difference=ar-br),capture_balanced=dict(left_rate=a['capture_rate'],right_rate=b['capture_rate'],difference=a['capture_rate']-b['capture_rate']),common_strata=standard,sources=sources,scope='Descriptive sensitivity only. Capture balance weights each photograph by inverse supported views per capture. Common-source/support comparison uses pooled weights over strata observed in both places, with omitted-population coverage reported. No uncertainty, causal attribution or independent validation is implied.')


class Handler(BaseHTTPRequestHandler):
    index: Index
    def send_json(self,value,status=200,download=None):
        raw=json.dumps(value,allow_nan=False,ensure_ascii=False).encode();self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(raw)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
        if download:self.send_header('Content-Disposition',f'attachment; filename="{download}"')
        self.end_headers();self.wfile.write(raw)
    def do_GET(self):
        try:
            host=self.headers.get('Host','').split(':')[0]
            if host not in ('127.0.0.1','localhost'):return self.send_json({'error':'Local access only'},403)
            u=urlsplit(self.path);p=u.path;q=parse_qs(u.query)
            def arg(k,default=''):return q.get(k,[default])[0]
            def integer(k,default):return int(arg(k,str(default)))
            def blockarg(k):return [int(x) for x in arg(k).split(',') if x]
            def bboxarg():return [float(x) for x in arg('bbox').split(',')]
            index=self.index
            if p=='/api/summary':return self.send_json(index.summary())
            if p=='/api/map':return self.send_json(index.viewport(bboxarg(),arg('pattern'),integer('pixels',1000)))
            m=re.fullmatch(r'/api/atom/a([0-9]{1,5})/map',p)
            if m:return self.send_json(index.atom_map(int(m.group(1)),bboxarg(),integer('pixels',1000)))
            if p=='/api/map/photos':return self.send_json(index.viewport_photos(bboxarg(),arg('pattern'),integer('offset',0),integer('limit',12),[float(x) for x in arg('point').split(',')] if arg('point') else None))
            if re.fullmatch(r'/api/uploads/[0-9a-f]{32}',p):return self.send_json(index.uploads.state(p.rsplit('/',1)[1]))
            m=re.fullmatch(r'/api/(geolocation|relationships)/(image|upload)/([0-9a-f]+)',p)
            if m:
                operation,kind,key=m.groups()
                scores=index.query_scores(kind,key)
                return self.send_json(index.geolocation(scores) if operation=='geolocation' else index.relationships(scores,bboxarg() if arg('bbox') else None))
            if re.fullmatch(r'/api/relationships/[0-9]+',p):
                with index.lock:scores=index.scores(index.row(int(p.rsplit('/',1)[1]))).copy()
                return self.send_json(index.relationships(scores,bboxarg() if arg('bbox') else None))
            if p=='/api/patterns':return self.send_json(index.patterns(arg('q'),arg('category'),arg('sort','views'),integer('offset',0),integer('limit',30)))
            if p=='/api/place':return self.send_json(index.place(blockarg('blocks')))
            if p=='/api/compare':return self.send_json(index.compare(blockarg('left'),blockarg('right')))
            if p=='/api/overlap':return self.send_json(index.overlap(arg('left'),arg('right')))
            if re.fullmatch(r'/api/attribution/[0-9]+',p):return self.send_json(index.attribution(int(p.rsplit('/',1)[1]),integer('axis',0)))
            if re.fullmatch(r'/api/contrast/I[0-9]+',p):return self.send_json(index.contrast(p.rsplit('/',1)[1],blockarg('left'),blockarg('right')))
            m=re.fullmatch(r'/api/(pattern|examples|image|photo)/([A-Za-z0-9]+)',p)
            if m:
                kind,key=m.groups()
                if kind=='pattern':value=index.pattern(key)
                elif kind=='examples':value=index.examples(key,arg('role','joint'),integer('offset',0),integer('limit',6),int(arg('block')) if arg('block') else None)
                elif kind=='image':value=index.image(int(key))
                else:value=index.photo(int(key))
                return self.send_json(value)
            m=re.fullmatch(r'/api/export/(pattern|image)/(I[0-9]+|[0-9]+)',p)
            if m:
                kind,key=m.groups();value=index.pattern(key) if kind=='pattern' else index.image(int(key))
                value.update(exported_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),source_complete_sha256=index.manifest['source_complete_sha256'],model=MODEL)
                return self.send_json(value,download=f'landscape-{kind}-{key}.json')
            if p in ('/','/index.html','/app.js','/style.css','/explore.html','/explore.js','/explore.css','/geography.js','/geography.css'):
                path=Path(__file__).parent/'static'/('explore.html' if p=='/' else p.lstrip('/'))
            elif re.fullmatch(r'/uploads/[0-9a-f]{32}/preview.jpg',p):
                path=index.uploads.directory(p.split('/')[2])/'preview.jpg'
                if path.is_symlink():raise ValueError('Invalid preview path')
            elif re.fullmatch(r'/(seed-photos|photos)/[0-9]+\.jpg',p):
                name=p.rsplit('/',1)[1];path=(index.data/'photographs/images' if p.startswith('/seed-photos/') else index.cache/'photographs/images')/name
                if path.is_symlink():raise ValueError('Invalid photograph path')
            else:return self.send_json({'error':'Not found'},404)
            if not path.is_file():return self.send_json({'error':'Not found'},404)
            raw=path.read_bytes();self.send_response(200);self.send_header('Content-Type',mimetypes.guess_type(path)[0] or 'application/octet-stream');self.send_header('Content-Length',str(len(raw)));self.send_header('X-Content-Type-Options','nosniff');self.send_header('Cache-Control','no-cache');self.end_headers();self.wfile.write(raw)
        except (ValueError,KeyError) as e:self.send_json({'error':str(e)},400)
        except (BrokenPipeError,ConnectionResetError):pass
        except Exception as e:
            import traceback;traceback.print_exc();self.send_json({'error':'Evidence unavailable; inspect local service log.','error_type':type(e).__name__},503)
    def do_POST(self):
        try:
            host=self.headers.get('Host','')
            if host.split(':')[0] not in ('127.0.0.1','localhost') or self.headers.get('Origin') not in (None,'http://'+host):return self.send_json({'error':'Local same-origin requests only'},403)
            if urlsplit(self.path).path!='/api/uploads':return self.send_json({'error':'Not found'},404)
            from uploads import MAX_BYTES
            if self.headers.get('Transfer-Encoding'):raise ValueError('A fixed image content length is required')
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=MAX_BYTES:return self.send_json({'error':'Choose an image smaller than 24 MiB'},413)
            self.connection.settimeout(30)
            data=self.rfile.read(length)
            if len(data)!=length:raise ValueError('Incomplete image upload')
            return self.send_json(self.index.uploads.submit(data),202)
        except (ValueError,KeyError,OSError) as e:self.send_json({'error':str(e)},400)
    def log_message(self,fmt,*args):print(time.strftime('%H:%M:%S'),fmt%args,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=DATA);p.add_argument('--cache',type=Path,default=CACHE);p.add_argument('--port',type=int,default=8770);args=p.parse_args()
    from threadpoolctl import threadpool_limits
    args.cache.mkdir(parents=True,exist_ok=True)
    log=os.open(args.cache/'service.log',os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
    os.dup2(log,1);os.dup2(log,2);os.close(log)
    print('Initializing national Landscape Index',flush=True)
    with threadpool_limits(limits=2):
        Handler.index=Index(args.data,args.cache)
        from uploads import UploadManager
        Handler.index.uploads=UploadManager(Handler.index)
        ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
if __name__=='__main__':main()
