"""Read-only local family atlas; one reference query at a time, never all-pairs."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading
import time
from urllib.parse import urlparse, parse_qs

import numpy as np
import pandas as pd

from biel_family_query import invariant_distances, scalar_contexts

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_panorama_graph_20261230')
RADII = [5,10,25,50,100,200,400,800,1600,3200]


def clean(x):
    if isinstance(x, dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, np.generic): x=x.item()
    if isinstance(x, float) and not math.isfinite(x): return None
    return x


class Atlas:
    def __init__(self, root=ROOT):
        self.root=Path(root); self.full=self.root/'family_map/full'
        self.manifest=json.loads((self.full/'manifest.json').read_text())
        if self.manifest['status']!='complete': raise ValueError('Incomplete family bank')
        self.parents=pd.read_parquet(self.full/'parent_index.parquet')
        if self.parents.parent_key.duplicated().any(): raise ValueError('Duplicate bank identities')
        self.index={p:i for i,p in enumerate(self.parents.parent_key)}
        run=self.root/'additive_map/run_2bb722c4d9739fc3'
        self.obs=pd.read_parquet(run/'observations.parquet').set_index('parent_key').loc[self.parents.parent_key].reset_index()
        if len(self.obs)!=2600 or set(self.index)!=set(self.obs.parent_key): raise ValueError('Cohort identity differs')
        self.targets=self.obs.loc[self.obs.core].sort_values('parent_key').reset_index(drop=True)
        self.ti=np.array([self.index[p] for p in self.targets.parent_key])
        target_lookup={p:i for i,p in enumerate(self.targets.parent_key)}
        rel=pd.read_parquet(run/'relations.parquet',columns=['target_parent','contributor_parent','euclidean_original_m','network_projection_m'])
        self.rt=rel.target_parent.map(target_lookup).to_numpy(np.int64)
        self.rc=rel.contributor_parent.map(self.index).to_numpy(np.int64)
        self.re=rel.euclidean_original_m.to_numpy(np.float64)
        self.rn=rel.network_projection_m.to_numpy(np.float64)
        self.references=json.loads((self.root/'family_map/references.json').read_text())
        self.banks={n:np.load(self.full/(n+'_moments.npy'),mmap_mode='r') for n in ('dense','sparse','attention')}
        # Stream the source receipts; the UI needs support and relation counts,
        # not millions of nested source/attention scalar objects in RAM.
        self.local=[]
        with (self.full/'local.jsonl').open() as stream:
            for line in stream:
                row=json.loads(line)
                self.local.append(dict(parent_key=row['parent_key'],support=row['support'],
                                       face_local=[dict(relations=f['relations']) for f in row['face_local']]))
        if [x['parent_key'] for x in self.local]!=self.parents.parent_key.tolist(): raise ValueError('Local scalar order differs')
        self.cache=OrderedDict(); self.lock=threading.Lock()
        geo=json.loads((self.root/'additive_map/map_geometry/map_network.json').read_text())
        self.lines=geo if isinstance(geo,list) else geo['lines']

    def metadata(self):
        fields=['parent_key','x','y','campaign_key','attachment_status','offset_m','historical_quality']
        return dict(targets=self.targets[fields].to_dict('records'),
                    observations=self.obs[['x','y']].to_numpy(),lines=self.lines,radii=RADII,
                    references=self.references,
                    initial_view=dict(x=float(self.targets.x.mean()),y=float(self.targets.y.mean()),span=5600))

    def relationship(self, block):
        allowed={'touch_yes':('touch_counts','1'), 'depth_ordered':('depth_counts',('0','1')),
                 'occlusion_directed':('occlusion_counts',('0','1'))}
        if block not in allowed: raise ValueError('Unknown relationship component')
        key, positive=allowed[block];positive=(positive,) if isinstance(positive,str) else positive
        values=np.full(len(self.local),np.nan); denom=np.zeros(len(values),np.int32); unknown=np.zeros(len(values),np.int32)
        absent=np.zeros(len(values),np.int32); indeterminate=np.zeros(len(values),np.int32)
        for i,record in enumerate(self.local):
            counts={}
            for face in record['face_local']:
                relation=face['relations']
                for k,n in relation[key].items(): counts[k]=counts.get(k,0)+n
                absent[i]+=relation['pairs_total']-relation['pairs_present']
            # Indeterminate/undetermined remain observed categories. Unknown -1
            # and absent pairs are separately recorded, never silently negative.
            n=sum(v for k,v in counts.items() if k!='-1'); denom[i]=n;unknown[i]=counts.get('-1',0)
            indeterminate[i]=counts.get('2' if key=='depth_counts' else '3',0) if key!='touch_counts' else 0
            if n: values[i]=sum(counts.get(k,0) for k in positive)/n
        return values,dict(known_pairs=denom,unknown_pairs=unknown,absent_pairs=absent,indeterminate_pairs=indeterminate)

    def query(self, reference, family, block, normalization='raw', layer=12):
        if reference not in self.index: raise ValueError('Unknown reference')
        if family not in ('dense','sparse','attention','relationship'): raise ValueError('Unknown family')
        if normalization not in ('raw','unit'): raise ValueError('Unknown normalization')
        key=(reference,family,block,normalization,layer)
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key);return self.cache[key]
            start=time.monotonic();q=self.index[reference]
            if family=='relationship':
                if normalization!='raw': raise ValueError('Relationship rates have no unit-kernel normalization')
                values,terms=self.relationship(block)
                label='Observed within-face relationship fraction; no reference distance'
            else:
                bank=self.banks[family]
                if family=='attention':
                    if layer not in (6,12,18,24): raise ValueError('Unknown attention layer')
                    bank=bank[:,(6,12,18,24).index(layer)]
                terms=invariant_distances(bank,q,block,return_terms=True)
                values=terms['distance' if normalization=='raw' else 'unit_distance']
                label='Squared distance to selected reference' + ('; unit-normalized sensitivity' if normalization=='unit' else '; native units')
            contexts=scalar_contexts(values,self.rt,self.rc,self.re,self.rn,len(self.targets),RADII)
            qc=self.obs.iloc[q]
            near=np.hypot(self.targets.x.to_numpy()-qc.x,self.targets.y.to_numpy()-qc.y)<=10
            result=clean(dict(reference=reference,family=family,block=block,normalization=normalization,layer=layer,
                             label=label,local=values[self.ti],terms={k:v[self.ti] for k,v in terms.items()},
                             context=contexts,reference_campaign=qc.campaign_key,
                             same_campaign=(self.targets.campaign_key==qc.campaign_key).to_numpy(),
                             within_10m=near,local_support=[self.local[i]['support'] for i in self.ti],
                             seconds=time.monotonic()-start))
            self.cache[key]=result
            while len(self.cache)>4:self.cache.popitem(last=False)
            return result

    def neighbours(self,target,radius):
        if target<0 or target>=len(self.targets) or radius not in RADII:raise ValueError('Invalid context')
        mask=self.rt==target;e=mask&(self.re<=radius);n=mask&np.isfinite(self.rn)&(self.rn<=radius)
        ids=self.rc[n];campaign=self.targets.iloc[target].campaign_key
        return dict(network=ids.tolist(),euclidean=self.rc[e].tolist(),
                    same_campaign_share=float(np.mean(self.obs.iloc[ids].campaign_key==campaign)) if len(ids) else None)


def serve(root,port):
    atlas=Atlas(root);html=Path(__file__).with_name('biel_family_map.html').read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url=urlparse(self.path);args={k:v[-1] for k,v in parse_qs(url.query).items()}
            try:
                if url.path=='/':body=html;kind='text/html; charset=utf-8'
                else:
                    if url.path=='/data':value=atlas.metadata()
                    elif url.path=='/query':value=atlas.query(args['reference'],args['family'],args['block'],args.get('normalization','raw'),int(args.get('layer',12)))
                    elif url.path=='/neighbours':value=atlas.neighbours(int(args['target']),int(args['radius']))
                    else:self.send_error(404);return
                    body=json.dumps(clean(value),separators=(',',':'),allow_nan=False).encode();kind='application/json'
                self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            except (KeyError,ValueError,ArithmeticError) as exc:self.send_error(400,str(exc))
        def log_message(self,fmt,*args):print(fmt%args,flush=True)
    print(f'Biel family atlas http://127.0.0.1:{port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=ROOT);ap.add_argument('--port',type=int,default=8771)
    args=ap.parse_args();serve(args.root,args.port)
