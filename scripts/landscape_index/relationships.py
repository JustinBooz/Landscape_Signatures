"""Bounded exact distances to the existing national reference bank (not all images)."""
from pathlib import Path
from collections import OrderedDict
import hashlib,json,time
import numpy as np
from national_review_workbench import BANK,AXES,block_distances,sha

class ReferenceSearch:
    def __init__(self,model):
        import pandas as pd
        prep=json.loads((BANK/'PREPARED.json').read_text())
        if not prep['complete'] or prep['model']!=model or prep['reference_count']!=262144:raise ValueError('Reference bank generation mismatch')
        for name in ('reference','profiles'):
            rec=prep['artifacts'][name];p=Path(rec['path'])
            if p.stat().st_size!=rec['bytes'] or sha(p)!=rec['sha256']:raise ValueError('Reference bank input changed')
        self.meta=pd.read_parquet(BANK/'reference.parquet');self.x=np.load(BANK/'profiles.npy',mmap_mode='r')
        with np.load(AXES) as a:self.V=np.asarray(a['scene_V'],np.float64)
        cache=Path.home()/'.cache/landscape-signatures/national-review-v1';r=json.loads((cache/'TRANSFORM.json').read_text())
        if r['binding']!=dict(profiles_sha256=prep['artifacts']['profiles']['sha256'],axes_sha256=sha(AXES)) or sha(cache/'configuration.npy')!=r['sha256']:raise ValueError('Reference block decomposition changed')
        self.configuration=np.load(cache/'configuration.npy',mmap_mode='r');self.ids=self.meta.capture_id.to_numpy()
        if self.x.shape!=(len(self.ids),2112) or self.configuration.shape!=(len(self.ids),64):raise ValueError('Reference bank alignment mismatch')
        self.provenance=dict(model=model,reference_captures=len(self.ids),profiles_sha256=prep['artifacts']['profiles']['sha256'],reference_sha256=prep['artifacts']['reference']['sha256'],axes_sha256=r['binding']['axes_sha256'])
        self._distances=OrderedDict()
    def search(self,q,limit=12,bbox=None):
        started=time.monotonic();q=np.asarray(q,dtype=np.float64)
        if q.shape!=(2112,) or not np.isfinite(q).all() or not 1<=limit<=50:raise ValueError('Invalid query profile')
        if bbox is not None:
            from spatial import bounds
            bbox=bounds(bbox).tolist()
        # Region selection changes eligibility, never visual distances. Cache
        # two queries to avoid rereading the profile bank for each new area.
        key=hashlib.sha256(q.tobytes()).hexdigest()
        if not hasattr(self,'_distances'):self._distances=OrderedDict()
        if key not in self._distances:
            self._distances[key]=block_distances(self.x,q,self.configuration,q@self.V[2048:,:].T)
            while len(self._distances)>2:self._distances.popitem(last=False)
        self._distances.move_to_end(key)
        full,content,configuration=self._distances[key]
        from national_review_workbench import source_family
        eligible=np.flatnonzero(np.array([source_family(int(code)) != "flickr" for code in self.meta.source_code.to_numpy()]))
        if bbox is not None:
            e=self.meta.capture_e.to_numpy()[eligible];n=self.meta.capture_n.to_numpy()[eligible]
            eligible=eligible[(e>=bbox[0])&(n>=bbox[1])&(e<bbox[2])&(n<bbox[3])]
        output={}
        from national_review_workbench import source_family
        for label,values in [('joint',full),('content',content),('configuration',configuration)]:
            selected=eligible[np.lexsort((self.ids[eligible],values[eligible]))[:limit]];items=[]
            for i in selected:
                # Column-level reads avoid integer coercion by a mixed pandas Series.
                m=lambda name:self.meta[name].iat[int(i)]
                items.append(dict(capture_id=int(m('capture_id')),e=float(m('capture_e')),n=float(m('capture_n')),source=source_family(int(m('source_code'))),supported_views=int(m('n_supported_views')),support=float(m('support_fraction')),joint_distance=float(np.sqrt(full[i])),content_distance=float(np.sqrt(content[i])),configuration_distance=float(np.sqrt(configuration[i]))))
            output[label]=items
        sources={}
        for code,n in zip(*np.unique(self.meta.source_code.to_numpy()[eligible],return_counts=True)):
            family=source_family(int(code));sources[family]=sources.get(family,0)+int(n)
        return dict(neighbors=output,provenance=self.provenance,seconds=time.monotonic()-started,geographic_scope=dict(bbox=bbox,reference_captures=int(len(eligible)),source_counts=sources,excluded_sources=['flickr'],selection='Non-Flickr reference captures in the half-open LV95 box' if bbox else 'National reference bank excluding Flickr',interpretation='An inquiry constraint, not a confirmed location or a revised geographic prediction.'),scope='Exact nearest captures within the existing 262,144-capture reference bank, restricted to the selected area when present; not all national photographs. Reference profiles average supported views per capture; the query is one photograph. Distances measure the representation, not semantic equivalence.',distance='Separate Euclidean distances in original unwhitened content2048 and configuration64 blocks, recovered through the released orthogonal rotation; block scales differ.')
