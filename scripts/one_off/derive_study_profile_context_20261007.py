#!/usr/bin/env python3
"""Bounded CPU consumer of explicitly supplied frozen-release profiles; never fits a model.

Manifest paths: visual_profiles_npy, coordinates_npy, weights_npy, axis_scale_npy,
ids_parquet (reference_id, group_id, source), release_receipt; axis_ids and
release_id are required. Optional geographic_profiles_npy and uncertainty_ref.
The caller must attest release_status=qualified_frozen; this consumer records,
but cannot independently confer, scientific qualification.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
import complete_environment_metadata_20261007 as storage

class Profiles:
    def __init__(self,x,xy,weights,axis_scale,metadata,block=2048):
        self.x=x;self.xy=np.asarray(xy);self.w=np.asarray(weights);self.scale=np.asarray(axis_scale);self.metadata=metadata;self.block=block
        if x.ndim!=2 or self.xy.shape!=(len(x),2) or self.w.shape!=(len(x),) or self.scale.shape!=(x.shape[1],) or len(metadata)!=len(x):raise ValueError('Aligned profiles, coordinates, weights, metadata and axis scales required')
        if not np.isfinite(self.scale).all() or (self.scale<=0).any() or not np.isfinite(self.w).all() or (self.w<0).any():raise ValueError('Invalid weights or axis scales')
        if metadata.reference_id.duplicated().any():raise ValueError('Duplicate reference IDs')
        self.valid=np.isfinite(self.xy).all(axis=1)&(self.w>0)
        for start in range(0,len(x),block):self.valid[start:start+block]&=np.isfinite(x[start:start+block]).all(axis=1)
        self.eligible=np.flatnonzero(self.valid);self.tree=cKDTree(self.xy[self.eligible])
        self.located=np.flatnonzero(np.isfinite(self.xy).all(axis=1));self.observation_tree=cKDTree(self.xy[self.located])
    def measure(self,index,radius,exclusion):
        if radius<=0 or exclusion<0 or not np.isfinite([radius,exclusion]).all():raise ValueError('Invalid spatial parameters')
        i=int(index)
        if i<0 or i>=len(self.x) or not self.valid[i]:raise ValueError('Query must be an eligible release record')
        ids=self.eligible[self.tree.query_ball_point(self.xy[i],radius)]
        total=0.;first=np.zeros(self.x.shape[1],float)
        for start in range(0,len(ids),self.block):
            j=ids[start:start+self.block];v=np.asarray(self.x[j],dtype=float)/self.scale;w=self.w[j];total+=w.sum();first+=np.sum(v*w[:,None],axis=0)
        mean=first/total;variance=0.
        for start in range(0,len(ids),self.block):
            j=ids[start:start+self.block];delta=np.asarray(self.x[j],dtype=float)/self.scale-mean;variance+=np.dot(np.einsum('ij,ij->i',delta,delta),self.w[j])
        best=np.inf;best_id=None;distant_count=0;query=np.asarray(self.x[i],dtype=float)/self.scale
        for start in range(0,len(self.x),self.block):
            end=min(len(self.x),start+self.block);j=np.arange(start,end);ok=self.valid[start:end]&(j!=i)
            ok&=np.linalg.norm(self.xy[start:end]-self.xy[i],axis=1)>=exclusion;j=j[ok];distant_count+=len(j)
            if not len(j):continue
            delta=np.asarray(self.x[j],dtype=float)/self.scale-query;distance=np.einsum('ij,ij->i',delta,delta);k=np.argmin(distance)
            if distance[k]<best:best=float(distance[k]);best_id=int(j[k])
        m=self.metadata.iloc[ids];known=m.group_id.notna()
        observed=self.metadata.iloc[self.located[self.observation_tree.query_ball_point(self.xy[i],radius)]]
        observation=dict(n_recorded_captures=len(observed),n_recorded_groups=int(observed.group_id.nunique()),unknown_group_records=int(observed.group_id.isna().sum()))
        for col in ['n_supported_views','n_canonical_views']:
            observation[col+'_sum']=float(observed[col].sum(min_count=1)) if col in observed and observed[col].notna().any() else None
        for col in ['year','coord_discrepancy_m','usable_cell_fraction']:
            values=np.asarray(observed[col],float) if col in observed else np.array([]);values=values[np.isfinite(values)]
            observation[col+'_known_records']=len(values);observation[col+'_min']=float(values.min()) if len(values) else None;observation[col+'_max']=float(values.max()) if len(values) else None
        result=dict(query_index=i,reference_id=str(self.metadata.reference_id.iloc[i]),radius_m=radius,geographic_exclusion_m=exclusion,
            local_profile_mean_scaled=mean.tolist(),query_visual_profile=np.asarray(self.x[i],dtype=float).tolist(),
            local_visual_dispersion=float(variance/total),local_supported_captures=len(ids),local_supported_recorded_groups=int(m.loc[known,'group_id'].nunique()),local_unknown_group_records=int((~known).sum()),observation_support=observation,
            local_capture_weight=float(total),source_record_shares=m.source.fillna('unknown').value_counts(normalize=True).to_dict(),
            distant_reference_records=distant_count,distant_analogue_index=best_id,distant_analogue_reference_id=str(self.metadata.reference_id.iloc[best_id]) if best_id is not None else None,
            distant_visual_analogue_distance=float(np.sqrt(best)) if best_id is not None else None,
            coverage_population='Manifest reference records and explicit weights; no implicit national-area claim')
        return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--queries',type=Path,required=True);p.add_argument('--radii',type=float,nargs='+',required=True);p.add_argument('--exclusion-distance-m',type=float,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    spec=json.loads(a.manifest.read_text())
    if spec.get('release_status')!='qualified_frozen':raise ValueError('Qualified frozen release attestation required; consumer cannot certify the model')
    paths={k:Path(spec[k]).resolve() for k in ['visual_profiles_npy','coordinates_npy','weights_npy','axis_scale_npy','ids_parquet','release_receipt']}
    if spec.get('geographic_profiles_npy'):paths['geographic_profiles_npy']=Path(spec['geographic_profiles_npy']).resolve()
    arrays={k:np.load(v,mmap_mode='r',allow_pickle=False) for k,v in paths.items() if k.endswith('_npy')}
    x=arrays['visual_profiles_npy'];assert len(spec['axis_ids'])==x.shape[1] and len(set(spec['axis_ids']))==x.shape[1]
    if 'geographic_profiles_npy' in arrays:assert arrays['geographic_profiles_npy'].shape==x.shape
    a.out.mkdir(parents=True,exist_ok=True)
    receipt=dict(manifest=storage.identity(a.manifest),queries=storage.identity(a.queries),sources={k:storage.identity(v) for k,v in paths.items()},release_receipt_sha256=hashlib.sha256(paths['release_receipt'].read_bytes()).hexdigest(),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),radii=a.radii,exclusion_distance_m=a.exclusion_distance_m,release_id=spec['release_id'],axis_ids=spec['axis_ids'],qualification_basis='Caller attestation and supplied release receipt, not inferred by this consumer')
    bind=a.out/'INPUTS.json'
    if bind.exists():assert json.loads(bind.read_text())==receipt
    else:storage.dump(bind,receipt)
    engine=Profiles(x,arrays['coordinates_npy'],arrays['weights_npy'],arrays['axis_scale_npy'],pq.read_table(paths['ids_parquet']).to_pandas())
    queries=pq.read_table(a.queries)['query_index'].to_pylist();ordinal=0
    for i in queries:
        for radius in a.radii:
            target=a.out/f'part-{ordinal:06d}.parquet';ordinal+=1
            if target.exists():continue
            storage.guard();result=engine.measure(i,radius,a.exclusion_distance_m);result['release_id']=spec['release_id'];result['uncertainty_ref']=spec.get('uncertainty_ref')
            if 'geographic_profiles_npy' in arrays:result['query_geographic_profile']=arrays['geographic_profiles_npy'][i].tolist()
            result['source_record_shares']=json.dumps(result['source_record_shares'],sort_keys=True)
            result['observation_support']=json.dumps(result['observation_support'],sort_keys=True)
            temp=target.with_suffix('.tmp');pq.write_table(pa.Table.from_pylist([result]),temp,compression='zstd');temp.replace(target)
    storage.dump(a.out/'DONE.json',dict(rows=ordinal,reference_rows=len(x),eligible_reference_rows=len(engine.eligible),outputs=[storage.identity(f) for f in sorted(a.out.glob('part-*.parquet'))]))
if __name__=='__main__':main()
