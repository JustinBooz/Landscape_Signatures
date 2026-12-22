"""Freeze geographic holdouts and remove capture components crossing them.

No teacher outcomes used. Missing sequence metadata remains explicit; same-photo
and recorded-sequence separation does not certify independence of unknown trips.
"""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from common import sha,save_json
KEYS=('pixel_sha256','source_capture_group','source_view_group','recorded_sequence_group')

def partition(frame,seed=20261005,block_m=500):
    f=frame.sort_values('observation_id').reset_index(drop=True).copy()
    if f.observation_id.duplicated().any():raise ValueError('duplicate observation identities')
    for k in KEYS:
        if k not in f:raise ValueError('missing identity column '+k)
    n=len(f);parent=np.arange(n)
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return int(i)
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    for k in KEYS:
        first={}
        for i,v in enumerate(f[k]):
            if pd.isna(v) or str(v)=='':continue
            if v in first:union(i,first[v])
            else:first[v]=i
    component=np.array([find(i) for i in range(n)])
    xy=f[['camera_e','camera_n']].to_numpy(float);valid=np.isfinite(xy).all(1)
    block=np.full(n,'missing',object)
    for i in np.flatnonzero(valid):block[i]=f'{int(np.floor(xy[i,0]/block_m))}:{int(np.floor(xy[i,1]/block_m))}'
    # Same deterministic largest-block-first allocation as the existing split
    # infrastructure, but capture components crossing any side are all excluded.
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'graph_pipeline/attention_lane/place_model'))
    from eval2.splits import _balanced_assign
    split=np.full(n,'excluded',object)
    if valid.any():split[valid]=np.array(['train','val','test'])[_balanced_assign(block[valid],[.64,.16,.20],np.random.default_rng(seed))]
    reason=np.where(valid,'','missing_camera_coordinates').astype(object)
    group_sides={}
    for i,g in enumerate(component):group_sides.setdefault(int(g),set()).add(split[i])
    crossing={g for g,s in group_sides.items() if len(s)>1}
    bad=np.isin(component,list(crossing));split[bad]='excluded';reason[bad]='capture_component_crosses_geographic_split'
    duplicate=f.pixel_sha256.notna() & f.pixel_sha256.duplicated(keep='first')
    reason[duplicate & (split!='excluded')]='exact_pixel_duplicate';split[duplicate]='excluded'
    f['capture_component']=f.observation_id.iloc[component].to_numpy();f['block']=block;f['split']=split;f['split_exclusion_reason']=reason
    f['sequence_known']=f.recorded_sequence_group.notna() & f.recorded_sequence_group.ne('');f['seed']=seed;f['block_m']=block_m
    overlap={}
    for a,b in [('train','val'),('train','test'),('val','test')]:
        overlap[a+'_'+b]={}
        for k in (*KEYS,'block'):
            shared=set(f.loc[f.split==a,k].dropna()) & set(f.loc[f.split==b,k].dropna())
            shared.discard('');overlap[a+'_'+b][k]=len(shared)
            if shared:raise ValueError('split leakage: '+k)
    counts=f.split.value_counts().to_dict();groups={s:int(f.loc[f.split==s,'block'].nunique()) for s in ('train','val','test')}
    status='split_frozen_recorded_keys_disjoint' if all(counts.get(s,0)>0 and groups[s]>=2 for s in groups) else 'unsupported_insufficient_groups'
    report=dict(status=status,seed=seed,block_m=block_m,rows=n,counts=counts,blocks=groups,overlap=overlap,
        exclusions=f.loc[f.split=='excluded','split_exclusion_reason'].value_counts().to_dict(),
        sequence_known_rows=int(f.sequence_known.sum()),sequence_unknown_rows=int((~f.sequence_known).sum()),
        unknown_sequence_by_provider=f.loc[~f.sequence_known,'provider'].value_counts().to_dict(),
        independent_capture_validation='unsupported_for_unknown_sequences',teacher_exposure='fixed_existing_dictionary; not an unseen-teacher claim')
    return f,report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--images',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    cols=['observation_id','global_index','provider','camera_e','camera_n',*KEYS]
    frame=pd.read_parquet(a.images,columns=cols);f,r=partition(frame)
    r['input_sha256']=sha(a.images);r['code_sha256']=sha(__file__);a.out.mkdir(parents=True,exist_ok=True)
    target=a.out/'partition.parquet';receipt=a.out/'split.json'
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old['input_sha256']!=r['input_sha256'] or old['code_sha256']!=r['code_sha256']:raise ValueError('stale split generation; choose new output root')
        if sha(target)!=old['partition_sha256']:raise ValueError('changed split')
    else:
        f.to_parquet(target,index=False);r['partition_sha256']=sha(target);save_json(receipt,r)
    print(json.dumps(r))
