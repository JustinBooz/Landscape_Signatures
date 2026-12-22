"""Exact radius support from actual capture coordinates and dependence groups.

The bounding tree only accelerates queries. Its boxes are not spatial bins or
landscape regions; intersected leaves inspect the original point coordinates.
No pairwise distance matrix or group-centroid approximation is constructed.
"""
import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from . import occasions as O,schema as S
from .store import require


@njit(cache=True)
def _query(points,begin,end,boxes,left,right,group,verified,hist,source,season,q,radii):
    result=np.zeros((len(q),len(radii),hist.shape[1]+1))
    for i in range(len(q)):
        if not np.isfinite(q[i]).all():continue
        for j in range(len(radii)):
            r2=radii[j]*radii[j];stack=np.empty(len(boxes),np.int64);top=1;stack[0]=0
            while top:
                top-=1;node=stack[top];box=boxes[node]
                near=0.;far=0.
                for c in range(2):
                    low=box[c]-q[i,c];high=box[c+2]-q[i,c]
                    delta=max(low,0.,-high);near+=delta*delta
                    far+=max(abs(low),abs(high))**2
                if near>r2:continue
                if far<=r2:
                    result[i,j,0]+=verified[node]
                    result[i,j,1:]+=hist[node]
                elif group[node]>=0:
                    g=group[node];found=False
                    for p in range(begin[g],end[g]):
                        if ((points[p]-q[i])**2).sum()<=r2:
                            found=True
                            result[i,j,1+source[p]]+=1
                            result[i,j,1+len(SOURCES)+season[p]]+=1
                    if found:result[i,j,0]+=verified[node]
                else:
                    stack[top]=left[node];stack[top+1]=right[node];top+=2
    return result


SOURCES=tuple(S.SOURCES)


class SupportIndex:
    """Training-only support; held-out queries must have disjoint group IDs."""
    def __init__(self,frame):
        xy=frame[['capture_e','capture_n']].to_numpy(float)
        frame=frame.loc[np.isfinite(xy).all(1)].sort_values('group_id',kind='stable')
        require(len(frame)>0,'No known-coordinate training support for place calibration')
        require(frame.group_id.notna().all(),'Training support lacks dependence group identities')
        self.groups,begin,count=np.unique(frame.group_id.to_numpy(),return_index=True,return_counts=True)
        self.begin=begin;self.end=begin+count
        self.points=frame[['capture_e','capture_n']].to_numpy(float)
        eligibility=O.evidence(frame).independent_support_eligible.to_numpy()
        valid_group=np.logical_and.reduceat(eligibility,begin)
        source=frame.source_code.to_numpy(int);season=frame.season.to_numpy(int)
        require(((source>=0)&(source<len(S.SOURCES))).all(),'Unregistered source code')
        require(((season>=0)&(season<len(S.SEASONS))).all(),'Unregistered season code')
        self.source=source;self.season=season
        bounds=np.column_stack([np.minimum.reduceat(self.points[:,0],begin),np.minimum.reduceat(self.points[:,1],begin),
            np.maximum.reduceat(self.points[:,0],begin),np.maximum.reduceat(self.points[:,1],begin)])
        D=len(S.SOURCES)+len(S.SEASONS);group_hist=np.zeros((len(begin),D))
        for c in range(len(S.SOURCES)):group_hist[:,c]=np.add.reduceat((source==c).astype(float),begin)
        for c in range(len(S.SEASONS)):group_hist[:,len(S.SOURCES)+c]=np.add.reduceat((season==c).astype(float),begin)
        n=2*len(begin)-1
        self.boxes=np.empty((n,4));self.left=np.full(n,-1,np.int64);self.right=self.left.copy()
        self.group=self.left.copy();self.verified=np.zeros(n);self.hist=np.zeros((n,D));cursor=0
        def build(ids):
            nonlocal cursor
            node=cursor;cursor+=1
            self.boxes[node,:2]=bounds[ids,:2].min(0);self.boxes[node,2:]=bounds[ids,2:].max(0)
            self.hist[node]=group_hist[ids].sum(0);self.verified[node]=valid_group[ids].sum()
            if len(ids)==1:self.group[node]=ids[0]
            else:
                centers=(bounds[ids,:2]+bounds[ids,2:])/2;axis=int(np.argmax(np.ptp(centers,axis=0)))
                order=np.argsort(centers[:,axis],kind='stable');mid=len(ids)//2
                self.left[node]=build(ids[order[:mid]]);self.right[node]=build(ids[order[mid:]])
            return node
        build(np.arange(len(begin)))
        # Any point of a group is an admissible nearest-support point. A group's
        # median is never substituted for its possibly long acquisition route.
        self.nearest=cKDTree(self.points[eligibility]) if eligibility.any() else None

    def predictors(self,xy,radii,query_groups=None):
        xy=np.asarray(xy,float);radii=np.asarray(radii,float)
        require(len(radii)>0 and np.isfinite(radii).all() and (radii>0).all(),'Invalid fitted geographic lengths')
        if query_groups is not None:
            require(not np.isin(np.asarray(query_groups),self.groups).any(),
                    'Place-error evaluation overlaps a training dependence group')
        raw=_query(self.points,self.begin,self.end,self.boxes,self.left,self.right,self.group,
            self.verified,self.hist,self.source,self.season,xy,radii)
        known=np.isfinite(xy).all(1);distance=np.zeros(len(xy));missing=np.ones(len(xy),bool)
        if self.nearest is not None:
            distance[known]=self.nearest.query(xy[known],workers=1)[0];missing[known]=False
        columns=[np.log1p(raw[:,:,0]),np.log1p(distance)[:,None],missing[:,None].astype(float),~known[:,None]]
        names=[f'log1p_verified_groups_within_{r:g}m' for r in radii]+['log1p_nearest_verified_group_m','nearest_support_missing','coordinate_missing']
        for j,r in enumerate(radii):
            h=raw[:,j,1:];n=h[:,:len(S.SOURCES)].sum(1);den=np.maximum(n,1)
            columns += [h/den[:,None],(n==0)[:,None].astype(float)]
            names += [f'{kind}_proportion_within_{r:g}m' for kind in [*S.SOURCES,*S.SEASONS]]+[f'no_captures_within_{r:g}m']
        return np.column_stack(columns),dict(names=names,lengths=radii.tolist(),group_counts=raw[:,:,0],
            nearest_distance=np.where(missing,np.nan,distance),coordinate_known=known)
