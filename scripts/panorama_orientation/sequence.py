"""Bounded image-only relative pose graph plus provisional LiDAR yaw consensus.

No EXIF heading enters extraction, matching, relative rotation or consensus.
This is orientation preparation, not training or an absolute-pose certification.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse,fcntl,hashlib,json,math,sys,time
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from graph_pipeline.attention_lane.acquisition import pano_align as G

CONFIG=dict(version='sequence_v2',tangent_size=640,azimuth_step_deg=45,sift_features_per_view=1800,ratio=.8,
            minimum_elevation_deg=-15.,maximum_elevation_deg=35.,
            ransac_iterations=6000,essential_residual_deg=.5,rotation_residual_deg=2.,
            minimum_inliers=40,minimum_heldout=12,minimum_azimuth_sectors=3,
            maximum_rotation_split_deg=3.,maximum_up_axis_disagreement_deg=3.,
            maximum_cycle_rotation_deg=3.,maximum_graph_residual_deg=3.,
            maximum_edge_distance_m=40.,maximum_edge_time_s=60.,
            lidar_curve_scale_floor_px=.25,consensus_split_warning_deg=5.)
PARAM=dict(max_iterations=CONFIG['ransac_iterations'],confidence=.999)


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def atomic(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    with open(tmp,'w') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')
    tmp.replace(path)


def wrap(a):return (np.asarray(a)+180.)%360.-180.

def uv_from_rays(b,w,h):
    return np.c_[(np.arctan2(b[:,1],b[:,0])/(2*np.pi)+.5)*w,
                 (.5-np.arcsin(np.clip(b[:,2]/np.linalg.norm(b,axis=1),-1,1))/np.pi)*h]


def features(row,cache,identity):
    key=hashlib.sha256(row['capture_id'].encode()).hexdigest()[:20];p=cache/(key+'.npz');j=p.with_suffix('.json')
    if j.exists():
        rec=json.loads(j.read_text())
        if rec['identity']!=identity or rec['image_sha256']!=row['image_sha256'] or not p.exists() or sha(p)!=rec['npz_sha256']:
            raise RuntimeError('Feature cache input/content identity changed: '+str(p))
        with np.load(p,allow_pickle=False) as z:return dict(b=z['b'],d=z['d'])
    if p.exists():raise RuntimeError('Incomplete feature commit: '+str(p))
    im=cv2.imread(row['image_path']);assert im is not None and abs(im.shape[1]/im.shape[0]-2)<.02
    size=CONFIG['tangent_size'];half=size/2
    x,y=np.meshgrid((np.arange(size)+.5-half)/half,(half-np.arange(size)-.5)/half)
    base=np.stack([np.ones_like(x),x,y],-1);base/=np.linalg.norm(base,axis=-1,keepdims=True)
    elevation=np.rad2deg(np.arcsin(base[:,:,2]))
    feature_mask=((elevation>=CONFIG['minimum_elevation_deg'])&(elevation<=CONFIG['maximum_elevation_deg'])).astype('uint8')*255
    sift=cv2.SIFT_create(nfeatures=CONFIG['sift_features_per_view'],contrastThreshold=.02)
    rays=[];descs=[]
    for angle in range(0,360,CONFIG['azimuth_step_deg']):
        R=G.rz(angle);b=base@R.T
        uv=uv_from_rays(b.reshape(-1,3),im.shape[1],im.shape[0]).reshape(size,size,2)
        view=cv2.remap(im,uv[:,:,0].astype('float32'),uv[:,:,1].astype('float32'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        kp,ds=sift.detectAndCompute(cv2.cvtColor(view,cv2.COLOR_BGR2GRAY),feature_mask)
        if ds is None:continue
        xy=np.array([p.pt for p in kp]);b=np.c_[np.ones(len(xy)),(xy[:,0]+.5-half)/half,(half-xy[:,1]-.5)/half]
        keep=np.abs(np.arctan2(b[:,1],b[:,0]))<np.deg2rad(22.5)
        el=np.rad2deg(np.arctan2(b[:,2],np.linalg.norm(b[:,:2],axis=1)))
        keep&=(el>=CONFIG['minimum_elevation_deg'])&(el<=CONFIG['maximum_elevation_deg'])
        b=b[keep]@R.T;b/=np.linalg.norm(b,axis=1,keepdims=True)
        rays.append(b);descs.append(ds[keep])
    if descs:
        ds=np.concatenate(descs);ds=np.sqrt(ds/(ds.sum(1,keepdims=True)+1e-12)).astype('float32');b=np.concatenate(rays)
    else:b=np.empty((0,3));ds=np.empty((0,128),dtype='float32')
    cache.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,b=b,d=ds);tmp.replace(p)
    atomic(j,dict(identity=identity,image_sha256=row['image_sha256'],npz_sha256=sha(p),features=len(b)))
    return dict(b=b,d=ds)


def matches(A,B):
    if min(len(A['d']),len(B['d']))<2:return np.empty((0,2),dtype=int)
    matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=5),dict(checks=96))
    ab=matcher.knnMatch(A['d'],B['d'],k=2);ba=matcher.knnMatch(B['d'],A['d'],k=1)
    out=[(x.queryIdx,x.trainIdx) for x,y in ab if x.distance<CONFIG['ratio']*y.distance and ba[x.trainIdx][0].trainIdx==x.queryIdx]
    return np.array(out,dtype=int).reshape(-1,2)


def eight(a,b):
    matrix=np.einsum('ij,ik->ijk',b,a).reshape(len(a),9)
    _,_,v=np.linalg.svd(matrix,full_matrices=len(a)<9);u,_,vt=np.linalg.svd(v[-1].reshape(3,3))
    return u@np.diag([1.,1.,0.])@vt
G.eight_point=eight  # Same eight-point maths without quadratic inlier-SVD allocation.


def candidates(a,b,seed):
    eth=np.sin(np.deg2rad(CONFIG['essential_residual_deg']));rth=np.deg2rad(CONFIG['rotation_residual_deg'])
    E,em=G.ransac_essential(a,b,eth,eth,PARAM,seed)
    R,rm=G.ransac_rotation(a,b,rth,PARAM,seed)
    out=[]
    if E is not None:
        Re,t,_=G.decompose(E,a[em],b[em]);out.append(('essential',Re,t,E))
    if R is not None:out.append(('rotation',R,None,None))
    return out


def model_support(model,a,b):
    kind,R,t,E=model
    if kind=='essential':
        residual=np.maximum(*G.epipolar_residual(E,a,b));la,lb=G.depths(R,t,a,b)
        return (residual<np.sin(np.deg2rad(CONFIG['essential_residual_deg'])))&(la>0)&(lb>0)
    return np.sum((a@R.T)*b,1)>=np.cos(np.deg2rad(CONFIG['rotation_residual_deg']))


def solve_edge(A,B,seed):
    m=matches(A,B);a=A['b'][m[:,0]];b=B['b'][m[:,1]];count=len(m)
    rec=dict(matches=count,status='rejected',reasons=[])
    if count<40:rec['reasons']=['too_few_matches'];return rec
    ix=np.random.default_rng(seed).permutation(count);tr=ix[:int(.7*count)];te=ix[int(.7*count):]
    models=candidates(a[tr],b[tr],seed)
    if not models:rec['reasons']=['no_geometric_model'];return rec
    model=max(models,key=lambda model:int(model_support(model,a[te],b[te]).sum()))
    valid=model_support(model,a,b);kind,R,t,E=model
    az=np.arctan2(a[:,1],a[:,0])%(2*np.pi);sectors=len(np.unique((az[valid]/(2*np.pi)*8).astype(int)))
    check_models=candidates(a[te],b[te],seed+10000)
    check=max(check_models,key=lambda x:int(model_support(x,a[te],b[te]).sum())) if check_models else None
    stability=G.angle_deg(R@check[1].T) if check else 180.
    tilt=float(np.rad2deg(np.arccos(np.clip(R[2,2],-1,1))))
    reasons=[]
    if int(valid.sum())<CONFIG['minimum_inliers']:reasons.append('too_few_inliers')
    if int(valid[te].sum())<CONFIG['minimum_heldout']:reasons.append('insufficient_out_of_fit_support')
    if sectors<CONFIG['minimum_azimuth_sectors']:reasons.append('narrow_azimuth_support')
    if stability>CONFIG['maximum_rotation_split_deg']:reasons.append('rotation_split_disagrees')
    if tilt>CONFIG['maximum_up_axis_disagreement_deg']:reasons.append('relative_up_axes_incompatible_with_yaw_only_consensus')
    rec.update(status='accepted_relative' if not reasons else 'rejected',reasons=reasons,model=kind,
               rotation_a_to_b=R.tolist(),translation_direction=t.tolist() if t is not None else None,
               inliers=int(valid.sum()),heldout_inliers=int(valid[te].sum()),azimuth_sectors=sectors,
               rotation_split_deg=stability,relative_up_axis_deg=tilt,
               heading_b_minus_a_deg=float(wrap(-np.rad2deg(np.arctan2(R[1,0],R[0,0])))))
    return rec


def graph_components(nodes,edges):
    adj={k:[] for k in nodes}
    for edge in edges:
        if edge['status']=='accepted_relative':
            adj[edge['a']].append(edge['b']);adj[edge['b']].append(edge['a'])
    seen=set();components=[]
    for root in nodes:
        if root in seen:continue
        stack=[root];seen.add(root);component=[]
        while stack:
            a=stack.pop();component.append(a)
            for b in adj[a]:
                if b not in seen:seen.add(b);stack.append(b)
        components.append(sorted(component,key=nodes.index))
    return components


def relative_solution(component,edges):
    index={node:i for i,node in enumerate(component)};selected=[e for e in edges if e['status']=='accepted_relative' and e['a'] in index and e['b'] in index]
    if len(component)==1:return np.array([0.]),selected
    neighbors={node:[] for node in component}
    for e in selected:
        d=e['heading_b_minus_a_deg'];neighbors[e['a']].append((e['b'],d));neighbors[e['b']].append((e['a'],-d))
    initial={component[0]:0.};stack=[component[0]]
    while stack:
        a=stack.pop()
        for b,d in neighbors[a]:
            if b not in initial:initial[b]=float(wrap(initial[a]+d));stack.append(b)
    initial=np.array([initial[n] for n in component]);ia=np.array([index[e['a']] for e in selected]);ib=np.array([index[e['b']] for e in selected]);delta=np.array([e['heading_b_minus_a_deg'] for e in selected])
    weights=np.sqrt(np.array([min(e['heldout_inliers'],100)/100 for e in selected]))
    def residual(x):
        theta=np.r_[0.,x]
        return wrap(theta[ib]-theta[ia]-delta)*weights
    solution=least_squares(residual,initial[1:],loss='soft_l1',f_scale=1.,max_nfev=100)
    offsets=wrap(np.r_[0.,solution.x])
    for e in selected:e['graph_residual_deg']=float(abs(wrap(offsets[index[e['b']]]-offsets[index[e['a']]]-e['heading_b_minus_a_deg'])))
    return offsets,selected


def prune_cycles(edges):
    lookup={(e['a'],e['b']):e for e in edges if e['status']=='accepted_relative'};remove=set();checks=[]
    def directed(a,b):
        e=lookup.get((a,b)) or lookup.get((b,a))
        if e is None:return None,None
        R=np.asarray(e['rotation_a_to_b']);return e,R if e['a']==a else R.T
    nodes=list(dict.fromkeys([e['a'] for e in edges]+[e['b'] for e in edges]))
    for i,a in enumerate(nodes):
        for j in range(i+1,min(i+3,len(nodes))):
            b=nodes[j]
            for k in range(j+1,min(i+3,len(nodes))):
                c=nodes[k];e1,R1=directed(a,b);e2,R2=directed(b,c);e3,R3=directed(a,c)
                if any(e is None for e in [e1,e2,e3]):continue
                error=G.angle_deg(R2@R1@R3.T);check=dict(nodes=[a,b,c],rotation_closure_deg=error)
                if error>CONFIG['maximum_cycle_rotation_deg']:
                    weak=min([e1,e2,e3],key=lambda e:e['heldout_inliers']/(1+e['rotation_split_deg']))
                    remove.add((weak['a'],weak['b']));check['removed_edge']=[weak['a'],weak['b']]
                checks.append(check)
    for edge in edges:
        if (edge['a'],edge['b']) in remove:edge['status']='rejected';edge['reasons'].append('inconsistent_full_rotation_triangle')
    return checks


def load_curves(row):
    path=Path(row['_result_path']).parent/'yaw_scores.npz'
    expected=row.get('artifacts',{}).get('yaw_scores.npz')
    if not expected:return None
    if not path.is_file() or sha(path)!=expected:raise RuntimeError('LiDAR curve missing/corrupt: '+str(path))
    with np.load(path,allow_pickle=False) as z:fit=z['fit'];check=z['check']
    if not np.isfinite(fit).all() or not np.isfinite(check).all():return None
    return fit,check


def consensus(component,offsets,records):
    root_grid=np.arange(1440)*.25;fit_rows=[];check_rows=[];used=[]
    for node,offset in zip(component,offsets):
        curves=load_curves(records[node])
        if curves is None:continue
        transported=[]
        for curve in curves:
            scale=max(float(np.percentile(curve,75)-np.percentile(curve,25)),CONFIG['lidar_curve_scale_floor_px'])
            z=np.clip((curve-np.median(curve))/scale,-3,3)
            shift=(-(root_grid+offset)/360*len(curve))%len(curve)
            transported.append(np.interp(shift,np.arange(len(curve)+1),np.r_[z,z[0]]))
        fit_rows.append(transported[0]);check_rows.append(transported[1]);used.append(node)
    if not used:return dict(status='no_absolute_geometry_support',nodes=component),None
    fit_rows=np.asarray(fit_rows);check_rows=np.asarray(check_rows);curve=fit_rows.mean(0);check=check_rows.mean(0)
    best=int(np.argmin(curve));angle=float(root_grid[best]);check_angle=float(root_grid[np.argmin(check)])
    half=max(1,len(used)//2);first=fit_rows[:half].mean(0);second=fit_rows[half:].mean(0) if half<len(used) else first
    h1=float(root_grid[np.argmin(first)]);h2=float(root_grid[np.argmin(second)])
    distance=np.abs(wrap(root_grid-angle));other=int(np.argmin(np.where(distance>10,curve,np.inf)))
    warnings=[]
    if len(component)<3:warnings.append('too_few_connected_views')
    if len(used)<3:warnings.append('fewer_than_three_usable_lidar_curves')
    upstream=[dict(capture_id=node,status=records[node].get('status'),reasons=records[node].get('reasons',[])) for node in used]
    if any(row['status']!='heuristic_supported' for row in upstream):warnings.append('upstream_single_view_geometry_ambiguity')
    if abs(wrap(angle-check_angle))>CONFIG['consensus_split_warning_deg']:warnings.append('sector_partitions_disagree')
    if abs(wrap(h1-h2))>CONFIG['consensus_split_warning_deg']:warnings.append('contiguous_route_halves_disagree')
    if curve[other]-curve[best]<.1:warnings.append('weak_distinct_absolute_peak')
    rec=dict(status='absolute_consensus_provisional',nodes=component,curve_nodes=used,root_capture_id=component[0],
             root_heading_deg=angle,check_root_heading_deg=check_angle,sector_split_deg=float(abs(wrap(angle-check_angle))),
             contiguous_half_headings_deg=[h1,h2],contiguous_half_disagreement_deg=float(abs(wrap(h1-h2))),
             alternative_root_heading_deg=float(root_grid[other]),distinct_peak_gap_standardized=float(curve[other]-curve[best]),
             warnings=warnings,upstream_geometry_status=upstream,relative_offsets_deg=offsets.tolist(),
             caution='Sequential views are dependent; split stability is not calibrated absolute accuracy. Level-panorama and XY assumptions remain.')
    return rec,dict(root_heading_deg=root_grid,fit=curve,check=check,first_half=first,second_half=second)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--generation',type=Path,required=True);p.add_argument('--out',type=Path)
    p.add_argument('--max-edges',type=int,default=140);p.add_argument('--max-seconds',type=float,default=240);a=p.parse_args()
    out=a.out or a.generation/'sequence';out.mkdir(parents=True,exist_ok=True)
    lock=open(out/'run.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cv2.setNumThreads(2);cv2.setRNGSeed(104729)
    start=time.monotonic();records={};bindings={}
    for path in sorted((a.generation/'captures').glob('*/result.json')):
        row=json.loads(path.read_text());row['_result_path']=str(path.resolve());records[row['capture_id']]=row;bindings[str(path.resolve())]=sha(path)
        if sha(row['image_path'])!=row['image_sha256']:raise RuntimeError('Source image identity changed')
    # Capture timestamps and geometric proximity select edges; compass fields are never read.
    nodes=sorted(records,key=lambda key:(records[key].get('provider',''),records[key]['source_record'].get('captured_at',''),key))
    code={'sequence':sha(__file__),'geometry_math':sha(G.__file__),'opencv':cv2.__version__}
    contract=dict(config=CONFIG,code=code,input_result_sha256=bindings,maximum_edges=a.max_edges,heading_input=False)
    identity=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest();contract['identity']=identity
    cp=out/'contract.json'
    if cp.exists() and json.loads(cp.read_text())!=contract:raise RuntimeError('Inputs/config/code changed; use a new sequence output')
    atomic(cp,contract)
    import datetime
    pairs=[]
    for provider in sorted({records[k].get('provider') for k in nodes}):
        group=[k for k in nodes if records[k].get('provider')==provider]
        for step in [1,2]:
            for i in range(len(group)-step):
                x,y=group[i],group[i+step];rx,ry=records[x],records[y]
                distance=math.hypot(rx['e']-ry['e'],rx['n']-ry['n'])
                if distance>CONFIG['maximum_edge_distance_m']:continue
                ta=rx['source_record'].get('captured_at');tb=ry['source_record'].get('captured_at')
                if ta and tb and abs((datetime.datetime.fromisoformat(tb)-datetime.datetime.fromisoformat(ta)).total_seconds())>CONFIG['maximum_edge_time_s']:continue
                pairs.append((x,y,distance))
    if len(pairs)>a.max_edges:raise RuntimeError('Candidate edge scope exceeds finite cap')
    features_memory={};edges=[];complete=True
    for j,(x,y,distance) in enumerate(pairs):
        file=out/'edges'/f'{j:03}.json'
        receipt=file.with_suffix('.receipt.json')
        if file.exists():
            if not receipt.is_file():raise RuntimeError('Cached edge receipt missing: '+str(file))
            auth=json.loads(receipt.read_text())
            if auth.get('identity')!=identity or auth.get('payload_sha256')!=sha(file):raise RuntimeError('Cached edge payload corrupt/identity changed: '+str(file))
            edge=json.loads(file.read_text())
            if edge['identity']!=identity or [edge['a'],edge['b']]!=[x,y]:raise RuntimeError('Cached edge identity mismatch')
        else:
            if receipt.exists():raise RuntimeError('Cached edge payload missing: '+str(file))
            if time.monotonic()-start>a.max_seconds:complete=False;break
            tick=time.monotonic()
            for node in [x,y]:
                if node not in features_memory:features_memory[node]=features(records[node],out/'features',identity)
            edge=solve_edge(features_memory[x],features_memory[y],1000+j)
            edge.update(a=x,b=y,distance_m=distance,identity=identity,seconds=time.monotonic()-tick);atomic(file,edge)
            atomic(receipt,dict(identity=identity,payload_sha256=sha(file),a=x,b=y))
        edges.append(edge)
        if (j+1)%10==0:print(json.dumps(dict(edges=j+1,total=len(pairs),accepted=sum(e['status']=='accepted_relative' for e in edges),seconds=time.monotonic()-start)),flush=True)
    # Separate saved raw edge evidence from graph-level exclusions.
    edges=json.loads(json.dumps(edges));cycles=prune_cycles(edges)
    for component in graph_components(nodes,edges):
        offsets,selected=relative_solution(component,edges)
        for edge in selected:
            if edge.get('graph_residual_deg',0)>CONFIG['maximum_graph_residual_deg']:
                edge['status']='rejected';edge['reasons'].append('inconsistent_heading_graph')
    components=[];node_results=[]
    for ci,component in enumerate(graph_components(nodes,edges)):
        offsets,selected=relative_solution(component,edges);rec,curves=consensus(component,offsets,records);rec['component_id']=ci;rec['accepted_edges']=len(selected)
        components.append(rec)
        if curves is not None:
            tmp=out/f'component_{ci:03}.tmp.npz';np.savez_compressed(tmp,**curves);tmp.replace(out/f'component_{ci:03}.npz')
        for node,offset in zip(component,offsets):
            row=records[node];newheading=float((rec['root_heading_deg']+offset)%360) if 'root_heading_deg' in rec and len(component)>1 else None
            node_results.append(dict(capture_id=node,provider=row.get('provider'),e=row['e'],n=row['n'],component_id=ci,
                  relative_offset_deg=float(offset),sequence_centre_heading_deg=newheading,
                  initial_centre_heading_deg=row.get('centre_heading_deg'),status='absolute_consensus_provisional' if newheading is not None else 'unconnected_no_sequence_pose',
                  warnings=rec.get('warnings',[]),image_path=row['image_path'],source_result_path=row['_result_path']))
    report=dict(complete=complete,identity=identity,seconds=time.monotonic()-start,captures=len(nodes),planned_edges=len(pairs),
                processed_edges=len(edges),accepted_edges=sum(e['status']=='accepted_relative' for e in edges),
                components=components,nodes=node_results,edges=edges,triangle_checks=cycles,
                method='Full panorama tangent RootSIFT with fixed elevation mask -15 to +35 degrees excluding the camera vehicle; spherical robust relative rotations; image-only pose graph; equal-view standardized LiDAR yaw consensus. No metadata orientation used.',
                readiness='Provisional sequence orientation development; no qualified training pairs or 3D node placement.')
    atomic(out/'results.json',report);print(json.dumps({k:report[k] for k in ['complete','seconds','captures','planned_edges','processed_edges','accepted_edges']}),flush=True)


if __name__=='__main__':main()
