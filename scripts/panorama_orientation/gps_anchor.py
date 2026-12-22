"""Saved essential-translation / GPS displacement yaw diagnostic; no image fitting."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from graph_pipeline.attention_lane.acquisition import pano_align as G

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def wrap(v):return (np.asarray(v)+180)%360-180
def az(t):return float(np.degrees(np.arctan2(t[1],t[0])))
def stats(values):
    if not values:return {'count':0}
    a=np.asarray(values);loss=np.abs(wrap(a[:,None]-a[None,:])).sum(1);m=float(a[np.argmin(loss)]%360);res=wrap(a-m);z=np.exp(1j*np.deg2rad(a)).mean()
    return dict(count=len(a),circular_median_deg=m,circular_mean_deg=float(np.angle(z,deg=True)%360),resultant_length=float(abs(z)),median_absolute_deviation_deg=float(np.median(abs(res))),residual_q10_q90_deg=np.percentile(res,[10,90]).tolist(),maximum_absolute_residual_deg=float(max(abs(res))))

def known_answer():
    rng=np.random.default_rng(20261102);points=rng.normal(size=(200,3));points=points/np.linalg.norm(points,axis=1,keepdims=True)*rng.uniform(20,80,(200,1));cases=[]
    for ha,hb,ca,cb in [(0,0,[0,0,0],[5,0,0]),(0,90,[0,0,0],[0,5,0]),(37,53,[3,4,2],[8,6,2]),(190,202,[4,8,1],[-1,11,1])]:
        ca=np.asarray(ca);cb=np.asarray(cb);sa=G.rz(ha);sb=G.rz(hb);R=sb.T@sa;t=sb.T@(ca-cb);t/=np.linalg.norm(t)
        a=(points-ca)@sa;b=(points-cb)@sb;a/=np.linalg.norm(a,axis=1,keepdims=True);b/=np.linalg.norm(b,axis=1,keepdims=True)
        gotR,gott,positive=G.decompose(G.skew(t)@R,a,b)
        heading=(az(ca-cb)-az(gott))%360;err=float(abs(wrap(heading-hb)));re=G.angle_deg(gotR@R.T);te=float(np.degrees(np.arccos(np.clip(gott@t,-1,1))))
        cases.append(dict(heading_a_deg=ha,heading_b_deg=hb,backward_world_displacement=(ca-cb).tolist(),recovered_heading_b_deg=heading,heading_error_deg=err,rotation_error_deg=re,translation_direction_error_deg=te,positive_depth_points=positive))
        assert err<1e-5 and re<1e-5 and te<1e-5 and positive==len(points)
    return cases

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--sequence',type=Path,required=True);args=parser.parse_args();base=args.sequence;rp=base/'results.json';d=json.loads(rp.read_text());nodes={n['capture_id']:n for n in d['nodes']};edges=[]
    contract=json.loads((base/'contract.json').read_text())
    if d['identity']!=contract['identity']:raise RuntimeError('Sequence result/contract identity differs')
    identity=dict(sequence_result_sha256=sha(rp),source_sha256=sha(__file__),geometry_math_sha256=sha(G.__file__),numpy_version=np.__version__)
    output=base/'gps_anchor.json';receipt=base/'gps_anchor.receipt.json'
    if output.exists() or receipt.exists():
        if not output.is_file() or not receipt.is_file():raise RuntimeError('Incomplete GPS anchor output; inspect before resuming')
        auth=json.loads(receipt.read_text())
        if auth['identity']!=identity or auth['payload_sha256']!=sha(output):raise RuntimeError('GPS anchor source/input changed or output corrupt')
        print(json.dumps(dict(cache_hit=True,output=str(output))));return
    raw_edges={}
    for rawfile in sorted((base/'edges').glob('[0-9][0-9][0-9].json')):
        auth=json.loads(rawfile.with_suffix('.receipt.json').read_text())
        if auth['identity']!=d['identity'] or auth['payload_sha256']!=sha(rawfile):raise RuntimeError('Raw edge receipt mismatch: '+str(rawfile))
        raw=json.loads(rawfile.read_text());raw_edges[(raw['a'],raw['b'])]=raw
    for edge in d['edges']:
        raw=raw_edges[(edge['a'],edge['b'])]
        for key in ['model','rotation_a_to_b','translation_direction','inliers','heldout_inliers','distance_m']:
            if raw.get(key)!=edge.get(key):raise RuntimeError('Sequence report differs from authenticated raw edge: '+key)
    for e in d['edges']:
        if e.get('status')!='accepted_relative' or e.get('model')!='essential':continue
        a=nodes[e['a']];b=nodes[e['b']];R=np.asarray(e['rotation_a_to_b']);t=np.asarray(e['translation_direction']);back=np.array([a['n']-b['n'],a['e']-b['e'],0.]);beta=az(back);hb=(beta-az(t))%360;ha=(beta-az(R.T@t))%360
        edges.append(dict(a=e['a'],b=e['b'],component_id=b['component_id'],baseline_m=e['distance_m'],horizontal_translation_fraction=float(np.linalg.norm(t[:2])/np.linalg.norm(t)),backward_world_azimuth_deg=beta%360,translation_azimuth_in_b_deg=az(t)%360,heading_a_deg=ha,heading_b_deg=hb,root_heading_deg=float((hb-b['relative_offset_deg'])%360),root_heading_from_a_deg=float((ha-a['relative_offset_deg'])%360),a_vs_b_root_disagreement_deg=float(abs(wrap(ha-a['relative_offset_deg']-hb+b['relative_offset_deg']))),heldout_inliers=e['heldout_inliers'],inliers=e['inliers']))
    components=[];heads={}
    for c in d['components']:
        ci=c['component_id'];es=[e for e in edges if e['component_id']==ci];s=stats([e['root_heading_deg'] for e in es]);ss=[]
        for cutoff in [0,5,8,10]:ss.append(dict(minimum_baseline_m=cutoff,**stats([e['root_heading_deg'] for e in es if e['baseline_m']>=cutoff])))
        order={n:i for i,n in enumerate(c['nodes'])};mid=len(c['nodes'])/2;split=[]
        for side in [0,1]:split.append(stats([e['root_heading_deg'] for e in es if int(order[e['b']]>=mid)==side]))
        s.update(component_id=ci,root_capture_id=c['nodes'][0],nodes=len(c['nodes']),baseline_sensitivity=ss,contiguous_half_summaries=split,status='gps_translation_yaw_diagnostic_provisional',absolute_reference='Known horizontal camera displacement; image-only essential translation direction; level-camera assumption')
        if s['count']:
            root=s['circular_median_deg'];heads[ci]=root
            for e in es:e['residual_to_component_root_deg']=float(wrap(e['root_heading_deg']-root))
            s['difference_from_lidar_consensus_deg']=float(abs(wrap(root-c['root_heading_deg']))) if 'root_heading_deg'in c else None
            s['translation_horizontal_fraction_range']=[min(e['horizontal_translation_fraction'] for e in es),max(e['horizontal_translation_fraction'] for e in es)]
        components.append(s)
    outnodes=[]
    for n in d['nodes']:
        root=heads.get(n['component_id']);outnodes.append(dict(capture_id=n['capture_id'],component_id=n['component_id'],relative_offset_deg=n['relative_offset_deg'],gps_translation_centre_heading_deg=None if root is None else float((root+n['relative_offset_deg'])%360),status='unconnected_no_translation_anchor' if root is None else 'gps_translation_yaw_diagnostic_provisional'))
    out=dict(input_results_sha256=sha(rp),diagnostic_source_sha256=sha(__file__),geometry_math_sha256=sha(G.__file__),known_answer_tests=known_answer(),convention='X_B = R_BA X_A + t_B; t_B proportional to S_B.T(C_A-C_B), world coordinates [North, East, Up]; heading_B=azimuth(C_A-C_B)-azimuth(t_B).',components=components,nodes=outnodes,edges=edges,cautions=['GPS positional error and level-camera assumption affect the absolute yaw.','Saved essential translations have not been independently refit or calibrated for metric accuracy.','Adjacent and skip-one edges are dependent; edge dispersion is descriptive, not a confidence interval.','Feature mask excludes elevations below -15 degrees and above +35 degrees; no EXIF headings used for fitting or threshold selection.','LiDAR consensus remains separately provisional and unstable; this diagnostic does not accept it.'],gps_position_sensitivity=[dict(baseline_m=b,angle_approx_deg=float(np.degrees(np.arctan2(np.sqrt(2)*s,b))),assumed_independent_position_sigma_m=s) for b in [5,10] for s in [.5,1,2]],readiness='Candidate absolute headings for photo review; no training-pair qualification.')
    p=base/'gps_anchor.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');tmp.replace(p);receipt.write_text(json.dumps(dict(identity=identity,payload_sha256=sha(p)),indent=2)+'\n');print(json.dumps(components,indent=2))
if __name__=='__main__':main()
