"""Native repeat geometry for the frozen <=10 m cohort only.

prepare freezes metadata graphs, pairs, and maps before feature access.
run requires an external GO and checks the frozen preflight hash.
"""
import argparse, collections, hashlib, json, math, os, pathlib, resource, sys, time
import numpy as np
from scipy.spatial import cKDTree

BASE=pathlib.Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
OLD=BASE/'task2_panorama_roster_20261229'
T3=BASE/'task3_native_repeat_20261229'
OUT=BASE/'comprehensive_repeat_geometry_le10m_20261229_r2'; SOURCE=pathlib.Path(__file__).resolve()
ENC=('7b','aim','vjepa2')
BINS=[(100,250),(250,500),(500,1000),(1000,2000)]
MAX_META=96*1024**2; MAX_FEAT=512*1024**2; MAX_OUT=64*1024**2

def need(x,msg):
    if not x: raise RuntimeError(msg)
def raw(p,cap=MAX_META):
    need(p.stat().st_size<=cap,f'large metadata: {p}')
    return p.read_bytes()
def h(p):return hashlib.sha256(raw(p)).hexdigest()
def j(p):return json.loads(raw(p))
def jl(p):return [json.loads(x) for x in raw(p).splitlines()]
def write(p,obj):p.write_text(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n')
def key(p):
    return (p['sequence_A'],p['sequence_B'],p['creator'],p['type'],
            tuple(p['camera_signature_A']),tuple(p['camera_signature_B']),
            tuple(tuple(z) for z in p['view_geometry_signature']))
def bind(p):
    st=p.stat();return {'path':str(p),'device':st.st_dev,'inode':st.st_ino,'bytes':st.st_size,'mtime_ns':st.st_mtime_ns}
def metadata():
    paths=[OLD/x for x in ('roster.jsonl','contrast_graph.jsonl','common_view_manifest.jsonl','receipt.json')]+[T3/x for x in ('completion.json','preflight.json','7b_summary.json','aim_summary.json','vjepa2_summary.json')]+[SOURCE]
    need(sum(p.stat().st_size for p in paths)<MAX_META,'metadata budget preflight')
    receipt=j(OLD/'receipt.json')
    for name in ('roster.jsonl','contrast_graph.jsonl','common_view_manifest.jsonl'):
        need(h(OLD/name)==receipt['outputs'][name]['sha256'],f'old {name} hash')
    places=jl(OLD/'roster.jsonl');edges=jl(OLD/'contrast_graph.jsonl');views=jl(OLD/'common_view_manifest.jsonl')
    need((len(places),len(edges),len(views))==(335,135,670),'frozen old counts')
    pmap={p['place_id']:p for p in places};vmap={v['capture_id']:v for v in views}
    need(len(pmap)==335 and len(vmap)==670,'duplicate place/capture')
    need(set(vmap)=={cid for p in places for cid in (p['id_A'],p['id_B'])},'capture mismatch')
    need(all(0<=p['repeat_displacement_m']<=10 for p in places),'repeat displacement outside <=10m')
    for v in views:
        need(len(v['views'])==4,'four views')
        for w in v['views']:
            need(set(w['banks'])==set(ENC) and all(w['banks'][e]['image_uid']==w['image_uid'] for e in ENC),'UID')
    used=set()
    for i,e in enumerate(edges):
        need(e['contrast_id']==i and e['place_1'] in pmap and e['place_2'] in pmap,'fixed edge')
        need(key(pmap[e['place_1']])==key(pmap[e['place_2']]),'fixed stratum')
        need(e['place_1'] not in used and e['place_2'] not in used,'fixed disjoint')
        used.update((e['place_1'],e['place_2']))
    completion=j(T3/'completion.json');accepted_preflight=j(T3/'preflight.json');means={}
    need(h(T3/'preflight.json')==completion['preflight_sha256'],'accepted Task 3 preflight drift')
    for enc in ENC:
        dim=accepted_preflight['banks'][enc]['shape'][1]
        mp=T3/f'{enc}_panorama_means.npy'
        need(mp.stat().st_size==completion['outputs'][mp.name]['bytes'],f'{enc} old means size drift')
        header=np.load(mp,mmap_mode='r',allow_pickle=False)
        need(header.shape==(670,dim) and header.dtype==np.float64,f'{enc} NPY header/accepted shape drift')
        del header
        summary=j(T3/f'{enc}_summary.json');ids=summary['capture_ids_in_means_row_order']
        need(len(ids)==670 and set(ids)==set(vmap),'mean capture ids')
        means[enc]={'file':bind(mp),'sha256':completion['outputs'][mp.name]['sha256'],'capture_ids':ids,'dim':dim}
    bindings={'old':{n:h(OLD/n) for n in ('roster.jsonl','contrast_graph.jsonl','common_view_manifest.jsonl','receipt.json')},
              'task3_completion':h(T3/'completion.json'),'task3_preflight':h(T3/'preflight.json'),
              'task3_summaries':{e:h(T3/f'{e}_summary.json') for e in ENC}}
    return {'places':places,'pmap':pmap,'edges':edges,'views':views,'vmap':vmap},means,bindings

def make_graph(pmap,lo,hi):
    by=collections.defaultdict(list)
    for p in pmap.values():by[key(p)].append(p)
    feasible=[]
    for k,pp in by.items():
        if len(pp)<2:continue
        tree=cKDTree([(p['midpoint_E'],p['midpoint_N']) for p in pp])
        for i,j in tree.query_pairs(r=hi,output_type='set'):
            a,b=pp[i],pp[j];d=math.hypot(a['midpoint_E']-b['midpoint_E'],a['midpoint_N']-b['midpoint_N'])
            if lo<=d<hi:
                x,y=sorted((a['place_id'],b['place_id']))
                feasible.append((d,x,y))
    feasible.sort(); used=set();out=[]
    for d,a,b in feasible:
        if a in used or b in used:continue
        used.update((a,b));out.append({'contrast_id':len(out),'place_1':a,'place_2':b,'midpoint_separation_m':d,'type':pmap[a]['type']})
    return out,len(feasible)

def eligible_pairs(edges,pmap):
    out=[]
    for i in range(len(edges)):
        e=edges[i];ep=[pmap[e[x]] for x in ('place_1','place_2')]
        ec={x for p in ep for x in (p['id_A'],p['id_B'])}; es={x for p in ep for x in (p['sequence_A'],p['sequence_B'])}
        for j in range(i+1,len(edges)):
            f=edges[j];fp=[pmap[f[x]] for x in ('place_1','place_2')]
            fc={x for p in fp for x in (p['id_A'],p['id_B'])};fs={x for p in fp for x in (p['sequence_A'],p['sequence_B'])}
            if {e['place_1'],e['place_2']}&{f['place_1'],f['place_2']} or ec&fc or es&fs:continue
            out.append((i,j))
    return out

def pair_select(edges,pmap):
    valid=eligible_pairs(edges,pmap)
    ranked=sorted(valid,key=lambda ij:(hashlib.sha256(f'geometry20261229:{ij[0]}:{ij[1]}'.encode()).hexdigest(),ij))
    return [{'edge_i':i,'edge_j':j} for i,j in ranked[:1000]],len(valid)

def perm_maps(places):
    by=collections.defaultdict(list)
    for p in places:by[key(p)].append(p['place_id'])
    rng=np.random.Generator(np.random.PCG64(20261229));maps=[]
    for _ in range(199):
        m={}
        for k,ids in sorted(by.items(),key=lambda kv:repr(kv[0])):
            ids=sorted(ids); z=rng.permutation(len(ids))
            m.update({pid:ids[int(z[i])] for i,pid in enumerate(ids)})
        need(set(m)==set(p['place_id'] for p in places) and len(set(m.values()))==len(m),'permutation not bijective')
        maps.append(m)
    return maps,{'strata':len(by),'singleton_strata':sum(len(v)==1 for v in by.values()),'places':len(places)}

def prepare():
    need(not OUT.exists() or not any(OUT.iterdir()),'prepare output exists')
    data,means,bindings=metadata();OUT.mkdir(parents=True,exist_ok=True)
    fixed=data['edges'];pmap=data['pmap'];graphs={'fixed':fixed};support={}
    for lo,hi in BINS:
        name=f'{lo}_{hi}m';g,n=make_graph(pmap,lo,hi);graphs[name]=g
        pairs,eligible=pair_select(g,pmap)
        support[name]={'feasible_edges':n,'disjoint_edges':len(g),'eligible_edge_pairs':eligible,
                       'secondary_qualified':len(g)>=20 and eligible>=20,
                       'secondary_pair_indices':pairs if len(g)>=20 and eligible>=20 else []}
    fixed_pairs,eligible=pair_select(fixed,pmap)
    support['fixed']={'disjoint_edges':len(fixed),'eligible_edge_pairs':eligible,'pair_indices':fixed_pairs}
    need(len(fixed)==135,'fixed graph drift')
    maps,ps=perm_maps(data['places'])
    write(OUT/'geometry_graphs.json',graphs);write(OUT/'graph_support.json',support)
    write(OUT/'primary_edge_pairs.json',fixed_pairs)
    write(OUT/'permutation_maps.json',{'seed':20261229,'rng':'PCG64','scope':'B place assignments within exact frozen <=10m stratum','maps':maps,'support':ps})
    band_counts=collections.Counter()
    for e in fixed:
        d=max(pmap[e['place_1']]['repeat_displacement_m'],pmap[e['place_2']]['repeat_displacement_m'])
        band_counts['<=2m' if d<=2 else '2-5m' if d<=5 else '5-10m']+=1
    need(sum(band_counts.values())==135,'offset band accounting')
    write(OUT/'offset_band_support.json',{'schema':'frozen_edge_max_endpoint_repeat_displacement/1','counts':dict(band_counts),
        'bins_m':['<=2','(2,5]','(5,10]'],'graph':'unchanged frozen 135 edges; no rematching','scope':'offset sensitivity, not a new independent sample'})
    forecast=2*sum(m['file']['bytes'] for m in means.values())
    need(forecast<MAX_FEAT,'feature forecast')
    config={'schema':'comprehensive_repeat_geometry_le10m_preflight/2','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            'source_sha256':h(SOURCE),'input_bindings':bindings,'old_means':means,
            'metadata_files':{p.name:h(p) for p in OUT.iterdir() if p.is_file()},
            'counts':{'places':335,'fixed_edges':135,'primary_eligible_pairs':eligible,
                      'primary_selected_pairs':len(fixed_pairs),'offset_band_edges':dict(band_counts)},
            'forecast':{'feature_input_bytes':forecast,'panorama_mean_output_bytes':0},
            'limits':{'feature_bytes':MAX_FEAT,'metadata_bytes':MAX_META,'output_bytes':MAX_OUT,'cpu_seconds':180,'wall_seconds':300,'rss_bytes':2*1024**3},
            'interpretation':'Only frozen <=10m repeat places; native descriptive geometry; official STL types external references, not natural classes.',
            'failed_attempt_1':{'directory':str(BASE/'comprehensive_repeat_geometry_le10m_20261229'),'reason':'hardcoded V-JEPA2 1280 dimension; accepted Task 3 preflight and NPY header both specify 1664','old_means_bytes_hashed_then_loaded_before_failure':2*sum(m['file']['bytes'] for m in means.values()),'feature_outcomes_computed':False}}
    write(OUT/'preflight.json',config)
    print(json.dumps({'preflight':str(OUT/'preflight.json'),'counts':config['counts'],'forecast':config['forecast'],
                      'graph_support':{k:{a:v for a,v in d.items() if a not in ('pair_indices','secondary_pair_indices')} for k,d in support.items()}}))

def eligible_pairs_count(edges,pmap):return len(eligible_pairs(edges,pmap))

def test_synthetic():
    a=np.array([1.,0.,0.]); b=np.array([0.,1.,0.]);n=np.array([-1.,0.,0.]);c=(a+b)/math.sqrt(2)
    need(abs(np.dot(a,a)-1)<1e-12 and np.dot(a,n)==-1,'perfect identity/negative')
    sa=np.dot(a,c);sb=np.dot(a,c);sa_flip=np.dot(-a,c);sb_flip=np.dot(-a,c)
    need(abs(sa*sb-sa_flip*sb_flip)<1e-12 and sa>0 and sa_flip<0,'orientation invariance')
    # For arbitrary A_i,A_j,B_i,B_j, swapped 2AFC cost minus matched cost equals 2C.
    ai=np.array([1.,2.,-1.]);aj=np.array([-2.,.5,3.]);bi=np.array([.2,4.,1.]);bj=np.array([3.,-1.,2.])
    cost=lambda x,y:float(np.dot(x-y,x-y))
    matched=cost(ai,bi)+cost(aj,bj);swapped=cost(ai,bj)+cost(aj,bi)
    C=float(np.dot(ai-aj,bi-bj))
    need(abs((swapped-matched)-2*C)<1e-12,'exact 2AFC cost identity')
    need(cost(a,a)<cost(a,n),'2AFC identity example')

def vecs(edges,pmap,means,mapping=None):
    aa=[];bb=[]
    for e in edges:
        p=pmap[e['place_1']];q=pmap[e['place_2']]
        aa.append(means[p['id_A']]-means[q['id_A']])
        bp=pmap[mapping[p['place_id']]] if mapping else p
        bq=pmap[mapping[q['place_id']]] if mapping else q
        bb.append(means[bp['id_B']]-means[bq['id_B']])
    return np.stack(aa),np.stack(bb)

def unit(v):
    n=np.linalg.norm(v,axis=1)
    good=np.isfinite(n)&(n>128*np.finfo(float).eps)
    z=np.zeros_like(v);z[good]=v[good]/n[good,None]
    return z,good

def sims(u,pairs):
    if not pairs:return np.empty(0)
    i=np.array([p['edge_i'] for p in pairs]);j=np.array([p['edge_j'] for p in pairs])
    return np.einsum('ij,ij->i',u[i],u[j],optimize=False)

def ratio(a,b,mask=None):
    if mask is not None:a=a[mask];b=b[mask]
    den=math.sqrt(float(np.dot(a,a))*float(np.dot(b,b)))
    return {'n':len(a),'value':float(np.dot(a,b)/den) if den>128*np.finfo(float).eps else None}

def alignment(A,B):
    c=np.einsum('ij,ij->i',A,B);d=(np.einsum('ij,ij->i',A,A)+np.einsum('ij,ij->i',B,B))*0.5
    total=float(d.sum());energy=float((np.einsum('ij,ij->i',A,A)+np.einsum('ij,ij->i',B,B)).sum())
    return {'n':len(A),'C_sum':float(c.sum()),'D_sum':total,'alignment':float(c.sum()/total) if total>128*np.finfo(float).eps*energy else None,
            'positive_C_fraction':float(np.mean(c>0)) if len(c) else None,'negative_C_fraction':float(np.mean(c<0)) if len(c) else None,'half_tie_sign_fraction':float(np.mean(c>0)+0.5*np.mean(c==0)) if len(c) else None,
            'sign_C_label':'algebraic re-expression of the signed contrast, not an independent test'}

def run():
    start=time.monotonic();cfg=j(OUT/'preflight.json')
    need(h(SOURCE)==cfg['source_sha256'],'source drift')
    need(not (OUT/'completion.json').exists(),'already complete')
    data,oldmeans,bindings=metadata();need(bindings==cfg['input_bindings'] and oldmeans==cfg['old_means'],'input drift')
    for n,v in cfg['metadata_files'].items():need(h(OUT/n)==v,f'metadata freeze {n}')
    graphs=j(OUT/'geometry_graphs.json');support=j(OUT/'graph_support.json');pairs=j(OUT/'primary_edge_pairs.json')
    maps=j(OUT/'permutation_maps.json')['maps'];need(len(maps)==199 and pairs==support['fixed']['pair_indices'],'maps/pairs')
    oldp=data['pmap']
    for mapping in maps:
        need(set(mapping)==set(oldp) and len(set(mapping.values()))==len(oldp),'permutation not bijective')
        need(all(key(oldp[pid])==key(oldp[target]) for pid,target in mapping.items()),'permutation escapes stratum')
    test_synthetic();means={};read_bytes=0;outputs={}
    for enc in ENC:
        mp=pathlib.Path(oldmeans[enc]['file']['path']);need(h(mp)==oldmeans[enc]['sha256'],f'{enc} old means hash');read_bytes+=mp.stat().st_size
        arr=np.load(mp,allow_pickle=False)
        ids=oldmeans[enc]['capture_ids'];need(arr.shape==(670,oldmeans[enc]['dim']),'old shape')
        means[enc]={int(cid):arr[i].astype(np.float64,copy=True) for i,cid in enumerate(ids)}
        read_bytes+=mp.stat().st_size
        need(read_bytes<=MAX_FEAT,'feature input budget')
    # Signed alignment per unchanged fixed graph and separately selected geographic scale graphs.
    align={};uv={}
    for name,edges in graphs.items():
        align[name]={};uv[name]={}
        for enc in ENC:
            A,B=vecs(edges,data['pmap'],means[enc]);align[name][enc]=alignment(A,B)
            ua,ga=unit(A);ub,gb=unit(B);uv[name][enc]=(ua,ub,ga,gb)
    # Offset bands classify existing fixed edges by the larger of their two repeat displacements.
    fixed=graphs['fixed'];pmap=data['pmap']
    band_masks={name:[] for name in ('<=2m','2-5m','5-10m')}
    for e in fixed:
        d=max(pmap[e['place_1']]['repeat_displacement_m'],pmap[e['place_2']]['repeat_displacement_m'])
        band='<=2m' if d<=2 else '2-5m' if d<=5 else '5-10m'
        for name in band_masks:band_masks[name].append(name==band)
    align['offset_bands_fixed135']={}
    for enc in ENC:
        A,B=vecs(fixed,pmap,means[enc]);align['offset_bands_fixed135'][enc]={name:alignment(A[np.array(mask)],B[np.array(mask)]) for name,mask in band_masks.items()}
    write(OUT/'signed_alignment.json',align)
    outputs['signed_alignment.json']={'bytes':(OUT/'signed_alignment.json').stat().st_size,'sha256':h(OUT/'signed_alignment.json')}
    largest=max(collections.Counter(p['component_id'] for p in data['places']),key=lambda x:sum(p['component_id']==x for p in data['places']))
    report={'schema':'comprehensive_repeat_geometry_results/1','primary':{},'secondary':{},'null_description':'199 conditional within-frozen-stratum B-place permutations; ranks are descriptive, not population p-values'}
    # Primary old graph. Edge-pair signs are orientation invariant when edge orientation is shared across visits.
    edges=graphs['fixed'];pmap=data['pmap']
    pair_group=[]
    for p in pairs:
        e=edges[p['edge_i']];f=edges[p['edge_j']]
        c1=pmap[e['place_1']]['component_id'];c2=pmap[f['place_1']]['component_id']
        pair_group.append((c1,c2))
    masks={'pooled':np.ones(len(pairs),dtype=bool),
           'within_component_pair':np.array([a==b for a,b in pair_group]),
           'across_component_pair':np.array([a!=b for a,b in pair_group]),
           'excluding_largest_component':np.array([a!=largest and b!=largest for a,b in pair_group])}
    for ca,cb in sorted({tuple(sorted(x)) for x in pair_group}):
        masks[f'component_pair:{ca}|{cb}']=np.array([tuple(sorted(x))==(ca,cb) for x in pair_group])
    for aenc in ENC:
        ua,_,ga,_=uv['fixed'][aenc];sa=sims(ua,pairs)
        for benc in ENC:
            _,ub,_,gb=uv['fixed'][benc];sb=sims(ub,pairs)
            valid=np.array([ga[p['edge_i']] and ga[p['edge_j']] and gb[p['edge_i']] and gb[p['edge_j']] for p in pairs])
            obs={k:ratio(sa,sb,mask&valid) for k,mask in masks.items()}
            null=[]
            for mapping in maps:
                _,Bp=vecs(edges,pmap,means[benc],mapping)
                ubp,gbp=unit(Bp);s= sims(ubp,pairs)
                vm=np.array([ga[p['edge_i']] and ga[p['edge_j']] and gbp[p['edge_i']] and gbp[p['edge_j']] for p in pairs])
                null.append(ratio(sa,s,vm)['value'])
            nv=np.array([x for x in null if x is not None],dtype=float)
            ov=obs['pooled']['value']
            report['primary'][f'{aenc}_A_to_{benc}_B']={'observed':obs,
                'conditional_null':{'supported_maps':len(nv),'median':float(np.median(nv)) if len(nv) else None,
                    'q025':float(np.quantile(nv,.025)) if len(nv) else None,'q975':float(np.quantile(nv,.975)) if len(nv) else None,
                    'rank_ge_observed_including_observed':1+int(np.sum(nv>=ov)) if ov is not None else None,'rank_denominator':len(nv)+1,
                    'values':[None if x is None else float(x) for x in null]}}
    # Secondary graphs require both support floors; scales can share places across graphs.
    for name,spec in support.items():
        if name=='fixed' or not spec['secondary_qualified']:continue
        pp=spec['secondary_pair_indices'];report['secondary'][name]={'edges':len(graphs[name]),'pairs':len(pp),'cross_encoder':{}}
        for aenc in ENC:
            ua,_,ga,_=uv[name][aenc];sa=sims(ua,pp)
            for benc in ENC:
                _,ub,_,gb=uv[name][benc];sb=sims(ub,pp)
                valid=np.array([ga[p['edge_i']] and ga[p['edge_j']] and gb[p['edge_i']] and gb[p['edge_j']] for p in pp])
                report['secondary'][name]['cross_encoder'][f'{aenc}_A_to_{benc}_B']=ratio(sa,sb,valid)
    write(OUT/'geometry_results.json',report)
    outputs['geometry_results.json']={'bytes':(OUT/'geometry_results.json').stat().st_size,'sha256':h(OUT/'geometry_results.json')}
    need(sum(x['bytes'] for x in outputs.values())<MAX_OUT,'output cap')
    elapsed=time.monotonic()-start;usage=resource.getrusage(resource.RUSAGE_SELF)
    complete={'schema':'comprehensive_repeat_geometry_completion/1','status':'author_calculation_unreviewed','preflight_sha256':h(OUT/'preflight.json'),
              'source_sha256':h(SOURCE),'outputs':outputs,'feature_input_bytes':read_bytes,
              'wall_seconds':elapsed,'cpu_seconds':usage.ru_utime+usage.ru_stime,'max_rss_bytes':usage.ru_maxrss*1024,
              'author_checks':['input hashes and stats','disjoint fixed and scale graphs','exact UID bindings','permutation bijection','identity/orientation/negative/2AFC synthetic'],'inference':'descriptive only; independent numerical replay outstanding'}
    need(read_bytes<=MAX_FEAT and elapsed<=300 and complete['cpu_seconds']<=180 and complete['max_rss_bytes']<=2*1024**3,'runtime budget')
    write(OUT/'completion.json',complete);print(json.dumps({'completion':str(OUT/'completion.json'),'seconds':elapsed,'feature_bytes':read_bytes}))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run']);args=parser.parse_args()
    if args.mode=='prepare':prepare()
    else:run()
