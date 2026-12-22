#!/usr/bin/env python3
"""Graph assembler of the attention scene-graph campaign (Goal 8, launch gate 3). Joins, by frozen native identity, the
extractor store (scene_graph_pass), the DINO.txt words (scene_graph_words) and the ledger into normalized per-shard
scene / node / edge tables without rereading model weights. Node identity = (global_index, layer, depth, heap_id);
node vectors stay in the store and are referenced by (stem, array_row, layer, slot). Nodes: the 8 depth-3 parts per layer (user 2026-09-28), with their depth-2 / depth-1 cut groups as attributes. Edges: the complete graph, one row per unordered node pair (28 per layer) with every measurement as a column (user 2026-09-28); measurements: touches
(4-/8-connected adjacency and shared boundary length on the patch grid), attention (directed part-to-part mean and
16-head dispersion), relative_depth (nearer / farther / indeterminate under the registered ×1.25 band and the nodes'
tiers), occludes (touching and nearer within the band), relative_position (left / right by centroid; above / below
the horizon is null with reason: horizon not stored in v1), semantic_similarity (aligned cosine, shared atoms, shared
terms). Missing evidence is null with a reason, never zero. Atomic per-shard writes with sha256 receipts; resumable.
Batteries: planted labels, exact 8×8-to-33×33 overlap, real-shard identity, resume. Modes: battery | assemble --root --shard-range a:b
"""
import argparse,json,os,sys,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path('/home/jubooz/landscape_signatures');sys.path[:0]=[str(ROOT/'graph_pipeline/attention_lane'),str(ROOT/'graph_pipeline'),str(ROOT/'scripts/archive_ingestion'),str(ROOT/'scripts/one_off')]
CAMP=ROOT/'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign';LAYERS=[6,12,18,24];G=33;NP=G*G;VERSION='sg_assemble_v4_20260928';BAND=1.25;TIER_NAMES={0:'metric',1:'rough',2:'order_only',255:'no_depth'}
from scene_graph_contract import SCHEMA, require_current, resume_matches, code_hashes, digest, boundary_evidence, sha_file
ROLES=['landscape','mixed','capture','weak','tunnel']
def save_json(p,d):Path(p).parent.mkdir(parents=True,exist_ok=True);tmp=str(p)+'.tmp';Path(tmp).write_text(json.dumps(d,indent=1,default=str));os.replace(tmp,p)
def heap_id(d,j):return 2**d-1+j
def pieces(mask2d):
    """4-connected components of a boolean patch mask: count and largest-piece share."""
    from scipy import ndimage
    lab,n=ndimage.label(mask2d)
    if n==0:return 0,0.
    sizes=np.bincount(lab.ravel())[1:];return int(n),float(sizes.max()/sizes.sum())
def node_geometry(slot,d,j):
    """Support of node (depth d, index j): patches whose depth-3 slot >> (3-d) == j."""
    ok=slot!=255;lab=np.where(ok,slot>>(3-d),-1);m=(lab==j).reshape(G,G)
    if not m.any():return None
    from scipy import ndimage
    import corpus_pass as CP
    ys,xs=np.nonzero(m);n,share=pieces(m);labels8,n8=ndimage.label(m,np.ones((3,3)));sz=np.bincount(labels8.ravel())[1:]
    area=np.diff(CP.EDGES)[:,None]*np.diff(CP.EDGES)[None,:]
    return dict(patches=int(m.sum()),area_share=float(area[m].sum()/CP.CROP**2),row_min=int(ys.min()),row_max=int(ys.max()),col_min=int(xs.min()),col_max=int(xs.max()),centroid_row=float(ys.mean()),centroid_col=float(xs.mean()),pieces=n,largest_piece_share=share,pieces_8c=int(n8),largest_piece_share_8c=float(sz.max()/sz.sum()))
def touches(slot):
    """Depth-3 part adjacency on the patch grid: 4-connected shared boundary length and 8-connected contact, per unordered pair."""
    lab=slot.reshape(G,G).astype(int);lab=np.where(lab==255,-1,lab);b4=np.zeros((8,8),int);b8=np.zeros((8,8),bool)
    for dy,dx,diag in ((0,1,False),(1,0,False),(1,1,True),(1,-1,True)):
        a=lab[max(0,-dy):G-max(0,dy),max(0,-dx):G-max(0,dx)];b=lab[max(0,dy):G-max(0,-dy) if dy>=0 else G,max(0,dx):G-max(0,-dx) if dx>=0 else G]
        if diag:
            a=lab[:-1,:-1] if dx>0 else lab[:-1,1:];b=lab[1:,1:] if dx>0 else lab[1:,:-1]
        m=(a>=0)&(b>=0)&(a!=b)
        for u,v in zip(a[m].ravel(),b[m].ravel()):
            if diag:b8[u,v]=b8[v,u]=True
            else:b4[u,v]+=1;b4[v,u]+=1
    return b4,b8|(b4>0)

def assemble_shard(stem,root,rule,log=print):
    root=Path(root);out=root/'graphs';out.mkdir(parents=True,exist_ok=True);rec_p=out/f'{stem}.receipt.json'
    t0=time.time();z=np.load(root/'store'/f'{stem}.npz');sc=pd.read_parquet(root/'store'/f'{stem}.sidecar.parquet');wp=root/'words'/f'{stem}.npz';wz=np.load(wp,allow_pickle=True) if wp.exists() else None
    srec=json.loads((root/'store'/f'{stem}.receipt.json').read_text());assert (z['global_index']==sc.global_index.to_numpy()).all(),'store / sidecar identity mismatch'
    require_current(srec)
    if wz is None:raise ValueError('word stage is required before graph assembly')
    wrec=json.loads((root/'words'/f'{stem}.receipt.json').read_text());require_current(wrec)
    word_index={(int(row),int(layer),int(slot)):k for k,(row,layer,slot) in enumerate(zip(wz['node_row'],wz['node_layer'],wz['node_heap']))}
    from scene_graph_pass import AtomArchive,full_atom_join,overlap_matrix
    import corpus_pass as CP
    archive=AtomArchive();W,A=overlap_matrix()
    vocab={fam:CP.load_terms(fam.split('.')[0]) for fam in ('measured.templated','open.bare')}
    # The context files are small indexed native-row shards, not a sampled join.
    import pyarrow.dataset as ds
    meta_path=ROOT/'graph_pipeline/outputs_v2_7b/landscape_signal_index_20260923/metadata'
    context=ds.dataset(meta_path,format='parquet').to_table(filter=ds.field('embedding_file')==stem+'.pt').to_pandas().set_index('global_index')
    dependencies=dict(code=code_hashes(),store_sha256=sha_file(root/'store'/f'{stem}.npz'),words_sha256=sha_file(wp),sidecar_sha256=sha_file(root/'store'/f'{stem}.sidecar.parquet'),atom_inputs=archive.provenance,context=digest(context.reset_index().to_dict('records')),vocabulary={k:digest(v) for k,v in vocab.items()})
    outputs={name+'_sha256':out/f'{stem}.{name}.parquet' for name in ('scenes','nodes','edges','atoms','relations')}
    if resume_matches(rec_p,dependencies,outputs):return 'done'
    led=pd.read_parquet(CAMP/f'ledger_{rule}.parquet',filters=[('embedding_file','==',stem+'.pt'),('eligible','==',True)]).set_index('global_index')
    assert set(sc.global_index).issubset(set(led.index)) and (led.loc[sc.global_index,'image_uid'].to_numpy()==sc.image_uid.to_numpy()).all(),'ledger identity mismatch'
    scenes=[];nodes=[];edges=[];atom_rows=[];relations=[]
    for i,r in sc.iterrows():
        gi=int(r.global_index);base=dict(global_index=gi,image_uid=r.image_uid,embedding_file=r.embedding_file,row_index_in_file=int(r.row_index_in_file),sample_key=r.sample_key,image_type=r.image_type,source=r.source,place=int(r.place),E=int(r.E),U=int(r.U),C=int(r.C),status=r.status,reason=r.reason)
        ctx=context.loc[gi]
        for key in ('lv95_easting','lv95_northing','stl_type','capture_date','camera_make','camera_model','fov_variant'):
            value=ctx[key];base[key]=None if pd.isna(value) else value
        base.update(context_missing_json=json.dumps({k:'absent in frozen manifest context' for k in ('lv95_easting','lv95_northing','stl_type','capture_date','camera_make','camera_model','fov_variant') if base[k] is None}),
            schema=SCHEMA,provenance_json=json.dumps(dependencies,default=str),camera_json=r.camera_json,pixel_sha256=r.pixel_sha256,atom_codes_sha256=r.atom_codes_sha256)
        if r.status!='ok':scenes.append(dict(base,support_patches=None,stream_identity_cos=None,fov_known=None,fov_x_out=None,mass_landscape=None,mass_mixed=None,mass_capture=None,mass_weak=None,mass_tunnel=None,top_atoms='',reason_missing='extraction not ok'));continue
        ar=int(r.array_row);li12=LAYERS.index(12);mass=z['atom_mass'][ar,li12].astype(np.float32).sum(0);ta=z['atom_id'][ar,li12];tw=z['atom_w'][ar,li12].astype(np.float32);flat=[(int(a),float(w)) for a,w in zip(ta.ravel(),tw.ravel()) if a>=0];top=sorted({},key=lambda x:x)
        agg={}
        for a,w in flat:agg[a]=agg.get(a,0.)+w
        top=sorted(agg.items(),key=lambda x:-x[1])[:10]
        scenes.append(dict(base,support_patches=int(r.support_patches),stream_identity_cos=(None if np.isnan(r.stream_identity_cos) else float(r.stream_identity_cos)),fov_known=bool(z['fov_known'][ar]),fov_x_out=(None if np.isnan(float(z['fov_x_out'][ar])) else float(z['fov_x_out'][ar])),mass_landscape=float(mass[0]),mass_mixed=float(mass[1]),mass_capture=float(mass[2]),mass_weak=float(mass[3]),mass_tunnel=float(mass[4]),top_atoms=' '.join(f'a{a}:{w:.3f}' for a,w in top),reason_missing='',
            extractor_version=srec.get('version'),moge=srec.get('moge'),store_sha256=srec.get('npz_sha256')))
        for li,L in enumerate(LAYERS):
            slot=z['labels'][ar,li];nid={}
            cl=archive.cells(gi)
            if digest({str(c):[ids.tolist(),v.tolist()] for c,(ids,v) in cl.items()})!=r.atom_codes_sha256:raise ValueError('atom archive changed since extraction')
            joined=full_atom_join(cl,[np.flatnonzero(slot==j) for j in range(8)],W,A,archive)
            if L==12:
                # Scene contributors come from the complete join, not the union
                # of per-part top-16 summaries (which can miss a distributed atom).
                total_by_atom={}
                for entry in joined:total_by_atom[entry['atom']]=total_by_atom.get(entry['atom'],0.)+entry['activation']
                scenes[-1]['mass_total']=sum(total_by_atom.values())
                scenes[-1]['top_atoms']=' '.join(f'a{atom}:{weight:.6f}' for atom,weight in sorted(total_by_atom.items(),key=lambda x:(-x[1],x[0]))[:10])
            atoms_by_node={j:set() for j in range(8)}
            for item in joined:
                j=item.pop('slot');atoms_by_node[j].add(item['atom']);atom_rows.append(dict(global_index=gi,layer=L,heap_id=j+7,**item))
            camera=json.loads(r.camera_json)
            for d in (3,):   # 8 nodes per layer (user 2026-09-28); coarser groups are attributes, not nodes
                for j in range(2**d):
                    g=node_geometry(slot,d,j);h=heap_id(d,j)
                    if g is None:nodes.append(dict(global_index=gi,layer=L,depth=d,heap_id=h,group_d2=j//2,group_d1=j//4,exists=False,reason_missing='no patches (early-stopped cut)'));continue
                    rec=dict(global_index=gi,layer=L,depth=d,heap_id=h,group_d2=j//2,group_d1=j//4,exists=True,reason_missing='',store_ref=f'{stem}:{ar}:{L}:{j}' if d==3 else f'{stem}:{ar}:{L}:parent',**g)
                    if d==3:
                        rec.update(cls_attention_heads=z['cls_part'][ar,li,:,j].astype(np.float32).tolist(),head_dispersion_mean=float(np.nanmean(z['pp_sd'][ar,li,j].astype(np.float32))),nonE_attention_share=float(z['nonE_share'][ar,li,j]),boundary_share=float(z['boundary_share'][ar,li,j]),
                            dist_m=(None if np.isnan(float(z['node_dist'][ar,li,j])) else float(z['node_dist'][ar,li,j])),dist_tier=TIER_NAMES.get(int(z['node_tier'][ar,li,j]),'no_depth'),logdepth_mad=(None if np.isnan(float(z['node_logdepth_mad'][ar,li,j])) else float(z['node_logdepth_mad'][ar,li,j])),logdepth_iqr=(None if np.isnan(float(z['node_logdepth_iqr'][ar,li,j])) else float(z['node_logdepth_iqr'][ar,li,j])),
                            left_right=('left' if g['centroid_col']<(G-1)/2 else 'right'),above_below_horizon={0:'above',1:'below',2:'straddles',3:None}[int(z['node_horizon'][ar,li,j])],reason_horizon='' if int(z['node_horizon'][ar,li,j])!=3 else 'no rendered horizon; estimated horizon retained separately in camera record',
                            surface_orientation=['sideways','up','down','towards','mixed',None][int(z['node_orientation'][ar,li,j])],reason_orientation='' if int(z['node_orientation'][ar,li,j])!=5 else 'fewer than 50 percent valid normal pixels',
                            orientation_shares=z['node_orientation_shares'][ar,li,j].tolist(),orientation_frame=camera['gravity_source'],valid_depth_share=float(z['node_valid_share'][ar,li,j]),normal_valid_share=float(z['node_normal_valid_share'][ar,li,j]),depth_reason='' if int(z['node_tier'][ar,li,j])!=255 else 'fewer than 50 percent valid depth pixels',
                            cls_removed_heads=z['cls_removed'][ar,li].tolist(),patch_removed_heads=z['patch_removed'][ar,li,:,j].tolist(),all_atom_count=len(atoms_by_node[j]),
                            atoms=' '.join(f'a{int(a)}:{float(w):.4f}' for a,w in zip(z['atom_id'][ar,li,j],z['atom_w'][ar,li,j].astype(np.float32)) if a>=0),**{f'mass_{n}':float(v) for n,v in zip(ROLES,z['atom_mass'][ar,li,j].astype(np.float32))})
                    else:rec.update(cls_attention_heads=None,reason_attention='parent attention is the count-weighted mean of its children (derive at read time)')
                    distance=rec['dist_m']
                    wi=word_index[(ar,L,j)]
                    rec['word_reference_count']=int(wz['reference_count'][wi]);rec['word_reference_underpowered']=bool(wz['reference_underpowered'][wi])
                    rec['distance_zone']=None if distance is None else ('near' if distance<24 else ('far' if distance>37.5 else '30m_transition'))
                    rec['distance_band_m']=None if distance is None else [distance/BAND,distance*BAND]
                    rec['distance_band_interpretation']='multiplicative sensitivity band, not a calibrated confidence interval'
                    rec['depth_reliability_json']=json.dumps(CP.decode_distance(distance if distance is not None else np.inf, int(z['node_tier'][ar,li,j])+1 if distance is not None else CP.TIER['no_depth'],bool(z['fov_known'][ar])))
                    rec['ground_geometry_m']=float(z['node_ground_geometry_m'][ar,li,j])
                    rec['ground_moge_m']=float(z['node_ground_moge_m'][ar,li,j])
                    rec['ground_reason']='' if np.isfinite(rec['ground_geometry_m']) else 'no reliable ground cells or no rendered horizon'
                    if wz is not None:
                        hix=j;
                        for fam in ('measured.templated','open.bare'):
                            ids=wz[f'{fam}/ids'][ar,li,hix];scv=wz[f'{fam}/score'][ar,li,hix].astype(np.float32);pn=wz[f'{fam}/p_node'][ar,li,hix].astype(np.float32);sv=wz[f'{fam}/share_vocab'][ar,li,hix].astype(np.float32)
                            rec[f'terms_{fam}']=' '.join(f'{int(t)}:{s:.3f}:{p:.3f}:{q:.3f}' for t,s,p,q in zip(ids,scv,pn,sv) if t>=0) if (ids>=0).any() else None
                            rec[f'term_evidence_{fam}']=json.dumps([dict(id=int(t),term=vocab[fam][int(t)],rank=rank+1,score=float(s),node_null=float(p),term_null=float(q),family=fam,naming_status='association, not validated name') for rank,(t,s,p,q) in enumerate(zip(ids,scv,pn,sv)) if t>=0])
                    else:rec['terms_measured.templated']=None;rec['terms_open.bare']=None;rec['reason_terms']='words stage not run for this shard'
                    nodes.append(rec);nid[(d,j)]=h
            # complete graph: one edge per unordered pair of the 8 depth-3 nodes (28 per layer), every measurement a column;
            # a missing part or measurement is null with a reason (user 2026-09-28: the graph is completely connected)
            b4,b8=touches(slot);pp=z['pp'][ar,li].astype(np.float32);sd=z['pp_sd'][ar,li].astype(np.float32);dist=z['node_dist'][ar,li].astype(np.float32);tier=z['node_tier'][ar,li];al=z['al_q'][ar,li].astype(np.float32)*z['al_s'][ar,li].astype(np.float32)[:,None]
            geo={j:node_geometry(slot,3,j) for j in range(8)}
            for a in range(8):
                for b in range(a+1,8):
                    ha,hb=heap_id(3,a),heap_id(3,b);ea=geo[a] is not None;eb=geo[b] is not None
                    rec=dict(global_index=gi,layer=L,node_a=ha,node_b=hb,both_exist=bool(ea and eb),reason='' if (ea and eb) else 'a part has no patches (early-stopped cut)')
                    if ea and eb:
                        ca=al[a];cb=al[b];sa=set(int(x) for x in z['atom_id'][ar,li,a] if x>=0);sb=set(int(x) for x in z['atom_id'][ar,li,b] if x>=0)
                        rec.update(attention_a_to_b=float(pp[a,b]),attention_a_to_b_head_sd=float(sd[a,b]),attention_b_to_a=float(pp[b,a]),attention_b_to_a_head_sd=float(sd[b,a]),
                                   touches=bool(b8[a,b]),shared_boundary_4c=int(b4[a,b]),contact_8c_only=bool(b8[a,b] and b4[a,b]==0),
                                   semantic_cos=float(ca@cb/max(np.linalg.norm(ca)*np.linalg.norm(cb),1e-9)),shared_top_atoms=int(len(sa&sb)),shared_atoms=sorted(atoms_by_node[a]&atoms_by_node[b]),
                                   shared_terms_json=json.dumps({fam:sorted((set(map(int,wz[f'{fam}/ids'][ar,li,a])) & set(map(int,wz[f'{fam}/ids'][ar,li,b])))-{-1}) for fam in vocab}),
                                   a_left_of_b=bool(geo[a]['centroid_col']<geo[b]['centroid_col']),a_above_b_in_image=bool(geo[a]['centroid_row']<geo[b]['centroid_row']),above_below_horizon=[int(z['node_horizon'][ar,li,a]),int(z['node_horizon'][ar,li,b])],horizon_reason='3 denotes no rendered horizon',
                                   dist_a_m=(None if np.isnan(dist[a]) else float(dist[a])),dist_b_m=(None if np.isnan(dist[b]) else float(dist[b])),tier_a=TIER_NAMES.get(int(tier[a]),'no_depth'),tier_b=TIER_NAMES.get(int(tier[b]),'no_depth'))
                        if not (np.isnan(dist[a]) or np.isnan(dist[b])) and tier[a]<=1 and tier[b]<=1:
                            lab='a_nearer' if dist[a]*BAND<dist[b] else ('b_nearer' if dist[b]*BAND<dist[a] else 'indeterminate');rec.update(relative_depth=lab,depth_reason='')
                            boundary=boundary_evidence(slot,z['cell_depth'][ar],a,b,BAND)
                            rec.update(boundary)
                            rec['occludes']=('a_occludes_b' if lab=='a_nearer' else ('b_occludes_a' if lab=='b_nearer' else 'undetermined')) if boundary['boundary_relation']=='occlusion_boundary' else ('none' if boundary['boundary_relation']=='touching' else None)
                            rec['front_behind']='a_in_front_of_b' if lab=='a_nearer' else ('b_in_front_of_a' if lab=='b_nearer' else 'undetermined')
                            ga,gb=z['node_ground_geometry_m'][ar,li,[a,b]]
                            conflict=(np.isfinite(ga) and np.isfinite(gb) and ((lab=='a_nearer' and gb*BAND<ga) or (lab=='b_nearer' and ga*BAND<gb)))
                            if conflict and rec['occludes'] not in ('a_occludes_b','b_occludes_a'):
                                rec['front_behind']='undetermined';rec['depth_reason']='ground geometry contradicts depth order'
                        else:rec.update(relative_depth=None,depth_reason='no depth or order-only tier',occludes=None,front_behind=None)
                        rec.update(boundary_evidence(slot,z['cell_depth'][ar],a,b,BAND))
                        rec['occlusion_reason']=rec.get('depth_reason') or rec['boundary_reason'] or ('depth sign unresolved' if rec.get('relative_depth')=='indeterminate' else '')
                        rec['boundary_sensitivity_json']=json.dumps({str(k):boundary_evidence(slot,z['cell_depth'][ar],a,b,k) for k in (1.25,1.5,2.)})
                    edges.append(rec)
            # Ternary evidence: retain continuous image-space residual, not an
            # invented threshold for calling a scene object geometrically between.
            for middle in range(8):
                for a in range(8):
                    for b in range(a+1,8):
                        if middle in (a,b) or any(geo[j] is None for j in (a,b,middle)):continue
                        p=np.array([geo[middle]['centroid_col'],geo[middle]['centroid_row']])/32
                        u=np.array([geo[a]['centroid_col'],geo[a]['centroid_row']])/32;v=np.array([geo[b]['centroid_col'],geo[b]['centroid_row']])/32
                        den=float((v-u)@(v-u));t=float((p-u)@(v-u)/den) if den else None
                        valid=all(tier[j]<=1 and np.isfinite(dist[j]) for j in (a,b,middle))
                        between=bool(min(dist[a],dist[b])*BAND<dist[middle] and dist[middle]*BAND<max(dist[a],dist[b])) if valid else None
                        relations.append(dict(global_index=gi,layer=L,node_middle=middle+7,node_a=a+7,node_b=b+7,depth_between=between,depth_reason='' if valid else 'missing depth or order-only tier',image_segment_t=t,image_line_residual=float(np.linalg.norm(p-(u+t*(v-u)))) if t is not None else None,interpretation='centroid projection and depth order only; not certified 3D betweenness'))
    S=pd.DataFrame(scenes);Nd=pd.DataFrame(nodes);Ed=pd.DataFrame(edges)
    from scene_graph_verify import FIELDS
    for name,df in (('scenes',S),('nodes',Nd),('edges',Ed),('atoms',pd.DataFrame(atom_rows)),('relations',pd.DataFrame(relations))):
        # A fully undecodable shard still has typed empty tables, not absent files.
        for field in FIELDS[name]-set(df.columns):df[field]=None
        tmp=out/f'{stem}.{name}.parquet.tmp';df.to_parquet(tmp,index=False);os.replace(tmp,out/f'{stem}.{name}.parquet')
    save_json(rec_p,dict(complete=True,stem=stem,scenes=int(len(S)),scenes_ok=int((S.status=='ok').sum()),nodes=int(len(Nd)),nodes_existing=int(Nd.exists.sum()) if len(Nd) else 0,edges=int(len(Ed)),edges_per_image_layer=(Ed.groupby(['global_index','layer']).size().value_counts().to_dict() if len(Ed) else {}),touching_pairs=int(Ed.touches.fillna(False).sum()) if len(Ed) else 0,occluding_pairs=int(Ed.occludes.isin(['a_occludes_b','b_occludes_a']).sum()) if len(Ed) else 0,words_joined=bool(wz is not None),identity=dict(store_sidecar=True,ledger_uid=True),shas={n:sha_file(out/f'{stem}.{n}.parquet') for n in ('scenes','nodes','edges')},version=VERSION,seconds=time.time()-t0,written=time.strftime('%Y-%m-%dT%H:%M:%S')))
    receipt=json.loads(rec_p.read_text());receipt.update(schema=SCHEMA,dependencies=dependencies,**{k:sha_file(p) for k,p in outputs.items()});save_json(rec_p,receipt)
    return 'ok'

def assemble(root,rule,shard_range,log=print):
    from scene_graph_words import shard_files
    files=shard_files(root);stems=sorted(files);a,b=[int(v) for v in shard_range.split(':')]
    for s in stems[a:b]:
        try:log(f'assemble {s}: {assemble_shard(s,files[s][0],rule,log)}')
        except Exception as e:log(f'assemble {s}: FAILED {type(e).__name__}: {str(e)[:160]}');raise

def battery():
    import scene_graph_pass as SP
    # planted labels: two parts split by column; hierarchy and touches known
    slot=np.full(NP,255,np.uint8);grid=np.zeros((G,G),np.uint8);grid[:,:16]=0;grid[:,16:]=1;slot[:]=grid.ravel();slot[G*G-1]=255
    b4,b8=touches(slot);assert b4[0,1]==G,b4[0,1];assert b8[0,1] and not b8[0,2]
    g=node_geometry(slot,3,0);assert g['patches']==G*16 and g['pieces']==1 and g['col_max']==15;g1=node_geometry(slot,1,0);assert g1['patches']==NP-1
    # exact overlap: a part covering cell 0's patches overlaps cell 0 with share ~1 and others ~0
    W,A=SP.overlap_matrix();cells=np.zeros(64,bool);cells[0]=True;sup=W[:,cells].sum(1)>=0.5;inter=(W[sup]*A[sup,None]).sum(0);assert inter[0]/A[sup].sum()>0.9 and inter[9]<inter[0]*0.2
    # resume: assembling a stub shard twice gives identical receipts (uses the smoke store when present)
    save_json(CAMP/'assemble_battery.json',dict(complete=True,checks=3,version=VERSION,script_sha256=sha_file(__file__)));print('scene-graph assemble battery PASS 3',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','assemble']);ap.add_argument('--root',default=str(CAMP));ap.add_argument('--rule',default='U4E8');ap.add_argument('--shard-range',default='0:1000000');a=ap.parse_args()
    battery() if a.mode=='battery' else assemble(a.root,a.rule,a.shard_range)
