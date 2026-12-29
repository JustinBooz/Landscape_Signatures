#!/usr/bin/env python3
"""Frozen metadata graphs and FP64 paired panorama-repeat contrasts.

Prepare reads catalog, render and pre-feature QC only. Analyze requires a reviewed
prepare receipt plus an explicit flat feature manifest; it never alters the graph.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, sys
from datetime import datetime, date, timedelta
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_quantity_matched_20261229')
SRC = Path(__file__).resolve()
SCALES = [('100_500m',100.,500.),('500_2000m',500.,2000.),('2000_20000m',2000.,20000.)]

def binding(path):
    p=Path(path).resolve(); b=p.read_bytes()
    return {'path':str(p),'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)}
def load(path): return json.loads(Path(path).read_text())
def dump(path,obj):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n'); os.replace(tmp,p)
def month(p): return p['metadata']['capture_date']['value'][:7]
def provider(key): return key.split(':',1)[0]
def variant_for_pair(a,b,complete):
    common=sorted({v for (k,v) in complete if k==a}&{v for (k,v) in complete if k==b})
    return common

def prepare(args):
    paths={'catalog':args.catalog,'render':args.render,'viewpoint_qc':args.viewpoint_qc,'pixel_qc':args.pixel_qc,'phase45':args.phase45}
    if args.phase45_pixel_qc: paths['phase45_pixel_qc']=args.phase45_pixel_qc
    if args.targeted_phase45_pixel_qc: paths['targeted_phase45_pixel_qc']=args.targeted_phase45_pixel_qc
    if args.acquisition_receipt: paths['acquisition_receipt']=args.acquisition_receipt
    if args.content_audit: paths['content_audit']=args.content_audit
    if args.flat_manifest:
        paths['flat_manifest']=args.flat_manifest
        paths['flat_manifest_receipt']=str(Path(args.flat_manifest).with_suffix('.receipt.json'))
    if args.mapillary_catalog:
        paths.update({'mapillary_catalog':args.mapillary_catalog,'mapillary_views':args.mapillary_views,'mapillary_qc':args.mapillary_qc,'mapillary_receipt':args.mapillary_receipt})
    if args.targeted_catalog:
        paths.update({'targeted_catalog':args.targeted_catalog,'targeted_render':args.targeted_render,'targeted_phase45':args.targeted_phase45,'targeted_final':args.targeted_final})
    bind={k:binding(v) for k,v in paths.items()}
    catalog=load(args.catalog); original_capture_count=len(catalog['panoramas']); original_pair_count=sum(map(len,catalog['pair_groups'].values()))
    render=load(args.render); view=load(args.viewpoint_qc); pixel=load(args.pixel_qc); phase=load(args.phase45)
    if args.targeted_catalog:
        targeted=load(args.targeted_catalog); target_render=load(args.targeted_render); target_phase=load(args.targeted_phase45)
        if set(catalog['panoramas'][i]['key'] for i in range(len(catalog['panoramas']))) & {p['key'] for p in targeted['panoramas']}:
            raise ValueError('targeted capture already present in original catalog')
        catalog['panoramas']+=targeted['panoramas']
        for group,rr in targeted['pair_groups'].items(): catalog['pair_groups'].setdefault(group,[]).extend(rr)
        render['records']+=target_render['records'];phase['records']+=target_phase['records']
        # The same pre-feature F10 crop QC rule, applied to the two new captures.
        from PIL import Image
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'archive_ingestion'))
        from reproject_fix import crop_qc_flags
        target_rows=[]
        for r in target_render['records']:
            if r['status']!='complete': continue
            key,var=r['key'],r['variant']
            stem=key.replace(':','_')+'__'+var+'.json'
            per=Path(args.targeted_render).parent/'panoramas'/stem
            pm=load(per); flags=[]
            for v in pm['views']:
                if binding(v['path'])['sha256']!=v['sha256']: raise ValueError('target image SHA mismatch')
                flags.append(crop_qc_flags(np.asarray(Image.open(v['path']).convert('RGB'))))
            target_rows.append({'key':key,'variant':var,'qc_flags_by_view':flags,'any_magenta_glitch':any('magenta_glitch' in x for x in flags),'per_panorama_manifest':binding(per)})
        target_qc={'schema':'targeted_pre_feature_pixel_qc_v1','rule_source':'scripts/archive_ingestion/reproject_fix.py::crop_qc_flags','source':binding(Path(__file__).resolve().parents[2]/'archive_ingestion/reproject_fix.py'),'rows':target_rows}
        target_qc_path=Path(args.out)/'targeted_pixel_qc.json';dump(target_qc_path,target_qc);bind['targeted_pixel_qc']=binding(target_qc_path)
        pixel['rows']+=target_rows

    if args.mapillary_catalog:
        mc=load(args.mapillary_catalog); mr=load(args.mapillary_receipt); mq=load(args.mapillary_qc)
        if mr['status']!='all_eight_native_and_views_complete' or mr['native_complete']!=8 or mr['phase0_complete']!=8 or mr['phase45_complete']!=8:
            raise ValueError('Mapillary acquisition not fully qualified')
        if binding(args.mapillary_catalog)['sha256']!=mr['selected_metadata']['sha256'] or binding(args.mapillary_qc)['sha256']!=mr['pixel_qc']['sha256']:
            raise ValueError('Mapillary metadata or QC receipt SHA mismatch')
        mrows=[json.loads(line) for line in Path(args.mapillary_views).read_text().splitlines() if line.strip()]
        if len(mrows)!=64: raise ValueError('Mapillary view count is not 64')
        mview=defaultdict(list)
        for r in mrows:
            if r['width']!=518 or r['height']!=518 or r['fov_deg']!=64: raise ValueError('Mapillary common-view mismatch')
            if binding(r['path'])['sha256']!=r['sha256']: raise ValueError('Mapillary view SHA mismatch')
            mview[(r['key'],r['variant'],r['phase_deg'])].append(int(r['view_index']))
        if len(mview)!=16 or any(sorted(v)!=[0,1,2,3] for v in mview.values()): raise ValueError('Mapillary four-view phase support incomplete')
        existing={p['key'] for p in catalog['panoramas']}
        for p in mc['panoramas']:
            if p['key'] in existing: raise ValueError('Mapillary capture duplicates prior catalog')
            p['requested_stl_types']=[33]
            p['pair_memberships']=[{'group':'mapillary_other_month','group_id':row['group_id'],'seed_id':row['seed_id']} for row in mc['pair_groups']['mapillary_other_month'] if p['key'] in row['members']]
            catalog['panoramas'].append(p)
        for row in mc['pair_groups']['mapillary_other_month']:
            row['pair_record']={'conservative_min_gap_days':None,'acquisition_sequences':row['acquisition_sequences']}
        catalog['pair_groups']['mapillary_other_month']=mc['pair_groups']['mapillary_other_month']
        for (key,var,deg),views in mview.items():
            (render if deg==0 else phase)['records'].append({'key':key,'variant':var,'status':'complete'})
        pixel['rows'] += [r for r in mq['rows'] if r['phase_deg']==0]
        mapillary_phase_qc_rows=[r for r in mq['rows'] if r['phase_deg']==45]
    else: mapillary_phase_qc_rows=[]

    panos={p['key']:p for p in catalog['panoramas']}
    complete={(r['key'],r['variant']) for r in render['records'] if r['status']=='complete'}
    phase_complete={(r['key'],r['variant']) for r in phase['records'] if r['status']=='complete'}
    qc={(r['key'],r['variant']):bool(r['any_magenta_glitch']) for r in pixel['rows']}
    phase_qc={}
    if args.phase45_pixel_qc:
        phase_qc.update({(r['key'],r['variant']):bool(r['any_magenta_glitch']) for r in load(args.phase45_pixel_qc)['rows']})
    if args.targeted_phase45_pixel_qc:
        phase_qc.update({(r['key'],r['variant']):bool(r['any_magenta_glitch']) for r in load(args.targeted_phase45_pixel_qc)['rows']})
    phase_qc.update({(r['key'],r['variant']):bool(r['any_magenta_glitch']) for r in mapillary_phase_qc_rows})
    content={}
    if args.content_audit:
        audit=load(args.content_audit)
        if audit['schema']!='pre_effect_panorama_content_exclusion_audit_v1' or audit['summary']['captures_reviewed']!=len(panos):
            raise ValueError('content audit schema/coverage mismatch')
        if audit['input_bindings']['graph']['sha256']!='896e6b52a4257f41c900e6b7d3ddea2afc7e53fdeaf2ad2daf4656828654a64e':
            raise ValueError('content audit not bound to reviewed pre-clarification r2 graph')
        content={r['capture_key']:r for r in audit['rows']}
        if set(content)!=set(panos) or sum(r['tunnel']=='yes' for r in content.values())!=18 or any(r['tunnel'] not in ('yes','no') or r['ambiguity'] is not None for r in content.values()):
            raise ValueError('content audit incomplete or ambiguous')
        if any(r['other_policy_exclusions'] and r['other_policy_exclusions']!=['source_corruption_magenta_glitch'] for r in content.values()):
            raise ValueError('unimplemented content exclusion type')
    road={r['group_id']:r['same_physical_road_level_visual'] for r in view['pairs']}
    roster=[]; issues=[]
    for group,rows in catalog['pair_groups'].items():
      for row in rows:
        gid=row['group_id']; members=row['members']
        if len(members)!=2 or any(k not in panos for k in members):
            issues.append({'group_id':gid,'reason':'missing_or_wrong_member_count'}); continue
        a,b=members
        if a==b: issues.append({'group_id':gid,'reason':'same_capture'}); continue
        pa,pb=panos[a],panos[b]; ma,mb=month(pa),month(pb)
        if (ma,a)>(mb,b): a,b=b,a;pa,pb=pb,pa;ma,mb=mb,ma
        ea,na=float(pa['metadata']['E']),float(pa['metadata']['N']); eb,nb=float(pb['metadata']['E']),float(pb['metadata']['N'])
        d=math.hypot(ea-eb,na-nb)
        source_d=float(row['actual_distance_m'])
        if not math.isclose(d,source_d,rel_tol=0,abs_tol=0.02):
            issues.append({'group_id':gid,'reason':'source_distance_disagrees_with_EN','source_distance_m':source_d,'recomputed_distance_m':d})
        posok=all(p['metadata']['position_checks']['eligible_position'] and row['stl_type'] in p['metadata']['position_checks']['STL_type_ids_covering'] for p in (pa,pb))
        gap=row.get('pair_record',{}).get('conservative_min_gap_days')
        if gap is None and group!='crossprovider':
            # Month-only dates: latest possible old observation to earliest new.
            y,m=map(int,ma.split('-')); ny,nm=map(int,mb.split('-'))
            old_last=(date(y+(m==12),m%12+1,1)-timedelta(days=1))
            gap=(date(ny,nm,1)-old_last).days

        temporal=group!='crossprovider'
        baseok=d<=10 and posok and (not temporal or (gap is not None and float(gap)>=365))
        # Use the exact source pair's category; two-provider rows stay separate.
        if group=='apple_primary': arm='apple_same_road' if road.get(gid)=='yes' else ('apple_road_level_control' if road.get(gid)=='no' else 'apple_road_level_unknown')
        elif group=='google_primary': arm='google_same_month' if ma[5:]==mb[5:] else 'google_primary_month_mismatch'
        elif group=='google_other_month': arm='google_other_month'
        elif group=='mapillary_other_month': arm='mapillary_other_month'
        else: arm='crossprovider'
        for var in variant_for_pair(a,b,complete):
            glitch=qc.get((a,var),False) or qc.get((b,var),False)
            # Missing pixel QC is unknown, never a clean pass.
            pixelknown=(a,var) in qc and (b,var) in qc
            pre_tunnel_eligible=baseok and pixelknown and not glitch and arm not in ('apple_road_level_unknown','google_primary_month_mismatch')
            tunnel_hit=bool(content) and (content[a]['tunnel']=='yes' or content[b]['tunnel']=='yes')
            eligible=pre_tunnel_eligible and not tunnel_hit
            if temporal: stratum=[int(row['stl_type']),ma,mb,provider(a),var]
            else: stratum=[int(row['stl_type']),[provider(a),ma],[provider(b),mb],var]
            roster.append({'id':gid+'@'+var,'group_id':gid,'source_group':group,'arm':arm,'seed_id':row['seed_id'],'stl_type':int(row['stl_type']),'variant':var,'a':a,'b':b,'month_a':ma,'month_b':mb,'provider_a':provider(a),'provider_b':provider(b),'conservative_gap_days':gap,'repeat_offset_m':d,'source_reported_offset_m':source_d,'midpoint_EN':[(ea+eb)/2,(na+nb)/2],'stratum':stratum,'render_complete':True,'pixel_qc_known':pixelknown,'magenta_glitch':glitch,'road_level':road.get(gid),'acquisition_sequence_pair':row.get('acquisition_sequences'),'base_eligible':baseok,'pre_tunnel_eligible':pre_tunnel_eligible,'tunnel_interior_endpoint':tunnel_hit,'eligible':eligible,'phase45_available':all((k,var) in phase_complete for k in (a,b)),'phase45_clean':all((k,var) in phase_complete and (k,var) in phase_qc and not phase_qc[(k,var)] for k in (a,b))})
        if not variant_for_pair(a,b,complete):
            issues.append({'group_id':gid,'reason':'no_common_complete_render_variant'})
    # A dependency component joins alternate memberships that share a capture or
    # represent the same <=20 m local position. It is descriptive, not N.
    parent=list(range(len(roster)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):
        i,j=find(i),find(j)
        if i!=j: parent[max(i,j)]=min(i,j)
    bycap=defaultdict(list)
    for i,p in enumerate(roster):
        bycap[p['a']].append(i);bycap[p['b']].append(i)
    for ii in bycap.values():
        for j in ii[1:]: union(ii[0],j)
    if roster:
        xy=np.array([p['midpoint_EN'] for p in roster],dtype=np.float64)
        for i,j in cKDTree(xy).query_pairs(20.,output_type='ndarray'): union(int(i),int(j))
    labels={r:min(roster[i]['id'] for i in range(len(roster)) if find(i)==r) for r in {find(i) for i in range(len(roster))}}
    for i,p in enumerate(roster): p['dependency_component']=labels[find(i)]
    # Preserve all feasible contrast edges, including overlaps. Graph choice is fixed pre-effects.
    by=defaultdict(list)
    for p in roster:
      if p['eligible']: by[(p['arm'],p['variant'],json.dumps(p['stratum'],separators=(',',':')))].append(p)
    graphs=[]
    for (arm,var,stratum),places in sorted(by.items()):
      coords=np.array([p['midpoint_EN'] for p in places],dtype=np.float64)
      pairs=cKDTree(coords).query_pairs(20000.,output_type='ndarray') if len(places)>1 else np.empty((0,2),dtype=np.int64)
      cand=defaultdict(list)
      for i,j in pairs:
        p,q=places[int(i)],places[int(j)]
        sep=float(np.linalg.norm(coords[i]-coords[j]))
        for name,lo,hi in SCALES:
          if lo<=sep<hi:
            ids=sorted([p['id'],q['id']]); cand[name].append({'place_a':ids[0],'place_b':ids[1],'distance_m':sep,'component_a':p['dependency_component'] if p['id']==ids[0] else q['dependency_component'],'component_b':q['dependency_component'] if q['id']==ids[1] else p['dependency_component']})
            break
      byid={p['id']:p for p in places}
      for name,lo,hi in SCALES:
        raw=sorted(cand[name],key=lambda x:(x['distance_m'],x['place_a'],x['place_b']))
        usedcaps=set(); centres=[]; selected=[]
        for e in raw:
          p,q=byid[e['place_a']],byid[e['place_b']]
          caps={p['a'],p['b'],q['a'],q['b']}
          if len(caps)!=4 or usedcaps & caps: continue
          endpoints=[p['midpoint_EN'],q['midpoint_EN']]
          if any(math.dist(c,z)<20 for c in endpoints for z in centres): continue
          selected.append(e); usedcaps.update(caps); centres.extend(endpoints)
        graphs.append({'arm':arm,'variant':var,'stratum':json.loads(stratum),'scale':name,'eligible_places':len(places),'raw_edges':raw,'selected_edges':selected,'raw_edge_count':len(raw),'selected_edge_count':len(selected),'selected_distinct_captures':len(usedcaps),'selected_distinct_places':2*len(selected),'phase45_selected_edges':sum(byid[e['place_a']]['phase45_clean'] and byid[e['place_b']]['phase45_clean'] for e in selected)})
    selected_capture_counts=Counter();selected_place_counts=Counter()
    for g in graphs:
        for e in g['selected_edges']:
            for pid in (e['place_a'],e['place_b']):
                selected_place_counts[pid]+=1
                pp=next(p for p in roster if p['id']==pid)
                selected_capture_counts[pp['a']]+=1;selected_capture_counts[pp['b']]+=1
    overlap_across_graphs={'shared_capture_ids':sorted(k for k,v in selected_capture_counts.items() if v>1),'shared_place_ids':sorted(k for k,v in selected_place_counts.items() if v>1),'distinct_selected_captures':len(selected_capture_counts),'distinct_selected_places':len(selected_place_counts),'edge_memberships':sum(g['selected_edge_count'] for g in graphs)}
    capture_roster=[{'key':k,'provider':provider(k),'capture_month':month(p),'date_precision':p['metadata']['capture_date']['precision'],'EN':[float(p['metadata']['E']),float(p['metadata']['N'])],'requested_stl_types':p['requested_stl_types'],'visual_tunnel_classification':content[k]['tunnel'] if content else 'not_audited','render_variants':sorted(v for kk,v in complete if kk==k),'phase45_variants':sorted(v for kk,v in phase_complete if kk==k),'phase45_qc_clean_variants':sorted(v for kk,v in phase_complete if kk==k and (kk,v) in phase_qc and not phase_qc[(kk,v)]),'pair_memberships':[m['group_id'] for m in p['pair_memberships']]} for k,p in sorted(panos.items())]
    result={'schema':'panorama_repeat_metadata_graph_v1','capture_roster':capture_roster,'overlap_across_graphs':overlap_across_graphs,'input_bindings':bind,'source_sha256':binding(SRC)['sha256'],'fixed_scales_m':SCALES,'selection':'KDtree sparse, ascending distance then IDs; per graph no shared capture and all selected place midpoints >=20 m apart','dependency_component_definition':'Local capture or <=20 m place-position connectivity only; not acquisition-campaign independence. Exact ordered months are campaign proxies.','roster':roster,'graphs':graphs,'issues':issues,'counts':{'catalog_captures':len(panos),'original_catalog_captures':original_capture_count,'added_targeted_captures':len(panos)-original_capture_count,'original_pair_memberships':original_pair_count,'pair_memberships':sum(map(len,catalog['pair_groups'].values())),'rendered_roster':len(roster),'unrendered_pair_memberships':sum(x['reason']=='no_common_complete_render_variant' for x in issues),'eligible_roster':sum(p['eligible'] for p in roster),'pre_tunnel_eligible_roster':sum(p['pre_tunnel_eligible'] for p in roster),'tunnel_capture_count':sum(r['tunnel']=='yes' for r in content.values()) if content else None,'tunnel_endpoint_pair_memberships':sum(p['tunnel_interior_endpoint'] for p in roster),'new_tunnel_excluded_roster':sum(p['pre_tunnel_eligible'] and p['tunnel_interior_endpoint'] for p in roster),'excluded_glitch_roster':sum(p['magenta_glitch'] for p in roster),'excluded_road_level_control':sum(p['arm']=='apple_road_level_control' for p in roster),'selected_edges':sum(g['selected_edge_count'] for g in graphs),'raw_edges':sum(g['raw_edge_count'] for g in graphs)}}
    out=Path(args.out); dump(out/'graph.json',result)
    dump(out/'preflight.json',{'schema':'panorama_repeat_graph_preflight_v1','graph':binding(out/'graph.json'),'source':binding(SRC),'inputs':bind,'feature_values_read':False,'graph_review_required_before_analyze':True,'resource_ceiling':{'cpu_seconds':300,'wall_seconds':600,'rss_gib':2,'threads':1}})
    print(json.dumps({'out':str(out),'counts':result['counts'],'graphs_with_selected':sum(bool(g['selected_edges']) for g in graphs),'selected_by_arm':dict(Counter({a:sum(g['selected_edge_count'] for g in graphs if g['arm']==a) for a in {p['arm'] for p in roster}}))}))

def emit_flat(args):
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    specs=[('original',BASE/'matched_views_r1/manifest.json',0),('original',BASE/'matched_views_google_phase45_r1/manifest.json',45),('targeted',BASE/'targeted_images_r1/matched_views_r1/manifest.json',0),('targeted',BASE/'targeted_images_r1/matched_views_google_phase45_r1/manifest.json',45)]
    rows=[];inputs={}
    for cohort,mp,deg in specs:
        inputs[f'{cohort}_phase{deg}']=binding(mp)
        mm=load(mp)
        for r in mm['records']:
            if r['status']!='complete': continue
            pp=mp.parent/'panoramas'/(r['key'].replace(':','_')+'__'+r['variant']+'.json')
            pm=load(pp)
            if pm['status']!='complete' or len(pm['views'])!=4: raise ValueError('incomplete view manifest')
            pb=binding(pp)
            for v in pm['views']:
                ip=Path(v['path'])
                if not ip.is_file() or ip.stat().st_size!=v['bytes'] or v['width']!=518 or v['height']!=518: raise ValueError('view missing or geometry mismatch')
                rows.append({'capture_key':r['key'],'key':r['key'],'provider':provider(r['key']),'cohort':cohort,'variant':r['variant'],'phase':'phase0' if deg==0 else 'phase45','view_index':int(v['index']),'image_path':str(ip),'path':str(ip),'sha256':v['sha256'],'bytes':v['bytes'],'width':518,'height':518,'fov_deg':pm['fov_deg'],'view_manifest_sha256':pb['sha256']})
    mp=BASE/'mapillary_images_r2/views_flat_with_seed.jsonl';inputs['mapillary_views_flat']=binding(mp)
    for line in mp.read_text().splitlines():
        if not line.strip(): continue
        r=json.loads(line); ip=Path(r['path'])
        if not ip.is_file() or ip.stat().st_size!=r['bytes'] or r['width']!=518 or r['height']!=518: raise ValueError('Mapillary view missing or geometry mismatch')
        rows.append({'capture_key':r['key'],'key':r['key'],'provider':'mapillary','cohort':'mapillary','seed_id':r['seed_id'],'variant':r['variant'],'phase':'phase0' if r['phase_deg']==0 else 'phase45','view_index':int(r['view_index']),'image_path':str(ip),'path':str(ip),'sha256':r['sha256'],'bytes':r['bytes'],'width':518,'height':518,'fov_deg':r['fov_deg'],'view_manifest_sha256':r['manifest_sha256']})
    keys=Counter((r['capture_key'],r['variant'],r['phase']) for r in rows)
    if any(n!=4 for n in keys.values()) or len(rows)!=1356 or len({r['capture_key'] for r in rows if r['phase']=='phase0'})!=206:
        raise ValueError(f'unexpected flat support: {len(rows)} views, {len(keys)} phase captures')
    rows.sort(key=lambda r:(r['cohort'],r['capture_key'],r['variant'],r['phase'],r['view_index']))
    tmp=out.with_suffix(out.suffix+'.tmp');tmp.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows));os.replace(tmp,out)
    receipt={'schema':'panorama_repeat_flat_views_v1','flat':binding(out),'source':binding(SRC),'inputs':inputs,'counts':{'views':len(rows),'phase0_capture_variants':sum(p=='phase0' for _,_,p in keys),'phase45_capture_variants':sum(p=='phase45' for _,_,p in keys),'distinct_capture_keys':len({k for k,_,_ in keys})},'note':'Rendered image request rows only; no feature effects were read or selected.'}
    dump(out.with_suffix('.receipt.json'),receipt)
    print(json.dumps(receipt['counts']))

EXPECTED_DIMS={'dino':4096,'aim':4096,'vjepa2':1664}
def _feature_vector(path,uid,expected_dim):
    import torch
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if not isinstance(payload,dict) or not {'uid','feature','dim','dtype'}<=set(payload):
        raise ValueError(f'feature payload lacks required provenance: {path}')
    if payload['uid']!=uid or int(payload['dim'])!=expected_dim:
        raise ValueError(f'feature UID/dim mismatch: {path}')
    x=payload['feature']
    if not isinstance(x,torch.Tensor) or x.ndim!=1 or x.numel()!=expected_dim:
        raise ValueError(f'feature must be 1D native dimension {expected_dim}: {path}')
    if str(x.dtype).replace('torch.','')!=str(payload['dtype']).replace('torch.',''):
        raise ValueError(f'feature dtype mismatch: {path}')
    x=x.detach().cpu().numpy().astype(np.float64,copy=False)
    if not np.isfinite(x).all(): raise ValueError(f'nonfinite feature: {path}')
    norm=float(np.linalg.norm(x))
    if not 0.99<=norm<=1.01: raise ValueError(f'view feature not native L2 unit: {path}, norm {norm}')
    return x,norm

def _cosdist(x,y):
    den=float(np.linalg.norm(x)*np.linalg.norm(y))
    return None if den==0 else 1-float(np.dot(x,y))/den

def refresh_pixel_qc(args):
    from PIL import Image
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'archive_ingestion'))
    from reproject_fix import crop_qc_flags
    render=load(args.render); base=Path(args.render).parent; rows=[]
    for r in render['records']:
        if r['status']!='complete': continue
        stem=r['key'].replace(':','_')+'__'+r['variant']+'.json'
        pp=base/'panoramas'/stem; pm=load(pp); flags=[]
        if pm['status']!='complete' or len(pm['views'])!=4: raise ValueError(f'incomplete per-pano render: {pp}')
        for v in pm['views']:
            if binding(v['path'])['sha256']!=v['sha256']: raise ValueError('render image SHA mismatch')
            flags.append(crop_qc_flags(np.asarray(Image.open(v['path']).convert('RGB'))))
        rows.append({'key':r['key'],'variant':r['variant'],'qc_flags_by_view':flags,'any_magenta_glitch':any('magenta_glitch' in f for f in flags),'per_panorama_manifest':binding(pp)})
    q={'schema':'matched_view_pixel_qc_final_v1','rule_source':'scripts/archive_ingestion/reproject_fix.py::crop_qc_flags','rule_source_binding':binding(Path(__file__).resolve().parents[2]/'archive_ingestion/reproject_fix.py'),'render_binding':binding(args.render),'rows':rows,'counts':{'variant_captures':len(rows),'any_magenta_glitch':sum(x['any_magenta_glitch'] for x in rows)}}
    dump(args.out,q);print(json.dumps({'out':args.out,'counts':q['counts']}))

def analyze(args):
    gp=Path(args.graph); graph=load(gp); actual=binding(gp)
    if actual['sha256']!=args.go_graph_sha256: raise SystemExit('GO graph SHA mismatch; no feature read')
    if graph['schema']!='panorama_repeat_metadata_graph_v1': raise SystemExit('wrong graph schema')
    if binding(SRC)['sha256']!=graph['source_sha256']: raise SystemExit('analysis source changed after graph freeze; no feature read')
    for k,v in graph['input_bindings'].items():
        if binding(v['path'])['sha256']!=v['sha256']: raise SystemExit(f'changed pre-feature input {k}; no feature read')
    if 'flat_manifest' not in graph['input_bindings']:
        raise SystemExit('graph lacks bound image flat manifest; no feature read')
    flat_rows=[json.loads(line) for line in Path(graph['input_bindings']['flat_manifest']['path']).read_text().splitlines() if line.strip()]
    flat={}
    for r in flat_rows:
        key=(r['capture_key'],r['variant'],r['phase'],int(r['view_index']))
        if key in flat: raise SystemExit('duplicate bound image row')
        flat[key]=r
    manifest=load(args.features); rows=manifest['rows'] if isinstance(manifest,dict) else manifest
    index={}; feature_bindings=[]; sidecar_bindings=[]; run_bindings={}
    required_fields={'model','capture_key','variant','phase','view_index','uid','image_path','image_sha256','feature_path','feature_sha256','feature_sidecar_path','feature_sidecar_sha256','run_json_path','version_key','manifest_sha256','model_dim','stored_dtype','inference_dtype'}
    for r in rows:
        if not required_fields<=set(r): raise SystemExit(f'feature manifest row missing {sorted(required_fields-set(r))}; no effect read')
        model=r['model']; expected=EXPECTED_DIMS.get(model)
        if expected is None or int(r['model_dim'])!=expected: raise SystemExit(f'unknown/wrong native model dim: {model}; no effect read')
        key=(r['capture_key'],r['variant'],r['phase'],int(r['view_index']))
        f=flat.get(key)
        if f is None or r['image_sha256']!=f['sha256'] or Path(r['image_path']).resolve()!=Path(f['path']).resolve():
            raise SystemExit(f'feature-to-bound-image mismatch: {key}; no effect read')
        uid=f"{r['capture_key']}|{r['variant']}|{r['phase']}|v{int(r['view_index'])}"
        if r['uid']!=uid: raise SystemExit(f'feature UID mismatch: {key}; no effect read')
        ix=(model,)+key
        if ix in index: raise SystemExit(f'duplicate feature row: {ix}; no effect read')
        if not r['feature_sha256'] or not r['feature_sidecar_sha256'] or not r['version_key'] or not r['manifest_sha256']:
            raise SystemExit(f'empty feature provenance: {ix}; no effect read')
        index[ix]=r
    roster={p['id']:p for p in graph['roster']}
    selected_places={p['id'] for g in graph['graphs'] for e in g['selected_edges'] for p in (roster[e['place_a']],roster[e['place_b']])}
    selected={p['a'] for p in roster.values() if p['id'] in selected_places}|{p['b'] for p in roster.values() if p['id'] in selected_places}
    required=set()
    for g in graph['graphs']:
        for e in g['selected_edges']:
            for pid in (e['place_a'],e['place_b']):
                p=roster[pid]
                for key in (p['a'],p['b']):
                    for i in range(4): required.add((key,g['variant'],'phase0',i))
                    if p['phase45_clean']:
                        for i in range(4): required.add((key,g['variant'],'phase45',i))
    models=sorted({k[0] for k in index})
    for model in models:
        missing=required-{k[1:] for k in index if k[0]==model}
        if missing: raise SystemExit(f'{model}: missing {len(missing)} selected required views; no feature read')
    means={}; dims={}; view_norms=defaultdict(list)
    # Sidecar/run validation precedes tensor deserialization for each required row.
    for model in models:
      for key in sorted(selected):
        variants={p['variant'] for p in roster.values() if (p['a']==key or p['b']==key) and p['id'] in selected_places}
        for var in variants:
          for phase in ('phase0','phase45'):
            rr=[index.get((model,key,var,phase,i)) for i in range(4)]
            if any(x is None for x in rr): continue
            vecs=[]
            for x in rr:
                fbd=binding(x['feature_path'])
                if fbd['sha256']!=x['feature_sha256']: raise ValueError('feature SHA mismatch')
                sbd=binding(x['feature_sidecar_path'])
                if sbd['sha256']!=x['feature_sidecar_sha256']: raise ValueError('feature sidecar SHA mismatch')
                sidecar=load(x['feature_sidecar_path'])
                if sidecar.get('uid')!=x['uid'] or sidecar.get('model')!=model or sidecar.get('version_key')!=x['version_key'] or sidecar.get('input_sha256')!=x['image_sha256'] or sidecar.get('feature_sha256')!=x['feature_sha256'] or int(sidecar.get('dim',-1))!=EXPECTED_DIMS[model]:
                    raise ValueError('feature sidecar provenance mismatch')
                if sidecar.get('input_path') is not None and Path(sidecar['input_path']).resolve()!=Path(x['image_path']).resolve(): raise ValueError('feature sidecar image path mismatch')
                rp=x['run_json_path']
                if rp not in run_bindings:
                    run=load(rp)
                    if run.get('model')!=model or run.get('version_key')!=x['version_key'] or run.get('manifest_sha256')!=x['manifest_sha256'] or run.get('status') not in ('complete','completed'):
                        raise ValueError('feature run provenance mismatch')
                    run_bindings[rp]=binding(rp)
                v,norm=_feature_vector(x['feature_path'],x['uid'],EXPECTED_DIMS[model])
                if str(x['stored_dtype']).replace('torch.','')!=str(sidecar.get('stored_dtype',sidecar.get('dtype'))).replace('torch.',''):
                    raise ValueError('stored dtype provenance mismatch')
                feature_bindings.append(fbd);sidecar_bindings.append(sbd);vecs.append(v);view_norms[model].append(norm)
            means[(model,key,var,phase)]=np.mean(np.stack(vecs),axis=0,dtype=np.float64)
            dims[model]=EXPECTED_DIMS[model]
    missing=[]
    outputs=[]
    for model in models:
      for g in graph['graphs']:
        for phase in ('phase0','phase0_paired','phase45','eight_view'):
          if phase!='phase0' and g['arm'] not in ('google_same_month','google_other_month','mapillary_other_month'): continue
          edges=[]; unavailable=0
          for e in g['selected_edges']:
            p,q=roster[e['place_a']],roster[e['place_b']]
            if phase!='phase0' and not (p['phase45_clean'] and q['phase45_clean']):
                unavailable+=1;continue
            def get(k):
                if phase=='eight_view':
                    v0=means.get((model,k,g['variant'],'phase0'));v1=means.get((model,k,g['variant'],'phase45'))
                    return None if v0 is None or v1 is None else (v0+v1)/2
                return means.get((model,k,g['variant'],'phase0' if phase=='phase0_paired' else phase))
            za,zb,wa,wb=[get(k) for k in (p['a'],p['b'],q['a'],q['b'])]
            if any(x is None for x in (za,zb,wa,wb)):
                unavailable+=1;continue
            da=za-wa; db=zb-wb
            c=float(np.dot(da,db)); d=float((np.dot(da,da)+np.dot(db,db))/2)
            residual=float(np.dot(da-db,da-db)/2)
            if not math.isclose(d-c,residual,rel_tol=1e-9,abs_tol=1e-9): raise ValueError('contrast decomposition failed')
            edges.append({'place_a':p['id'],'place_b':q['id'],'captures':[p['a'],p['b'],q['a'],q['b']],'dependency_components':[p['dependency_component'],q['dependency_component']],'matched_stratum':g['stratum'],'acquisition_sequence_pairs':[p.get('acquisition_sequence_pair'),q.get('acquisition_sequence_pair')],'distance_m':e['distance_m'],'C':c,'D':d,'C_over_D':None if d<=0 else c/d,'decomposition_residual':residual,'decomposition_error':(d-c)-residual,'same_place_cosdist_mean':float((_cosdist(za,zb)+_cosdist(wa,wb))/2),'different_place_cosdist_mean':float((_cosdist(za,wa)+_cosdist(zb,wb))/2)})
          sc=float(sum(e['C'] for e in edges));sd=float(sum(e['D'] for e in edges))
          outputs.append({'model':model,'arm':g['arm'],'variant':g['variant'],'stratum':g['stratum'],'scale':g['scale'],'phase':phase,'eligible_places':g['eligible_places'],'graph_edges':g['selected_edge_count'],'measured_edges':len(edges),'missing_edges':unavailable,'sum_C':sc,'sum_D':sd,'alignment':None if sd<=0 else sc/sd,'edges':edges,'population_p_value':None,'population_confidence_interval':None})
    # These are descriptive pooled summaries; repeated captures/places across
    # strata are exposed rather than counted as independent observations.
    grouped=defaultdict(list)
    for row in outputs:
        grouped[(row['model'],row['arm'],row['variant'],row['scale'],row['phase'])].extend(row['edges'])
    aggregates=[]
    for (model,arm,var,scale,phase),edges in sorted(grouped.items()):
        sc=float(sum(e['C'] for e in edges));sd=float(sum(e['D'] for e in edges))
        cap_counts=Counter(k for e in edges for k in e['captures'])
        place_counts=Counter(k for e in edges for k in (e['place_a'],e['place_b']))
        comps=sorted({c for e in edges for c in e['dependency_components']})
        loo=[]
        for comp in comps:
            retained=[e for e in edges if comp not in e['dependency_components']]
            lc=float(sum(e['C'] for e in retained));ld=float(sum(e['D'] for e in retained))
            loo.append({'excluded_component':comp,'remaining_edges':len(retained),'sum_C':lc,'sum_D':ld,'alignment':None if ld<=0 else lc/ld})
        matched_strata=sorted({json.dumps(e['matched_stratum'],sort_keys=True) for e in edges})
        leave_stratum=[]
        for st in matched_strata:
            retained=[e for e in edges if json.dumps(e['matched_stratum'],sort_keys=True)!=st]
            lc=float(sum(e['C'] for e in retained));ld=float(sum(e['D'] for e in retained))
            leave_stratum.append({'excluded_matched_stratum':json.loads(st),'remaining_edges':len(retained),'sum_C':lc,'sum_D':ld,'alignment':None if ld<=0 else lc/ld})
        aggregates.append({'model':model,'arm':arm,'variant':var,'scale':scale,'phase':phase,'measured_edges':len(edges),'sum_C':sc,'sum_D':sd,'alignment':None if sd<=0 else sc/sd,'equal_contrast_same_place_cosdist_mean':None if not edges else float(np.mean([e['same_place_cosdist_mean'] for e in edges],dtype=np.float64)),'equal_contrast_different_place_cosdist_mean':None if not edges else float(np.mean([e['different_place_cosdist_mean'] for e in edges],dtype=np.float64)),'distinct_captures':len(cap_counts),'distinct_places':len(place_counts),'distinct_dependency_components':len(comps),'distinct_known_acquisition_sequence_pairs':len({tuple(z) for e in edges for z in e['acquisition_sequence_pairs'] if z}),'shared_captures_across_strata':sorted(k for k,v in cap_counts.items() if v>1),'shared_places_across_strata':sorted(k for k,v in place_counts.items() if v>1),'leave_one_local_dependency_component':loo,'leave_one_matched_stratum':leave_stratum,'ordered_months_are_campaign_proxy':True,'population_p_value':None,'population_confidence_interval':None})
    phase_sensitivity=[]
    for (model,key,var,phase),v0 in sorted(means.items()):
        if phase!='phase0' or not (key.startswith('google:') or key.startswith('mapillary:')): continue
        v1=means.get((model,key,var,'phase45'))
        if v1 is None: continue
        phase_sensitivity.append({'model':model,'capture_key':key,'variant':var,'phase0_phase45_l2':float(np.linalg.norm(v0-v1)),'phase0_norm':float(np.linalg.norm(v0)),'phase45_norm':float(np.linalg.norm(v1))})
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    dump(out/'results.json' ,{'schema':'panorama_repeat_fp64_contrasts_v1','graph':actual,'features_manifest':binding(args.features),'model_dimensions':dims,'view_norm_ranges':{m:[min(v),max(v)] for m,v in view_norms.items()},'mean_norms':[{'model':m,'capture_key':k,'variant':v,'phase':ph,'norm':float(np.linalg.norm(x))} for (m,k,v,ph),x in sorted(means.items())],'feature_sidecar_bindings':sidecar_bindings,'run_bindings':run_bindings,'results':outputs,'aggregates':aggregates,'phase_sensitivity':phase_sensitivity,'missing_phase0':missing,'feature_file_bindings':feature_bindings,'no_population_p_or_ci':True})
    print(json.dumps({'models':models,'result_rows':len(outputs),'measured_edges':sum(x['measured_edges'] for x in outputs),'missing_phase0':len(missing)}))

def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='mode',required=True)
    p=sub.add_parser('prepare'); p.add_argument('--content-audit');p.add_argument('--flat-manifest');p.add_argument('--mapillary-catalog');p.add_argument('--mapillary-views');p.add_argument('--mapillary-qc');p.add_argument('--mapillary-receipt');p.add_argument('--acquisition-receipt');p.add_argument('--phase45-pixel-qc');p.add_argument('--targeted-phase45-pixel-qc');p.add_argument('--targeted-catalog',default=str(BASE/'targeted_images_r1/selected_metadata.json'));p.add_argument('--targeted-render',default=str(BASE/'targeted_images_r1/matched_views_r1/manifest.json'));p.add_argument('--targeted-phase45',default=str(BASE/'targeted_images_r1/matched_views_google_phase45_r1/manifest.json'));p.add_argument('--targeted-final',default=str(BASE/'targeted_images_r1/final.json')); p.add_argument('--catalog',default=str(BASE/'selected_metadata.json'));p.add_argument('--render',default=str(BASE/'matched_views_r1/manifest.json'));p.add_argument('--viewpoint-qc',default=str(BASE/'matched_views_r1/viewpoint_qc.json'));p.add_argument('--pixel-qc',default=str(BASE/'matched_views_r1/pixel_qc.json'));p.add_argument('--phase45',default=str(BASE/'matched_views_google_phase45_r1/manifest.json'));p.add_argument('--out',default=str(BASE/'panorama_repeat_analysis_r1'))
    z=sub.add_parser('emit-flat');z.add_argument('--out',default=str(BASE/'panorama_repeat_analysis_final_r2/views_flat.jsonl'))
    f=sub.add_parser('refresh-pixel-qc');f.add_argument('--render',default=str(BASE/'matched_views_r1/manifest.json'));f.add_argument('--out',default=str(BASE/'panorama_repeat_analysis_r1/pixel_qc_final.json'))
    q=sub.add_parser('analyze');q.add_argument('--graph',required=True);q.add_argument('--features',required=True);q.add_argument('--go-graph-sha256',required=True);q.add_argument('--out',required=True)
    args=ap.parse_args(); {'prepare':prepare,'emit-flat':emit_flat,'refresh-pixel-qc':refresh_pixel_qc,'analyze':analyze}[args.mode](args)
if __name__=='__main__':main()
