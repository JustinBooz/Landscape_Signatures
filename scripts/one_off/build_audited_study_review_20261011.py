#!/usr/bin/env python3
"""Publish the preserved proposal with audited limitations and exact-ID panorama options.

This is a review surface, not a new selection or an adoption of extra eligibility rules.
"""
import argparse, hashlib, json, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('/media/jubooz/DISK_4/study_panel_20261010')
LIB = Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009')
sys.path.insert(0, str(Path(__file__).parent))
from study_panel_review_page_20261010 import municipalities, ENV

def clean(x):
    if isinstance(x, dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, np.generic): x=x.item()
    if isinstance(x, float) and not np.isfinite(x): return None
    return x

def public_audit(x):
    if isinstance(x,dict): return {k:public_audit(v) for k,v in x.items()}
    if isinstance(x,list): return [public_audit(v) for v in x]
    if isinstance(x,str) and x.startswith(('/home/','/media/','/tmp/')): return Path(x).name
    return x

def package(dest):
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=True); (dest/'images').mkdir(exist_ok=True)
    sel=BASE/'selection'; proposal=json.loads((sel/'proposal.json').read_text())
    diag=json.loads((sel/'diagnostics.json').read_text())
    frames=pd.read_parquet(sel/'frames.parquet')
    nat=BASE/'national'; ids=np.load(nat/'capture_id.npy',mmap_mode='r'); order=np.argsort(ids)
    lookup={int(c):int(order[np.searchsorted(ids[order],c)]) for c in frames.capture_id.unique()}
    env=np.load(nat/'env10.npy',mmap_mode='r'); east=np.load(nat/'e.npy',mmap_mode='r'); north=np.load(nat/'n.npy',mmap_mode='r')
    caps=list(lookup); names=dict(zip(caps,municipalities([(east[lookup[c]],north[lookup[c]]) for c in caps])))
    inventory=BASE/'panoramas/inventory.json'
    panos={int(r['location_id']):r for r in json.loads(inventory.read_text())['records']} if inventory.exists() else {}
    single={}
    for c in caps:
        row=lookup[c]; fr=frames[frames.capture_id==c].sort_values('view_in_capture').iloc[0]
        pr=panos.get(c,{}); ready=pr.get('ready',False)
        source=Path(pr['image']) if ready else sel/'images'/f'{int(fr.global_index)}.jpg'
        name=f'proposal_{c}{"_pano" if ready else "_preview"}.jpg'
        shutil.copy2(source,dest/'images'/name)
        single[c]=dict(id=str(c),municipality=names[c][0],canton=names[c][1],e=float(east[row]),n=float(north[row]),source=fr.source,date=str(fr.capture_date),
                       image='images/'+name,panorama=ready,availability_reason=pr.get('reason','Acquisition not complete'),metadata=list(env[row]))
    library=json.loads((LIB/'review/data.json').read_text()); pairs={}
    context_file=BASE/'audit_20261011/temporal_context/contexts.json'
    contexts=json.loads(context_file.read_text()) if context_file.exists() else {'rows':[]}
    fields=['built','pre1946_known','mean_footprint','land_entropy','ndvi','forest','water','roads','elevation','population']
    actual={r['before_id']:r for r in contexts['rows']}
    for place in library['temporal']:
        for p in place['pairs']:
            ctx=actual.get(place['before']['id'])
            pairs[p['id']]=dict(id=p['id'],place_id=place['id'],municipality=place['municipality'],canton=place['canton'],e=place['e'],n=place['n'],
                before=dict(id=place['before']['id'],date=place['before']['date'],image=place['before']['panorama']['image']),
                after=dict(id=p['after']['id'],date=p['after']['date'],image=p['after']['panorama']['image']),separation=p['separation'],buildings=p['buildings'],
                metadata=[ctx.get(f) for f in fields] if ctx else None,metadata_coordinate_scope='Actual before-panorama coordinate; current context shared across dates')
    slots=[]
    for i,s in enumerate(proposal['singles']):
        opts=[dict(**single[s['capture_id']],delta=0)]+[dict(**single[a['capture_id']],delta=a['delta_logdet']) for a in proposal['alternatives'][f'single_{i}']]
        slots.append(dict(label=f'S{i+1}',kind='single',options=opts))
    for i,p in enumerate(proposal['pairs']):
        choices=proposal['alternatives'][f'pair_{i}']+proposal.get('temporal_image_variants',{}).get(f'pair_{i}',[])
        seen={p['pair_id']}; opts=[dict(**pairs[p['pair_id']],delta=0,env_offset_m=p['env_offset_m'])]
        for a in choices:
            if a['pair_id'] not in seen:
                opts.append(dict(**pairs[a['pair_id']],delta=a['delta_logdet']))
                seen.add(a['pair_id'])
        slots.append(dict(label=f'P{i+1}',kind='temporal',options=opts))
    audit_names=['score_recipe_audit','selector_review','primary_score_policy','CURRENT_PANEL_METADATA_AUDIT','FIXED_PANEL_EXACT_CONTEXT_SENSITIVITY']
    audits={name:public_audit(json.loads((BASE/'audit_20261011'/f'{name}.json').read_text())) for name in audit_names if (BASE/'audit_20261011'/f'{name}.json').exists()}
    data=clean(dict(slots=slots,proposal=public_audit(proposal),diagnostics=public_audit(diag),fields=ENV,audits=audits,proposal_sha256=hashlib.sha256((sel/'proposal.json').read_bytes()).hexdigest()))
    (dest/'proposal-data.js').write_text('window.STUDY_PROPOSAL='+json.dumps(data,separators=(',',':'),allow_nan=False)+';')
    for name in ['proposal.html','proposal.js','proposal.css']:
        shutil.copy2(ROOT/'study_sites/model_options_20261009'/name,dest/name)
    html=(dest/'proposal.html').read_text()
    for name in ['proposal-data.js','proposal.js','proposal.css','panorama-viewer.js']:
        digest=hashlib.sha256((dest/name).read_bytes()).hexdigest()[:12]
        html=html.replace(name+'"',name+'?v='+digest+'"')
    (dest/'proposal.html').write_text(html)
    return dict(proposed_singles=12,available_panoramas=sum(v['panorama'] for v in single.values()),single_options=len(single),proposal_sha256=data['proposal_sha256'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dest',type=Path);a=p.parse_args();print(json.dumps(package(a.dest)))
