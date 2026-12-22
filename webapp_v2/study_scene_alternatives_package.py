#!/usr/bin/env python3
"""Package bound, reviewed single-scene alternatives; does not select scenes."""
import json,hashlib,shutil,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/human_study_20261001/scene_alternatives_20261016'
DATA=Path('/media/jubooz/EXTERNAL_2/human_study_scene_alternatives_20261016')
DEST=DATA/'website_release'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')

def main():
 DEST.mkdir(parents=True,exist_ok=True);(DEST/'media').mkdir(exist_ok=True)
 photos=read(OUT/'PHOTOS.json');review=read(OUT/'VISUAL_REVIEW.json');geos=read(OUT/'GEOGRAPHY.json');comb=read(OUT/'COMBINATIONS.json');panos=read(OUT/'PANORAMAS.json')
 assert all(d['complete'] for d in [photos,review,geos,comb,panos])
 assert sha(OUT/'PHOTOS.json')==review['binding']
 for path,h in comb['bindings'].items():assert sha(Path(path))==h
 rev={r['capture_id']:r for r in review['records']};geo={r['capture_id']:r for r in geos['records']};pan={int(r['location_id']):r for r in panos['records']}
 original=read(ROOT/'outputs/human_study_20261001/full_database_sets_20261014/website_release/SOURCE_MANIFEST.json')['public']['sets'][2]
 assert original['label']=='Option C'
 previous=set(comb['base'])|{1495833,1383358,1444482,850228,261804,336249}
 assets={}
 def asset(p,expected=None):
  p=Path(p);assert p.is_file() and not p.is_symlink();h=sha(p)
  if expected:assert h==expected
  rel='media/'+h[:24]+p.suffix.lower();dst=DEST/rel
  if not dst.exists():shutil.copy2(p,dst)
  assert sha(dst)==h;assets[rel]=dict(source=str(p),sha256=h,bytes=p.stat().st_size);return rel
 scenes=[]
 for r in photos['records']:
  cid=r['capture_id'];v=rev[cid]
  if not v['include']:continue
  assert r['validation']['status']=='matched' and r['validation']['missing_views']==0
  ph=r['photo'];g=geo[cid];proposal=r['proposal'];md=r['exact_metadata'][0]
  views=[]
  for pic in ph['views']:
   assert pic['identity_status']=='identical'
   f=Path(photos['photo_root'])/'images'/f"{pic['global_index']}.jpg"
   views.append(dict(file=asset(f,pic['image_sha256']),global_index=pic['global_index'],caption=f"Original {pic['source'].title()} camera view {pic['global_index']}; {pic['n_usable']}/64 retained model cells. Provider blur retained."))
  med=dict(kind='original',files=views)
  if cid in pan and pan[cid]['ready']:
   pr=pan[cid];assert pr['pano_id']==str(md['pano_id']) and not pr['nearby_substitution']
   med=dict(kind='panorama',files=[dict(file=asset(pr['image'],pr['image_sha256']),caption=f"Exact Apple panorama {pr['pano_id']}; provider faces stitched and pose-levelled. Original blur retained; location preview, not newly scored pixels.")])
  street=g.get('nearest_official_linear_street');name=g['municipality_label_from_nomination']
  if street and street['properties'].get('stn_label'):name+=' · near '+street['properties']['stn_label']
  pops=g.get('nearest_three_road_popups',[]);road=pops[0]['values'] if pops else {}
  access=f"Mapped nearest road: {road.get('Type','not returned')}; owner {road.get('Owner','unknown')}; restriction field {road.get('Restriction','unknown')}. These attributes do not confirm pedestrian access, a safe stationary position or recording permission at the exact camera point. Field reconnaissance remains necessary."
  scene=dict(capture_id=cid,name=name,municipality=g['municipality_label_from_nomination'],e=ph['e'],n=ph['n'],source=md['source'].title(),date=md['capture_date'][:10],pano_id=str(md['pano_id']),tags=v['tags'],observation=v['observation'],alpine_basis=v['alpine_basis'],access_note=access,support=[p['n_usable'] for p in ph['views']],media=med,original_views=views,slot=proposal['slot'],score=proposal['score'],score_ratio=proposal['retained_score_ratio'],replaces=original['singles'][proposal['slot']]['name'],previously_shown=cid in previous,access_evidence_url=g['query']['url'])
  scenes.append(scene)
 for scene in scenes:
  distances=[(math.hypot(scene['e']-t['e'],scene['n']-t['n']),t['capture_id']) for t in scenes if t['capture_id']!=scene['capture_id']]
  dist,cid=min(distances)
  if dist<250:scene['nearby']=dict(capture_id=cid,distance_m=dist,scope='250m is a display annotation, not an eligibility cutoff or independence test.')
 priority=lambda s:0 if 'U' in s['tags'] else 1 if 'E' in s['tags'] else 2 if 'A' in s['tags'] else 3
 scenes.sort(key=lambda s:(priority(s),s['previously_shown'],-s['score'],s['capture_id']))
 by={s['capture_id']:s for s in scenes};examples=[]
 for r in comb['examples']:
  assert len(r['capture_ids'])==6 and len(set(r['capture_ids']))==6 and all(c in by for c in r['capture_ids'])
  assert all(any(t in by[c]['tags'] for c in r['capture_ids']) for t in ['U','E','A'])
  parts=[by[r['capture_ids'][i]]['municipality'] for i in r['changed_slots']]
  examples.append(dict(r,label=' + '.join(dict.fromkeys(parts))))
 scales=read(ROOT/'outputs/human_study_20261001/image_discovery_reselection_20261014/SET_SEARCH_REGISTRATION_ROUND1.json')['distance_scaling']
 public=dict(release='scene-alternatives-20261016',scenes=scenes,examples=examples,base=comb['base'],base_score=comb['base_score'],counts={t:sum(t in s['tags'] for s in scenes) for t in 'UEAFR'},new_count=sum(not s['previously_shown'] for s in scenes),evaluated_sets=comb['evaluated_complete_sets'],scalar_error=comb['scalar_parity_max_error'],distance_scales=scales,scope=comb['scope'])
 src=ROOT/'webapp_v2/study_scene_alternatives'
 html=(src/'index.html').read_text().replace('/*STYLE*/',(src/'style.css').read_text()).replace('/*DATA*/','window.SCENE_OPTIONS='+json.dumps(public,ensure_ascii=False).replace('</','<\/')+';').replace('/*SCRIPT*/',(src/'app.js').read_text())
 assert '/*STYLE*/' not in html and '\u2014' not in html
 (DEST/'index.html').write_text(html);write(DEST/'evidence.json',dict(public,all_evaluated=comb['all_evaluated']));shutil.copy2(OUT/'VISUAL_REVIEW.json',DEST/'review.json')
 bindings={str(OUT/f):sha(OUT/f) for f in ['PHOTOS.json','VISUAL_REVIEW.json','GEOGRAPHY.json','COMBINATIONS.json','PANORAMAS.json']}
 files={str(p.relative_to(DEST)):sha(p) for p in DEST.rglob('*') if p.is_file()}
 write(OUT/'WEBSITE_PACKAGE.json',dict(complete=True,destination=str(DEST),bindings=bindings,assets=assets,files=files,counts=public['counts'],scenes=len(scenes),new_scenes=public['new_count'],examples=len(examples),source_views=sum(len(s['original_views']) for s in scenes),panoramas=sum(s['media']['kind']=='panorama' for s in scenes)))
 print('PACKAGED',len(scenes),'scenes',public['new_count'],'new',len(examples),'sets',len(assets),'assets',flush=True)

if __name__=='__main__':main()
