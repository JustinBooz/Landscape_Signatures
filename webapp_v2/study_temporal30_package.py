#!/usr/bin/env python3
"""Publish exact reviewed temporal evidence; does not select or fit representations."""
import json,hashlib,shutil,re,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/human_study_20261001/temporal30_20261015';DATA=Path('/media/jubooz/EXTERNAL_2/human_study_temporal30_20261015');DEST=DATA/'website_release'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def main():
 audit=read(OUT/'FINAL_AUDIT.json');geos=read(OUT/'GEOGRAPHY.json');assert audit['complete'] and audit['count']==30 and geos['complete'] and not geos['errors'];assert len(audit['records'])==30
 for p,h in audit['bindings'].items():assert sha(Path(p))==h
 DEST.mkdir(exist_ok=True);(DEST/'media').mkdir(exist_ok=True);assets={};pairs=[]
 # Display order prioritizes broad visible changes. It is not a quantitative ranking.
 order=['28253823ce752c4b7b9e','547d3b5910bd622730e2','88a739fd1e0af3542bcd','f56d4e38ea23e7e77f9a','ea62113b51ae090985a3','f4234da4adb783d108cf','ba15d3bdd1a014d286af','f86d29285b8b4ae01761','c43d39e5b1e871560cc8','b0653801380db9af34a1','a9817661390e863dbb90','070c33525f8ecf6e1f4d','42e56b14174d1ebee912','334a6d1ef0000edd11e2','ca4257fd249b918ca79f','1319502239fd57a91db5','c79308de54cf208ad692','5439a7b6fde9708ed534','adfffd09d212db104899','ceb278d2c5a4798d0b49','23125e490dd6d006ab4d','07003ff07661b40f1ff6','f13aeafde5f9179f8eb1','f25fd0f888d8349bd7d8','cba5bf1430a52d50effd','996b4bdfe550844c0b43','f27ee8697288e94ed022','cffa742a103c3b5720cd','6647c73ea688b3065d1a','af45515443448bfddbf4']
 stages=set(['ceb278d2c5a4798d0b49','23125e490dd6d006ab4d','07003ff07661b40f1ff6','f13aeafde5f9179f8eb1','f25fd0f888d8349bd7d8','cba5bf1430a52d50effd','996b4bdfe550844c0b43'])
 local=set(['f27ee8697288e94ed022','cffa742a103c3b5720cd','6647c73ea688b3065d1a','af45515443448bfddbf4','5439a7b6fde9708ed534'])
 special={'23125e490dd6d006ab4d':'This camera is 162 m from the previously delivered Via Balestra pair. One qualifying 100 m building record is shared. The views show different foregrounds in the same urban-renewal area; do not treat them as independent projects.', 'adfffd09d212db104899':'This camera is 185 m from the Gliserallee option. Their qualifying 100 m building groups do not overlap, but neighbourhood context is shared.', '42e56b14174d1ebee912':'This camera is 185 m from the Napoleonstrasse option. Their qualifying 100 m building groups do not overlap, but neighbourhood context is shared.', '996b4bdfe550844c0b43':'The later image is a construction site. This is pre-redevelopment to active works, not a completed-development pair.', 'cba5bf1430a52d50effd':'The later 2021 image still includes active construction.', 'f25fd0f888d8349bd7d8':'The older image already contains excavation; roadworks are visible in 2026.', 'f86d29285b8b4ae01761':'The railway and later hedge partly obstruct the lower portions of the new buildings. The nominal 0.05 m camera displacement should not be read as centimetre-accurate surveyed positioning.'}
 for i,cid in enumerate(order,1):
  r=next(x for x in audit['records'] if x['retrieval_pair_id']==cid);g=next(x for x in geos['records'] if x['capture_id']==cid+'_after');v=r['review'];m=r['media'];src=Path(m['image']);assert sha(src)==m['image_sha256'];rel='media/'+m['image_sha256'][:22]+'.jpg';dst=DEST/rel
  if not dst.exists():shutil.copy2(src,dst)
  assert sha(dst)==m['image_sha256'];assets[rel]=dict(sha256=m['image_sha256'],bytes=dst.stat().st_size,source=str(src))
  name=v['place'];
  if cid=='f25fd0f888d8349bd7d8':name='Sierre, near Route de Corin'
  if cid=='af45515443448bfddbf4':
   road=g.get('nearest_three_road_popups',[])
   if road:name='Mendrisio, '+road[0]['values'].get('Street name','residential frontage')
  before=dict(date=r['before_date'],pano_id=r['before_pano_id'],e=r['before_e'],n=r['before_n'],url=f"https://www.google.com/maps/@{r['before_lat']},{r['before_lon']},3a,75y,0h,90t/data=!3m4!1e1!3m2!1s{r['before_pano_id']}!2e2")
  after=dict(date=m['date'][:10],pano_id=r['after_pano_id'],build_id=r['after_build_id'],e=r['after_e'],n=r['after_n'],file=rel,sha256=m['image_sha256'],width=m['width'],height=m['height'])
  road=g.get('nearest_three_road_popups',[]);road=road[0]['values'] if road else {}
  access='Mapped nearby road: '+str(road.get('Type','unavailable'))+'; '+str(road.get('Street name','name unavailable'))+'. Owner: '+str(road.get('Owner','unknown'))+'. Restriction attribute: '+str(road.get('Restriction','unknown'))+'. These map attributes do not establish pedestrian permission or a safe stationary recording position.'
  phase='Construction-stage contrast' if cid in stages else ('Local infill / redevelopment' if cid in local else 'Housing / neighbourhood change')
  pairs.append(dict(id=f'T{i:02}',pair_id=r['pair_id'],retrieval_pair_id=cid,name=name,canton=r['canton'],phase=phase,before=before,after=after,embed=v['embed_url'],separation_m=r['separation_m'],geodesic_separation_m=r['geodesic_separation_m'],metrics=r['metrics'],observation=v['observation'],specific_limit=special.get(cid,''),access_note=access,official_evidence=g['query']['url'],municipality_evidence=g['municipality_evidence'],source_sensitivity=dict(same_provider=False,same_camera_type=False,before_month=int(r['before_date'][5:7]),after_month=int(m['date'][5:7]))))
 public=dict(release='temporal30-20261015',pairs=pairs,scope='30 additional reviewed panorama pairs, not yet jointly scored or standardized for a human study.',checks=audit['checks'],retrieval=dict(regional_centres=80,reused_centres=16,new_centres=64,unique_dated_pairs=18354,regional_review_queue=100,exact_later_panoramas_recovered=98,included=30,explicit_other_decisions=len(read(OUT/'REVIEW_CHECKPOINT.json')['exclusions'])),counts_by_canton=dict(collections.Counter(r['canton'] for r in pairs)),verified_river_pairs=0,source_notes='Provider coordinates have unquantified positional error. GWR data are current surviving registered buildings, not net historical change or necessarily visible buildings.')
 dump(DEST/'evidence.json',public);(DEST/'data.js').write_text('window.TEMPORAL30 = '+json.dumps(public,ensure_ascii=False)+';\n')
 for name in ['index.html','temporal.css','temporal.js']:shutil.copy2(ROOT/'webapp_v2/study_temporal30'/name,DEST/name)
 shutil.copy2(ROOT/'webapp_v2/study_sets/sets.css',DEST/'base.css')
 # Content-addressed URLs prevent cached SPA fallbacks and stale mixed releases.
 html=(DEST/'index.html').read_text();versioned={}
 for name in ['data.js','temporal.js','temporal.css','base.css','evidence.json']:
  f=DEST/name;v=f'{f.stem}.{sha(f)[:12]}{f.suffix}';shutil.copy2(f,DEST/v);html=html.replace(name,v);versioned[name]=v
 # Make the page self-contained so custom-domain asset propagation cannot split a release.
 for name in ['base.css','temporal.css']:
  html=html.replace(f'<link rel="stylesheet" href="{versioned[name]}">','<style>'+ (DEST/name).read_text()+'</style>')
 for name in ['data.js','temporal.js']:
  payload=(DEST/name).read_text();assert '</script' not in payload.lower()
  html=html.replace(f'<script src="{versioned[name]}"></script>','<script>'+payload+'</script>')
 (DEST/'index.html').write_text(html)
 dump(OUT/'VERSIONED_ASSETS.json',versioned)
 dump(OUT/'WEBSITE_PACKAGE.json',dict(complete=True,destination=str(DEST),assets=assets,checks=public['checks'],counts_by_canton=public['counts_by_canton'],bindings={str(p):sha(p) for p in [OUT/'FINAL_AUDIT.json',OUT/'GEOGRAPHY.json',OUT/'PRIOR_OVERLAP_AUDIT.json',Path(__file__)]},files={str(p.relative_to(DEST)):sha(p) for p in DEST.rglob('*') if p.is_file()}));print('PACKAGED',len(pairs),public['counts_by_canton'],sum(x['bytes'] for x in assets.values()))
if __name__=='__main__':main()
