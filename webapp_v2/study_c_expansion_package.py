#!/usr/bin/env python3
"""Package reviewed C variants and separately labelled temporal candidates. No selection."""
import copy, hashlib, json, shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/human_study_20261001/option_c_expansion_20261015'
DATA=Path('/media/jubooz/EXTERNAL_2/human_study_option_c_expansion_20261015')
DEST=DATA/'website_release'
BASE=ROOT/'v2_data/cloudflare_main_v2_20261008/tool'
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')

def main():
 DEST.mkdir(parents=True,exist_ok=True);(DEST/'media').mkdir(exist_ok=True)
 assets={}
 def asset(p,expected=None):
  assert p.is_file(),p
  h=sha(p)
  if expected:assert h==expected,(p,h,expected)
  rel='media/'+h[:22]+p.suffix.lower();dst=DEST/rel
  if not dst.exists():shutil.copy2(p,dst)
  assert sha(dst)==h
  assets[rel]={'sha256':h,'bytes':p.stat().st_size,'source':str(p)};return rel
 base_manifest=ROOT/'outputs/human_study_20261001/full_database_sets_20261014/website_release/SOURCE_MANIFEST.json'
 bm=read(base_manifest);base=copy.deepcopy(bm['public']['sets'][2]);assert base['label']=='Option C'
 def base_scene(s):
  for f in s['media']['files']+s.get('original_views',[]):f['file']=asset(BASE/f['file'])
  return s
 for s in base['singles']:base_scene(s)
 for p in base['temporal_pairs']:
  base_scene(p['before']);base_scene(p['after'])
 base.update(id='c0',label='C · unchanged',change='Original comparison set',condition='Urban street, housing edge and other landscape conditions')
 audit=read(OUT/'C_EXCHANGE_AUDIT.json');reviews=read(OUT/'C_VISUAL_REVIEW.json');photos=read(OUT/'C_ALTERNATIVE_PHOTOS.json');geos=read(OUT/'EXPANSION_GEOGRAPHY.json')
 assert audit['complete'] and reviews['complete']
 assert sha(Path(audit['source']))==audit['source_sha256']
 assert len(audit['records'])==96
 sets=[base]
 configs=[(1495833,'C1 · Zürich street','Zürich · near Zwyssigstrasse','Urban apartment street'),(1383358,'C2 · Zürich courtyard','Zürich · near Agnesstrasse','Urban courtyard / access lane'),(1444482,'C3 · Genève boulevard','Genève · Avenue du Bouchet','Urban boulevard'),(850228,'C4 · Bern housing','Bern · residential access lane','Urban residential access'),(261804,'C5 · Staffelbach edge','Staffelbach · Dorfstrasse','Village / settlement edge'),(336249,'C6 · Wigoltingen edge','Wigoltingen · Illharterstrasse','Housing / open-land edge')]
 for j,(cid,label,name,morph) in enumerate(configs,1):
  review=next(x for x in reviews['records'] if x['capture_id']==cid);assert review['decision']=='include'
  pr=next(x for x in photos['records'] if x['capture_id']==cid);assert pr['validation']['status']=='matched'
  proposal=next(x for x in audit['records'] if x['capture_id']==cid and x['slot']==review['slot'])
  geo=next(x for x in geos['records'] if x['capture_id']=='c_'+str(cid));ph=pr['photo'];md=pr['exact_metadata'][0]
  original=[]
  for v in ph['views']:
   assert v['identity_status']=='identical'
   f=Path(photos['photo_root'])/'images'/f"{v['global_index']}.jpg"
   original.append(dict(file=asset(f,v['image_sha256']),caption=f"Exact scored camera view {v['global_index']}; {v['n_usable']}/64 retained cells. Original view, no generated pixels."))
  rec=read(DATA/'panoramas'/f'c_{cid}.json')
  media=dict(kind='original',files=original)
  if rec['ready']:
   assert rec['pano_id']==md['pano_id'] and not rec['nearby_substitution']
   media=dict(kind='panorama',files=[dict(file=asset(Path(rec['image']),rec['image_sha256']),caption=f"Exact Apple Look Around panorama {rec['pano_id']}; provider faces stitched and pose-levelled, original blur retained. Location preview, not newly scored pixels.")])
  road=geo['nearest_three_road_popups'][0]['values'] if geo.get('nearest_three_road_popups') else {}
  access='Official map: '+str(road.get('Type','road type unavailable'))+'; owner '+str(road.get('Owner','unknown'))+'; restriction field '+str(road.get('Restriction','unknown'))+'. Map attributes do not confirm a safe stationary camera point or recording permission. Field reconnaissance is required.'
  if cid in [850228,1383358]:access+=' The photographed lane/courtyard may be private; permission and safe access remain unresolved.'
  scene=dict(capture_id=cid,name=name,municipality=geo['municipality_label_from_nomination'],e=ph['e'],n=ph['n'],source=ph['source'].title(),date=md['capture_date'][:10],pano_id=md['pano_id'],supported_views=ph['supported_views'],usable_cells=sum(v['n_usable'] for v in ph['views'])/len(ph['views']),morphology=morph,changed=True,media=media,original_views=original,study_role=review['reason'],access_note=access,limits=['This preference review concerns visible urban or settlement-edge character, not a validated interpretation of the model coordinates.','The score uses the frozen supported camera views. Full panoramas may show additional material.'],official_access_evidence_url=geo['query']['url'])
  st=copy.deepcopy(base);old=st['singles'][proposal['slot']]['name'];st['singles'][proposal['slot']]=scene
  for k,s in enumerate(st['singles']):
   if not s.get('changed'):s['study_role']='Unchanged from Option C. Retained for comparison with the replacement scene and the two approved temporal pairs.'
  st.pop('comparisons',None)
  st.update(id=f'c{j}',label=label,score=proposal['score'],change=f"Replace {old} with {name}",condition=morph,rationale=f"One-scene variant of C: {name} replaces {old}. Five other singles and both approved temporal pairs remain unchanged.")
  assert [s['capture_id'] for s in st['singles']]==proposal['set_capture_ids']
  sets.append(st)
 near=read(OUT/'NEAR_FIELD_MEDIA.json');tr=read(OUT/'TEMPORAL_VISUAL_REVIEW.json');ng=read(OUT/'NEAR_FIELD_GEOGRAPHY.json');temporal=[]
 for review in tr['records']:
  r=next(x for x in near['records'] if x['pair']['pair_id']==review['pair_id']);p=r['pair'];receipt=r['after']
  assert receipt['ready'] and not receipt['nearby_substitution'] and p['separation_m']<=10
  assert review['before_pano_id']==p['before_pano_id'] and review['after_pano_id']==receipt['pano_id']
  assert p['before_pano_id'] in review['google_embed_url']
  after=dict(name=review['name']+' · later',e=p['after_e'],n=p['after_n'],date=receipt['date'][:10],pano_id=p['after_pano_id'],media=dict(kind='panorama',files=[dict(file=asset(Path(receipt['image']),receipt['image_sha256']),caption=f"Exact Apple Look Around panorama {p['after_pano_id']}, {receipt['date'][:10]}; source faces stitched, north-centred and pose-levelled. Provider blur retained.")]))
  geo=next(x for x in ng['records'] if x['capture_id']==p['pair_id']+'_after')
  record=dict(site=p['site'],pair_id=p['pair_id'],name=review['name'],separation_m=p['separation_m'],before=dict(e=p['before_e'],n=p['before_n'],date=p['before_date'],pano_id=p['before_pano_id'],url=p['before_panorama_url']),after=after,embed=review['google_embed_url'],metrics=p['metrics'],observation=review['observation'],limits=review['limits'],access_note=geo['access_interpretation']+' Safe stationary position and recording permission are not confirmed.',sources=[])
  if p['site']=='ti_01':record['sources'].append(dict(url='https://www.bellinzona.ch/Relazione-della-Commissione-delledilizia-sul-MM-116-Sistemazione-di-via-Pratocarasso-tratto-via-Varrone-via-Vallone-Credito-dopera-6856f600',label='Bellinzona building commission, 4 June 2018',finding='The municipality described two major housing projects approaching completion in Pratocarasso, totalling about 300 apartments. This corroborates neighbourhood development; it does not identify every building counted around this camera.'))
  temporal.append(record)
 rivers=[
  dict(name='Sevelerbach, Sevelen',project='300 m revitalized in early 2025',url='https://aquaviva.ch/de/medien?catid=15&id=1278:mehr-natur-fuer-sevelen&view=article',result='Retrieved Apple imagery is from 2021; Google histories include 2013, 2023 and 2024. No post-work panorama was found in the queried area.'),
  dict(name='Geisslibach, Willisdorf',project='Weir removal and 150 m revitalization in 2023',url='https://aquaviva.ch/de/aktuelles/fluss-frei-fuer-den-geisslibach',result='Apple 2025 imagery exists, but the closest qualifying retrieved post-work position is about 303 m from the documented weir endpoint. It has not been shown to depict the intervention.'),
  dict(name='Haselbach, Maschwanden',project='80 m project completed in 2026',url='https://aquaviva.ch/de/aktuelles/staudenknoeterich-weg-haselbach-revitalisiert',result='Retrieved Apple imagery is from 2021; Google histories from 2014 and 2023. No panorama after the 2026 works was found.'),
  dict(name='Talent, Saint-Barthélemy',project='Old mill weir removed in 2022',url='https://www.aquaviva.ch/images/downloads/jahresbericht-2022-aqua-viva.pdf',result='The approximate mill-area query found Apple 2021 and Google 2014 imagery. The exact weir footprint and a post-work view are still unverified.'),
  dict(name='Altbach, Dietlikon',project='80 cm weir removed in 2025',url='https://aquaviva.ch/de/aktuelles/fische-muessen-wandern',result='Google 2022/2023 and Apple through 2026 are available around the approximate river centre. The removed weir has not been located precisely, so no restoration pair is claimed.')]
 public=dict(release='option-c-expansion-20261015',sets=sets,temporal=temporal,rivers=rivers,scope='Six conditional C substitutions with unchanged approved pairs. Four additional temporal candidates, not yet whole-set scored.',checks=dict(retained_scalar_exchanges=96,exact_single_photo_reviews=18,shown_new_single_scenes=6,shown_temporal_pairs=4,verified_restoration_pairs=0))
 for s in sets:assert len(s['singles'])==6 and len(s['temporal_pairs'])==2
 (DEST/'data.js').write_text('window.C_EXPANSION = '+json.dumps(public,ensure_ascii=False)+';\n')
 dump(DEST/'evidence.json',public)
 for name in ['index.html','expansion.css','expansion.js']:shutil.copy2(ROOT/'webapp_v2/study_c_expansion'/name,DEST/name)
 shutil.copy2(ROOT/'webapp_v2/study_sets/sets.css',DEST/'base.css')
 bindings={str(p):sha(p) for p in [base_manifest,Path(audit['source']),OUT/'C_EXCHANGE_AUDIT.json',OUT/'C_VISUAL_REVIEW.json',OUT/'C_ALTERNATIVE_PHOTOS.json',OUT/'EXPANSION_GEOGRAPHY.json',OUT/'NEAR_FIELD_PAIRS.json',OUT/'NEAR_FIELD_MEDIA.json',OUT/'NEAR_FIELD_GEOGRAPHY.json',OUT/'TEMPORAL_VISUAL_REVIEW.json']}
 files={str(p.relative_to(DEST)):sha(p) for p in DEST.rglob('*') if p.is_file()}
 dump(OUT/'WEBSITE_PACKAGE.json',dict(complete=True,scope=public['scope'],destination=str(DEST),assets=assets,bindings=bindings,files=files,checks=public['checks']))
 print('PACKAGED',len(sets),'whole sets;',len(temporal),'temporal candidates;',len(assets),'media files;',sum(x['bytes'] for x in assets.values()),'bytes')
if __name__=='__main__':main()
