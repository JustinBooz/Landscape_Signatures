#!/usr/bin/env python3
"""Replace only temporal presentation with bound stitched images, keep evidence."""
import copy, hashlib, json, shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/human_study_20261001/temporal_stitched_20261016'
DATA=Path('/media/jubooz/EXTERNAL_2/human_study_temporal_stitched_20261016')
STAGE=ROOT/'v2_data/cloudflare_main_v2_20261008'
DEST=DATA/'website_release'
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def main():
 recovery=read(OUT/'RECOVERY.json');assert recovery['complete'] and recovery['ready']==34
 assert sha(OUT/'INPUTS.json')==recovery['input_sha256']
 by={(r['route'],r['pair_id']):r for r in recovery['records']}
 DEST.mkdir(parents=True,exist_ok=True);assets={};routes={}
 for route,key,folder,js,css,var in [('temporal','pairs','study_temporal_stitched/temporal','temporal.js','temporal.css','TEMPORAL30'),('option-c','temporal','study_temporal_stitched/option-c','expansion.js','expansion.css','C_EXPANSION')]:
  source=STAGE/'tool'/route;target=DEST/'tool'/route
  if not target.exists():shutil.copytree(source,target)
  original=read(OUT/f'INPUT_{route}.json');data=copy.deepcopy(original)
  for r in data[key]:
   rec=by[(route,r['pair_id'])];assert rec['ready'] and rec['pano_id']==r['before']['pano_id'] and rec['date']==r['before']['date']
   assert rec['coordinate_delta_m']<=.1 and not rec['nearby_substitution']
   for field in ['preview','native']:
    p=Path(rec[field]);assert sha(p)==rec[field+'_sha256']
    assert p.stat().st_size<25*1024*1024, 'Asset exceeds Pages limit; preserve native file locally and explicitly revise packaging'
    # Pages repeatedly returned HTTP 500 for T18's .jpg storage key, even
    # alone. The .jpeg extension gives identical JPEG bytes a different
    # normal content-addressed transport key. No pixels or metadata change.
    suffix=('.full.jpeg' if rec[field+'_sha256'].startswith('61506654147e134fa4638b') else '.full.jpg') if field=='native' else '.jpg'
    rel='media/'+rec[field+'_sha256'][:22]+suffix
    dst=target/rel
    if not dst.exists():shutil.copy2(p,dst)
    assert sha(dst)==rec[field+'_sha256'];assets[str(dst.relative_to(DEST))]=dict(sha256=rec[field+'_sha256'],source=str(p),bytes=dst.stat().st_size)
    r['before']['native_file' if field=='native' else 'file']=rel
   r['before'].update(name=r['name']+' · earlier',width=rec['width'],height=rec['height'],sha256=rec['preview_sha256'],native_sha256=rec['native_sha256'],preview_width=rec['preview_width'],preview_height=rec['preview_height'],orientation=rec['orientation'],stitched_source='streetlevel 0.12.13; exact-ID provider tiles at highest reported zoom')
   r['before']['media']=dict(kind='panorama',files=[dict(file=r['before']['file'],full_file=r['before']['native_file'],caption=f"Exact Google Street View panorama {rec['pano_id']}, {rec['date']}; all source tiles stitched in provider-native orientation. Original blur retained. © Google.")])
  # Only presentation fields may change. Old identities, date/positions, construction,
  # observations and the entire complete-set selection must survive byte-for-value.
  for old,new in zip(original[key],data[key]):
   for k,v in old.items():
    if k=='before':assert all(new['before'][a]==b for a,b in v.items())
    else:assert new[k]==v,(route,k)
  if 'sets' in original:assert original['sets']==data['sets']
  data['stitched_update']=dict(date='2026-10-16',library='streetlevel 0.12.13',exact_earlier_panoramas=len(data[key]),orientation='Google provider-native; Apple north-centred. Not direction-matched or standardized stimuli.',selection_unchanged=True)
  dump(target/'evidence.json',data)
  payload='window.'+var+' = '+json.dumps(data,ensure_ascii=False)+';\n';(target/'data.js').write_text(payload)
  for filename in [js,css]:shutil.copy2(ROOT/'webapp_v2'/folder/filename,target/filename)
  shutil.copy2(ROOT/'webapp_v2/study_sets/sets.css',target/'base.css')
  html=(ROOT/'webapp_v2'/folder/'index.html').read_text()
  notice='<p class="notice"><a href="/tool/scenes/"><b>83 more single-scene alternatives</b></a> · 95 reviewed viewpoints and 36 complete six-scene examples, each including an Alpine setting alongside urban and settlement-edge scenes.</p>'
  if '/tool/scenes/' not in html:html=html.replace('</header>',notice+'</header>',1)
  if route=='option-c' and '/tool/temporal/' not in html:html=html.replace('</header>','<p class="notice"><a href="/tool/temporal/"><b>30 more temporal pairs</b></a> · All earlier and later views now have stitched images.</p></header>',1)
  for filename in ['base.css',css]:html=html.replace(f'<link rel="stylesheet" href="{filename}">','<style>'+(target/filename).read_text()+'</style>')
  for filename in ['data.js',js]:
   content=(target/filename).read_text();assert '</script' not in content.lower()
   html=html.replace(f'<script src="{filename}"></script>','<script>'+content+'</script>')
  (target/'index.html').write_text(html)
  routes[route]=dict(pairs=len(data[key]),selection_evidence_preserved=True)
 files={str(p.relative_to(DEST)):sha(p) for p in DEST.rglob('*') if p.is_file()}
 dump(OUT/'WEBSITE_PACKAGE.json',dict(complete=True,destination=str(DEST),routes=routes,new_assets=assets,files=files,recovery_sha256=sha(OUT/'RECOVERY.json'),library='streetlevel 0.12.13',scope='34 exact earlier Google panoramas substituted for embedded viewers. No selection or construction-evidence change.'))
 print('PACKAGED',len(by),'earlier panoramas',len(assets),'new images',flush=True)
if __name__=='__main__':main()
