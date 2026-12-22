"""Publish the user-requested unlisted study tool, with explicit asset allowlisting."""
from pathlib import Path
import hashlib,json,shutil,re,sys
ROOT=Path(__file__).resolve().parents[1]
LIBRARY=Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009')
CODE=ROOT/'study_sites/model_options_20261009'
REVIEWED_SET_RELEASE=Path(__file__).with_name('STUDY_SETS_RELEASE.json')
GEOGRAPHIC_RELEASE=Path(__file__).with_name('STUDY_GEOGRAPHIC_RELEASE.json')

def package_study_tool(stage):
 # The user restored the preserved geographic viewer as /tool on 2026-12-02.
 # Its explicit pointer binds the original page, evidence, and every image.
 if GEOGRAPHIC_RELEASE.exists():
  from study_geographic_restore import package
  return package(stage,release_pointer=GEOGRAPHIC_RELEASE)
 # Activate the corrected complete-set tool only after Codex has reviewed the
 # finished engineering handoff and written the explicit release pointer.
 # No pointer is generated from a live/provisional search result.
 if REVIEWED_SET_RELEASE.exists():
  from study_sets_package import package
  release=json.loads(REVIEWED_SET_RELEASE.read_text())
  manifest=Path(release['manifest'])
  assert hashlib.sha256(manifest.read_bytes()).hexdigest()==release['manifest_sha256'],'Changed study-set release manifest'
  return package(manifest,stage,backup_root=release['backup_root'])
 stage=Path(stage);dest=stage/'tool';dest.mkdir(parents=True,exist_ok=True)
 data=json.loads((LIBRARY/'review/data.json').read_text())
 # Source filesystem paths are not needed by the public viewer.
 for row in data['single']:
  for view in row['views']:
   if view.get('model_diagnostics'):view['model_diagnostics'].pop('source_score_file',None)
 images=set()
 for row in data['single']:
  images.update(v['image'] for v in row['views'])
  if row.get('panorama'):images.add(row['panorama']['image'])
 for row in data['temporal']:
  for ep in [row['before']]+[p['after'] for p in row['pairs']]:
   images.add(ep['panorama']['image']);ep['views']=[]
 for old in (dest/'images').glob('*'):
  if old.is_file() and str(old.relative_to(dest)) not in images:old.unlink()
 for relative in sorted(images):
  assert relative.startswith('images/') and '..' not in Path(relative).parts
  source=LIBRARY/'review'/relative;target=dest/relative;target.parent.mkdir(parents=True,exist_ok=True)
  assert source.is_file(),source
  if not target.exists() or target.stat().st_size!=source.stat().st_size:shutil.copy2(source,target)
 for name in ['style.css','app.js','panel-engine.js','panel-ui.js','panorama-viewer.js']:
  shutil.copy2(CODE/name,dest/name)
 shutil.copy2(LIBRARY/'review/panel-data.js',dest/'panel-data.js')
 (dest/'data.json').write_text(json.dumps(data,separators=(',',':')))
 (dest/'data.js').write_text('window.STUDY_OPTIONS='+json.dumps(data,separators=(',',':'))+';\n')
 html=(CODE/'index.html').read_text().replace('<head>','<head><base href="/tool/"><meta name="robots" content="noindex,nofollow,noarchive">',1)
 # Large internal population tables stay in the research workspace.
 html=re.sub(r'<a href="\.\./[^\"]+">.*?</a>\s*·?\s*','',html)
 html=html.replace('href="PANEL_BUILD.json"','href="BUILD.json"')
 html=re.sub(r'href="style.css(?:\?[^"]*)?"','href="style.css?v='+hashlib.sha256((dest/'style.css').read_bytes()).hexdigest()[:12]+'"',html)
 for asset in ['data.js','panel-data.js','app.js','panel-engine.js','panel-ui.js','panorama-viewer.js']:
  digest=hashlib.sha256((dest/asset).read_bytes()).hexdigest()[:12]
  html=re.sub(r'src="'+re.escape(asset)+r'(?:\?[^"]*)?"',f'src="{asset}?v={digest}"',html)
 (dest/'index.html').write_text(html)
 sys.path.insert(0,str(ROOT/'scripts/one_off'))
 from build_audited_study_review_20261011 import package as package_proposal
 proposal_receipt=package_proposal(dest)
 headers=stage/'_headers';text=headers.read_text() if headers.exists() else ''
 marker='# Unlisted human-study tool\n';text=text.split(marker)[0].rstrip()+'\n'
 text+=marker+'''/tool
  X-Robots-Tag: noindex, nofollow, noarchive
  Cache-Control: no-cache
/tool/*
  X-Robots-Tag: noindex, nofollow, noarchive
/tool/index.html
  Cache-Control: no-cache
/tool/proposal.html
  Cache-Control: no-cache
/tool/*.js
  Cache-Control: no-cache
/tool/style.css
  Cache-Control: no-cache
''';headers.write_text(text)
 files=[p for p in dest.rglob('*') if p.is_file()]
 assert all(p.stat().st_size<25*1024**2 for p in files)
 assert sum(p.is_file() for p in stage.rglob('*'))<20000
 receipt={'path':'/tool','visibility':'unlisted, public URL; noindex/nofollow; not password protected','images':len(images),'proposal':proposal_receipt,'bytes':sum(p.stat().st_size for p in files),'model':data['model'],'scientific_status':'exploratory location proposal; observed scoring complete; independent audit and recipe sensitivities available','files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.parent==dest},'internal_population_tables_published':False}
 (dest/'BUILD.json').write_text(json.dumps(receipt,indent=2));return receipt

if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser();a.add_argument('stage',type=Path);args=a.parse_args();print(json.dumps(package_study_tool(args.stage)))
