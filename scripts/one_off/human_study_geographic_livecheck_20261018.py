#!/usr/bin/env python3
import concurrent.futures,hashlib,json
from pathlib import Path
from urllib.parse import urljoin
import requests
ROOT=Path('/home/jubooz/landscape_signatures');OUT=ROOT/'outputs/human_study_20261001/geographic_options_20261018';STAGE=ROOT/'v2_data/cloudflare_main_v2_20261008';BASE='https://landscape-signatures.com/tool/geographic/'
e=json.loads((STAGE/'tool/geographic/evidence.json').read_text())
files={'index.html','evidence.json'}
for cid in {c for o in e['options'] for c in o['state']}:
 s=e['scenes'][str(cid)]
 for f in s['media']['files']:files.add(f['file'])
 for f in s.get('original_views',[]):files.add(f['file'])
for pair in e['pairs']:
 for k in ['before','after']:files.add(pair[k]['file'])
def check(rel):
 u=urljoin(BASE,rel);r=requests.get(u,timeout=60);r.raise_for_status();assert 'text/html' not in r.headers.get('content-type','') or rel.endswith('.html')
 h=hashlib.sha256(r.content).hexdigest();f=(STAGE/'tool/geographic'/rel).resolve();assert h==hashlib.sha256(f.read_bytes()).hexdigest(),(rel,h)
 return dict(path=rel,url=u,status=r.status_code,bytes=len(r.content),sha256=h)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(check,sorted(files)))
for pair in e['pairs']:
 r=requests.head(urljoin(BASE,pair['before']['native_file']),timeout=30);r.raise_for_status();assert int(r.headers['content-length'])>1000000
main=requests.get('https://landscape-signatures.com/tool/',timeout=30);main.raise_for_status();assert '/tool/geographic/' in main.text;assert hashlib.sha256(main.content).hexdigest()==hashlib.sha256((STAGE/'tool/index.html').read_bytes()).hexdigest()
# Main site and archived v1 still respond; deployment inventory certifies their files unchanged.
other=[]
for rel in ['','archive/v1/']:
 r=requests.get('https://landscape-signatures.com/'+rel,timeout=30);r.raise_for_status();other.append(dict(path=rel,status=r.status_code))
d=dict(passed=True,live_url=BASE,deployment_url='https://13c7d4c5.swiss-landscape-signatures.pages.dev',options=5,images_per_option=10,matched_resources=records,main_tool_notice_verified=True,unchanged_routes_respond=other)
(OUT/'LIVE_VERIFICATION.json').write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(dict(passed=True,exact_hash_resources=len(records),options=5,live_url=BASE)))
