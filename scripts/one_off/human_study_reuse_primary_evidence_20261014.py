"""Reuse exact unchanged primary finalist evidence after a new whole-population check."""
import os,sys,json,copy,hashlib,datetime
from pathlib import Path
import numpy as np
ROOT=Path('/home/jubooz/landscape_signatures');BASE=ROOT/'outputs/human_study_20261001/full_database_sets_20261014'
old=BASE/'run_T3_quality_vehicle_pano_summer';new=BASE/'run_T3_quality_vehicle_pano_summer__reviewed_primary'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
f=json.loads((old/'FINALISTS.json').read_text());st=copy.deepcopy(f['sets'][0]);cp_path=new/'pass_00/COMPLETE.json';cp=json.loads(cp_path.read_text());ids=st['single_capture_ids'];assert cp['states']==cp['next_states']==[ids] and cp['locally_stationary']
prior=json.loads(Path(f['photos']).read_text());current=json.loads((new/'pass_00/PHOTOS.json').read_text());pb={r['capture_id']:r for r in prior['records']};cb={r['capture_id']:r for r in current['records']}
for cid in ids:
 assert cb[cid]['validation']['status']==pb[cid]['validation']['status']=='matched'
 assert cb[cid]['nominee']==pb[cid]['nominee']
 assert cb[cid]['exact_metadata']==pb[cid]['exact_metadata']
 assert sorted(v['global_index'] for v in cb[cid]['photo']['views'])==sorted(v['global_index'] for v in pb[cid]['photo']['views'])
for fn in ['geo8.npy','e.npy','n.npy']:
 p=Path('/media/jubooz/DISK_4/study_panel_20261010/national')/fn;assert p.stat().st_mtime_ns<(old/'FINALISTS.json').stat().st_mtime_ns
st['recorded_final_score']=cp['base_scores'][0];st['independent_score_error']=abs(st['score']-cp['base_scores'][0]);assert st['independent_score_error']<1e-7
f.update(run=new.name,sets=[st],receipt='NUMERICAL_SEARCH_COMPLETE.json',receipt_sha256=sha(new/'NUMERICAL_SEARCH_COMPLETE.json'),last_pass='pass_00',last_pass_sha256=sha(cp_path),photos=str(new/'pass_00/PHOTOS.json'),rules_sha256=cp['rules_sha256'],rule_bindings=cp['rule_bindings'],retained_exchange_options=[],at=datetime.datetime.now(datetime.timezone.utc).isoformat(),reuse={'source':str(old/'FINALISTS.json'),'source_sha256':sha(old/'FINALISTS.json'),'reason':'The selected six identities, exact metadata, coordinates, original view identities and frozen profiles are unchanged. A new full-population pass and independent scalar winner audit establish current-rule stationarity. Reuse the previously computed exact geographic prediction, temporal recipe and controlled-role checks rather than reload the frozen head.','geographic_cache_mtimes_precede_source_check':True})
f['roles']['views']=[v for v in f['roles']['views'] if v['capture_id'] in ids];f['roles']['per_view']=[v for v in f['roles']['per_view'] if v['capture_id'] in ids]
f['geography']['capture_ids']=ids;f['geography']['per_capture']={str(cid):f['geography']['per_capture'][str(cid)] for cid in ids};f['geography']['max_abs_error']=max(f['geography']['per_capture'].values())
(new/'FINALISTS.json').write_text(json.dumps(f,indent=2)+'\n')
p=json.loads((old/'PANORAMAS.json').read_text());p['records']=[r for r in p['records'] if r['capture_id'] in ids];assert len(p['records'])==6;p.update(run=new.name,total=6,ready=sum(r['ready'] for r in p['records']),final_receipt=str(new/'NUMERICAL_SEARCH_COMPLETE.json'),final_sha256=sha(new/'NUMERICAL_SEARCH_COMPLETE.json'),photos_sha256=sha(new/'pass_00/PHOTOS.json'),reused_source=str(old/'PANORAMAS.json'),reused_source_sha256=sha(old/'PANORAMAS.json'))
(new/'PANORAMAS.json').write_text(json.dumps(p,indent=2)+'\n');print('Reused exactly matched primary evidence; new pass and scalar audit remain authoritative.')
