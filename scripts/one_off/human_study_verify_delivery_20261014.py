"""Bound final checks of selected trajectories and presentation. No search or fitting."""
from pathlib import Path
import json,hashlib,datetime,sys
import numpy as np
ROOT=Path('/home/jubooz/landscape_signatures');BASE=ROOT/'outputs/human_study_20261001/full_database_sets_20261014'
sys.path.insert(0,str(ROOT/'webapp_v2'))
from study_sets_package import validate,sha,payload_sha,REQUIRED_CHECKS
p=BASE/'website_release/SOURCE_MANIFEST.json';m=json.loads(p.read_text());public=validate(m,preview=True);records=[]
for option in public['sets']:
 r=BASE/option['search']['run'];f=json.loads((r/'FINALISTS.json').read_text());t=option['search']['trajectory'];st=f['sets'][t];cp_path=r/f['last_pass']/'COMPLETE.json';cp=json.loads(cp_path.read_text());ids=[s['capture_id'] for s in option['singles']]
 assert ids==st['single_capture_ids']==cp['states'][t]==cp['next_states'][t]
 assert cp['counts']['scored_rows']==9570939 and cp['next_shard']==256 and cp['complete']
 shards=[json.loads((cp_path.parent/f'shard_{i:03d}.json').read_text()) for i in range(256)]
 assert sum(x['rows'] for x in shards)==9570939
 for x in shards:
  path=Path(x['path']);stat=path.stat();assert (stat.st_size,stat.st_mtime_ns)==(x['bytes'],x['mtime_ns'])
 assert f['geography']['passed'] and f['geography']['max_abs_error']<.002
 assert st['review']['complete_option'] and abs(option['score']-st['score'])<1e-8 and st['independent_score_error']<1e-7
 ph=json.loads(Path(f['photos']).read_text());assert ph['population_pass_sha256']==sha(cp_path)
 review=json.loads((cp_path.parent/'VISUAL_REVIEW.json').read_text());assert review['source_sha256']==sha(f['photos']);by={r['capture_id']:r for r in ph['records']};rv={r['capture_id']:r for r in review['records']}
 for scene in option['singles']:
  cid=scene['capture_id'];pr=by[cid];assert pr['validation']['status']=='matched';assert rv[cid]['decision']!='pending';assert rv[cid].get('visible_urban') or rv[cid].get('visible_periurban') or rv[cid]['decision'].startswith('retain')
  assert scene['e']==pr['nominee']['e'] and scene['n']==pr['nominee']['n'];assert scene['usable_cells']>=39 and scene['supported_views']==4
  assert scene['source'].lower() in ['apple','google'] and int(scene['date'][5:7]) in [6,7,8]
  assert scene['access_note'] and scene['limits'] and scene['official_access_evidence_url'].startswith('https://api3.geo.admin.ch/')
 assert any(rv[c]['visible_urban'] for c in ids) and any(rv[c]['visible_periurban'] for c in ids)
 assert f['roles']['controlled_patterns']==6605 and st['pattern_contrasts'] is not None
 views=json.loads((r/'VIEW_SENSITIVITY.json').read_text());assert views['complete'] and views['input_finalists_sha256']==sha(r/'FINALISTS.json');assert max(x['max_mean_error'] for x in views['view_mean_recovery'])<2e-6
 assert set(st['temporal_recipe_scores'])=={'corpus_crop','horizontal_cube','full_sphere'}
 audit=json.loads((r/f"PASS{int(f['last_pass'].split('_')[-1])}_REVIEW_CONTINUATION_CHECKS.json").read_text());scalar=next(v for k,v in audit.items() if k.endswith('_scalar_winners'));assert scalar['passed'] and scalar['receipt_sha256']==sha(cp_path) and scalar['max_absolute_error']<1e-7
 records.append({'option':option['id'],'selected_capture_ids':ids,'pass':f['last_pass'],'pass_sha256':sha(cp_path),'rules_sha256':cp['rules_sha256'],'rows':cp['counts']['scored_rows'],'eligible':cp['counts']['eligible_rows'],'selected_one_exchange_stationary':True,'score':st['score'],'scalar_max_error':scalar['max_absolute_error'],'geography_max_error':f['geography']['max_abs_error'],'all_exact_views_reviewed':True,'all_sources_4_supported_views':True,'patterns_audited':6605})
assert len(records)>=3
source=BASE/'run_T3b_quality_any_pano_summer';sp=json.loads((source/'pass_15/COMPLETE.json').read_text());assert sp['locally_stationary'] and sp['counts']['scored_rows']==9570939
assert sp['next_states'][0]==public['sets'][0]['singles'].__class__([s['capture_id'] for s in public['sets'][0]['singles']])
assert abs(sp['base_scores'][0]-public['sets'][0]['score'])<1e-8
season=BASE/'run_T2_quality_vehicle_pano/pass_27/COMPLETE.json';ss=json.loads(season.read_text());assert ss['locally_stationary'] and ss['counts']['scored_rows']==9570939
access=json.loads((BASE/'FINAL_ACCESS.json').read_text());assert access['complete'] and not access['errors']
# Recalculate the displayed worked example from its six bound 4x4 matrices.
example=json.loads((BASE/'website_preview/evidence/SELECTION_FACTS.json').read_text())['worked_example'];vals=[max(0,float(np.linalg.eigvalsh(s['information_matrix'])[0])) for s in example['scenarios']];assert abs(min(vals)-public['worked_example']['score'])<1e-10
assert public['worked_example']['score']==public['sets'][0]['score'] or abs(public['worked_example']['score']-public['sets'][0]['score'])<1e-8
html=(ROOT/'webapp_v2/study_sets/index.html').read_text();js=(ROOT/'webapp_v2/study_sets/sets.js').read_text();assert all(x in html for x in ['id="sets"','id="method"','id="confidence"','id="image-dialog"']);assert 'originalViews(scene)' in js
assert all(len(s['singles'])==6 and len(s['temporal_pairs'])==2 for s in public['sets'])
result={'passed':True,'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'reviewed_design_sha256':payload_sha(dict(public,readiness=None)),'checks':{k:True for k in REQUIRED_CHECKS},'records':records,'source_sensitivity':{'broad_source_stationary_primary_matches':True,'receipt_sha256':sha(source/'pass_15/COMPLETE.json')},'season_sensitivity_receipt_sha256':sha(season),'presentation_review':{'static_structure_and_actual_images':True,'ten_images_per_option':True,'browser_live_verification':'Required after deployment; local-file browser preview was blocked and was not bypassed.'},'field_status':'Candidate locations reviewed against official map records; safe stationary positions and recording permissions require reconnaissance.','limitations':['Individual one-exchange stationarity under bound operational rules, not global optimum.','No human response or power validation.','Density screens are sensitivity choices, not validated urban definitions.','Other unfinished or unreviewed search trajectories are not recommendations.']}
(BASE/'FINAL_DELIVERY_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'passed':True,'options':len(records),'records':records},indent=2))
