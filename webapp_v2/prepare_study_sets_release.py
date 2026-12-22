"""Curate completed, reviewed full-database sets for the website; never selects sites."""
from pathlib import Path
import copy,json,re,argparse
import numpy as np
from study_sets_package import ROOT,sha,payload_sha,package,REQUIRED_CHECKS
BASE=ROOT/'outputs/human_study_20261001/full_database_sets_20261014'

def build(plan_path):
 plan=json.loads(Path(plan_path).read_text());fixture=json.loads((BASE/'website_preview/SOURCE_MANIFEST.json').read_text())
 public=copy.deepcopy(fixture['public']);assets={};evidence={};access=json.loads((BASE/'FINAL_ACCESS.json').read_text());access_by={str(r['capture_id']):r for r in access['records']}
 def bind(p):
  p=Path(p);evidence[str(p)]={'path':str(p),'sha256':sha(p)};return json.loads(p.read_text())
 def asset(path):
  p=Path(path);h=sha(p);name='media/'+h[:20]+p.suffix.lower();assets[name]={'source':str(p),'sha256':h};return name
 bind(BASE/'FINAL_ACCESS.json');bind(BASE/'CONFOUND_ELIGIBILITY.json');bind(BASE/'URBAN_COVERAGE_CONTINUATION_REGISTRATION.json')
 # These four endpoints are invariant across the options and come from the approved source fixture.
 pairs=copy.deepcopy(fixture['public']['sets'][0]['temporal_pairs'])
 construction=bind(ROOT/'outputs/human_study_20261001/set_design_10_20261013/temporal/CONSTRUCTION_PHOTO_AUDIT.json')
 construction_by={r['pair_id']:r for r in construction['records']}
 for pair in pairs:
  audit=construction_by[pair['pair_id']]
  pair['construction_sources']=[{'url':x['url'],'label':x['publisher_role'],'finding':x['finding']} for x in audit['independent_project_evidence']]
  pair['screening_method']='Previously screened from 296 eligible panoramic pairs at 81 places. The geospatial heuristic requires registered construction years strictly between the capture years and building points within 100 m of both camera positions; known garage/underground records are excluded from the main housing-area proxy. Radius checks at 50 and 200 m were retained. Exact-address project evidence and the photographs then corroborate timing and visible change. These two user-approved pairs remain fixed during the new single-scene search; this is not an exhaustive national temporal-pair search.'
  if pair['name']=='Hombrechtikon':
   pair['rationale']='The shared 100 m screen contains three nearby housing records dated 2024, totalling 1,307 m² of registered ground area and 34 dwellings. This excludes a 1,888 m² underground-garage record. The wider Eichwisstrasse project has five housing buildings; the architect dates realization to 2022–2024. The two camera positions are 3.36 m apart. Registered ground area is not measured visible change.'
  else:
   pair['rationale']='The shared 100 m screen contains eleven dwelling records dated 2024, totalling 833 m² of registered ground area. The wider Casamondo project includes eighteen rowhouses and a mixed-use building. The architect reports completion in 2024; civil works span August 2023–March 2025. The camera positions are 6.09 m apart. Registered ground area is not a footprint union or measured visible change.'
 for pair in pairs:
  for end in ['before','after']:
   sc=pair[end];sc['morphology']='Approved construction-change comparison'
   for f in sc['media']['files']:assets[f['file']]=fixture['assets'][f['file']]
   sc['limits']+=['Historical source panorama for selecting a field location; recording permission and the final experimental exposure are separate.']
 allsets=[]
 for spec in plan['options']:
  run=BASE/spec['run'];final=bind(run/'FINALISTS.json');st=next(s for s in final['sets'] if s['trajectory']==spec['trajectory'])
  assert st['review']['complete_option'],(spec,st['review'])
  cp=bind(run/f"{final['last_pass']}/COMPLETE.json");ph=bind(final['photos']);review=bind(run/f"{final['last_pass']}/VISUAL_REVIEW.json")
  assert review['source_sha256']==sha(Path(final['photos']))
  by={r['capture_id']:r for r in ph['records']};rv={r['capture_id']:r for r in review['records']};pans=bind(run/'PANORAMAS.json') if (run/'PANORAMAS.json').exists() else {'records':[]};panby={r['capture_id']:r for r in pans['records']}
  views=bind(run/'VIEW_SENSITIVITY.json');vs=next(s for s in views['sets'] if s['trajectory']==spec['trajectory'])
  bind(run/final['receipt']);assert cp['states'][spec['trajectory']]==cp['next_states'][spec['trajectory']];bind(run/'SEARCH_REGISTRATION.json')
  scs=[]
  for s in st['singles']:
   cid=s['capture_id'];photo=by[cid];assert photo['validation']['status']=='matched';assert not s['excluded_after_review']
   original=[]
   for v in photo['photo']['views']:
    if v.get('status')!='available':continue
    assert v['identity_status']=='identical';original.append({'file':asset(Path(ph['photo_root']).parent/v['file']),'caption':f"Exact original camera view {v['global_index']}; {v['n_usable']}/64 retained cells. {v['image_transform']}."})
   p=panby.get(cid,{});media={'kind':'original_views','files':original}
   if p.get('ready'):
    assert str(p['pano_id'])==str(s['pano_id']) and sha(p['image'])==p['image_sha256']
    media={'kind':'panorama','files':[{'file':asset(p['image']),'caption':f"Exact {s['source'].title()} panorama {s['pano_id']}. {p.get('heading_reference','Provider orientation')}. Provider vehicle/privacy blur is retained. No nearby substitution or invented pixels."}]}
   a=access_by.get(str(cid));assert a,'Missing access evidence '+str(cid)
   roads=a.get('nearest_three_road_popups',[]);road=roads[0]['values'] if roads else {};street=a.get('nearest_official_linear_street')
   name=s['municipality']+((' · near '+str(street['properties']['stn_label'])) if street and street['properties'].get('stn_label') else '')
   obs=re.sub(r'\s*\(carried over from an earlier review of the same exact views\)','',rv[cid]['observation']).strip()
   morphology='Urban' if rv[cid].get('visible_urban') else ('Periurban / settlement edge' if rv[cid].get('visible_periurban') else 'Exterior landscape')
   access_note=f"Official map query: {road.get('Type','no nearby road class returned')}; owner {road.get('Owner','not reported')}; restriction field {road.get('Restriction','not reported')}. This describes the mapped segment, not a safe tripod position. Confirm current pedestrian access and recording permission at reconnaissance."
   limits=[obs,'The score uses the archived supported camera views. A full panorama shows additional material, including provider blur; it is a location preview rather than the final experimental stimulus.']
   if not p.get('ready'):limits.append('Exact panorama unavailable from the current provider; the original identity-matched camera views are shown.')
   scs.append({'capture_id':cid,'name':name,'municipality':s['municipality'],'e':s['e'],'n':s['n'],'source':s['source'].title(),'date':s['capture_date'][:10],'pano_id':s['pano_id'],'supported_views':s['n_supported_views'],'usable_cells':s['usable_cells_mean'],'morphology':morphology,'media':media,'original_views':original,'study_role':spec.get('site_roles',{}).get(str(cid),obs),'access_note':access_note,'limits':limits,'environment_percentiles':s['environment_rank'],'official_access_evidence_url':a['query']['url']})
  allsets.append({'id':spec['id'],'label':spec['label'],'score':st['score'],'review_status':'Photographs reviewed; field reconnaissance required','rationale':spec['rationale'],'comparison_note':spec['comparison_note'],'singles':scs,'temporal_pairs':copy.deepcopy(pairs),'comparisons':spec.get('comparisons',[]),'search':{'run':spec['run'],'trajectory':spec['trajectory'],'complete_passes':int(final['last_pass'].split('_')[-1])+1,'last_pass_scored_captures':cp['counts']['scored_rows'],'last_pass_eligible_captures':cp['counts']['eligible_rows'],'last_pass_slot_comparisons':cp['counts']['slot_eligible_comparisons'],'rule_sha256':cp['rules_sha256'],'stationarity_scope':spec['stationarity_scope']},'view_sensitivity':{'weighted_score':vs['retained_cells_weighted_view_mean'],'omit_one_view_min':vs['leave_one_view_out_min'],'omit_one_view_max':vs['leave_one_view_out_max']},'temporal_recipe_scores':st['temporal_recipe_scores'],'geographic_separation':st['separation'],'controlled_pattern_contrasts':st['pattern_contrasts']})
 public.update(release_id=plan['release_id'],status_text=plan['status_text'],readiness={'ready_for_publication':plan.get('ready_for_publication',False)},sets=allsets,coverage_method=plan['coverage_method'],checks=plan['checks'],sensitivities=plan['sensitivities'])
 public['worked_example']=plan.get('worked_example',public['worked_example']);public['worked_example']['label']=plan['worked_example_label'];public['worked_example']['limit']='Arithmetic independently checked against the six saved matrices. This design score is not measured human-study power.'
 public['eligibility'][-1]['remaining']=allsets[0]['search']['last_pass_eligible_captures'];public['eligibility'][-1]['reason']='Evidence-backed exact-image exclusions are applied after the population rules. Coverage screens qualify the urban slot; they do not remove other eligible captures from other slots.'
 for p in plan.get('extra_evidence',[]):bind(p)
 for p in fixture['evidence_bindings']:evidence[p['path']]=p
 manifest={'public':public,'assets':assets,'evidence_bindings':list(evidence.values())}
 if plan.get('ready_for_publication'):
  verification=bind(plan['final_verification']);assert verification['passed'];assert verification['reviewed_design_sha256']==payload_sha(dict(public,readiness=None));assert all(verification['checks'].get(k) for k in REQUIRED_CHECKS)
  manifest['evidence_bindings']=list(evidence.values());manifest['publication_review']={'public_payload_sha256':payload_sha(public),'checks':verification['checks'],'verification_receipt':plan['final_verification']}
 target=BASE/'website_release';target.mkdir(exist_ok=True);p=target/'SOURCE_MANIFEST.json';p.write_text(json.dumps(manifest,ensure_ascii=False,allow_nan=False,indent=2)+'\n');print(json.dumps({'manifest':str(p),'sets':len(allsets),'assets':len(assets),'ready':public['readiness']['ready_for_publication']}));return p
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('plan');a=ap.parse_args();build(a.plan)
