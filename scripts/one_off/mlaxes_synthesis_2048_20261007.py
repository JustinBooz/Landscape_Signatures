#!/usr/bin/env python3
"""Versioned synthesis of existing training/selection evidence; never a release receipt.

No fitting, calibration or final-test access. Later finer fits belong to a new
snapshot and require selection and dependent products to be recomputed.
"""
import json,sys,time,html
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'graph_pipeline'))
import numpy as np
from explanatory_axes.multilevel import config as C,geographic as G,geo_route as RT
from explanatory_axes.multilevel.store import Store,atomic_json,sha,same_identity
OUT=ROOT/'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/synthesis_2048_20261007'

def main():
    OUT.mkdir(exist_ok=True)
    from explanatory_axes.multilevel.certification import load_certifications
    load_certifications()
    store=Store(C.generation('mlaxes_20261002'));store.verify('visual_fit');store.verify('dependence')
    schedule=json.loads((store.out/'geographic_production/head_screen/schedule.json').read_text())
    lengths=[x for x in schedule['lengths'] if x>=2048];ridges=schedule['ridges']
    roots=[store.out/'geographic_production/head_screen',ROOT/'v2_data/mlaxes_h200_20261005/bench',ROOT/'v2_data/mlaxes_h200_20261005/downloaded',Path('/media/jubooz/Data_1/cloud_axis_structure_20261005'),Path('/media/jubooz/Data_1/cloud_axis_structure_20261006')]
    paths={};rejected=[]
    for root in roots:
        for p in sorted(root.rglob('result.json')):
            try:
                r=json.loads(p.read_text());ls=[float(f['length']) for f in r['identity']['features']]
                if len(ls)!=1 or ls[0] not in lengths or r['lambda_f'] not in ridges or r['ranks']!=[schedule['initial_rank']] or not r['solver_converged']:continue
                key=(ls[0],r['lambda_f'])
                if key in paths:continue
                valid=RT.validated_result(p.parent)
                if valid is None:
                    rejected.append(str(p));continue
                paths[key]=(p,valid)
            except (KeyError,ValueError,TypeError):continue
    expected={(l,r) for l in lengths for r in ridges}
    controls=json.loads((ROOT/'v2_data/local_control_repair_20261007/all_controls_verified.json').read_text())
    for c in controls['controls'].values():
        d=store.out/'trials'/c['trial'];assert sha(d/'done.json')==c['files_sha256']['done.json']
    scope=dict(version='2048-selection-synthesis-20261007',minimum_geographic_length_m=2048,lengths=lengths,ridges=ridges,
        expected_fits=len(expected),available_fits=len(paths),missing=[dict(length=k[0],ridge=k[1]) for k in sorted(expected-paths.keys())],
        source_validation_rejected=rejected,controls_receipt=str(ROOT/'v2_data/local_control_repair_20261007/all_controls_verified.json'),
        later_1024='New version retaining this snapshot; require numerical acceptance, matching identities and selection comparison; recompute affected downstream products. Partial two-ridge comparison is not a complete ten-ridge screen.',
        geography_is_frozen_visual_rank8_screen=True,adaptive_rank_joint_refits_complete=False,
        calibration_accessed=False,final_test_accessed=False,scientific_release_receipt_written=False)
    atomic_json(OUT/'scope.json',scope)
    manifests=[(p,json.loads(p.read_text())) for p in (store.out/'trials/_geographic_cache').glob('*/manifest.json')]
    comparisons={};rows=[];by_length={}
    for k,(p,r) in sorted(paths.items(),reverse=True):
        ident=r['identity']['selection'];matches=[(m,x) for m,x in manifests if x['identity']==ident];assert len(matches)==1
        m,x=matches[0];mid=sha(m)
        if mid not in comparisons:
            names=('weight','delta','coords','d1','capture')
            for n in names:assert same_identity(x['files'][n]),f'Changed selection input: {n}'
            arrays={n:np.load(x['files'][n]['path'],mmap_mode='r') for n in names}
            comparisons[mid]=(G.Comparisons(store,SimpleNamespace(a=arrays)),arrays)
        comp,a=comparisons[mid];loss=np.load(p.parent/'G.npy',mmap_mode='r');assert loss.shape==a['d1'].shape
        assert np.isfinite(loss[np.asarray(a['delta'],dtype=bool)]).all()
        hashes=dict(result=sha(p),loss=sha(p.parent/'G.npy'),selection_manifest=mid)
        dest=OUT/'comparisons'/f'{int(k[0])}_{k[1]:g}.json';dest.parent.mkdir(exist_ok=True)
        prior=json.loads(dest.read_text()) if dest.exists() else {}
        if prior.get('input_sha256')==hashes:record=prior
        else:
            record=dict(length=k[0],ridge=k[1],result=str(p),input_sha256=hashes,
                comparison_against_cell_mean=comp.compare(loss,a['d1']),solver_converged=True,
                G_all=r['G_all_known'],selection_identity=mid)
            atomic_json(dest,record)
        rows.append(record);by_length.setdefault(k[0],[]).append(record)
        atomic_json(OUT/'status.json',dict(state='comparing',completed=len(rows),available=len(paths),updated=time.time()))
        print(json.dumps(dict(length=k[0],ridge=k[1],completed=len(rows))),flush=True)
    winners=[min(rs,key=lambda r:(r['comparison_against_cell_mean']['primary']['mean_candidate'],r['ridge'])) for _,rs in sorted(by_length.items(),reverse=True)]
    adjacent=[]
    for coarse,fine in zip(winners,winners[1:]):
        assert coarse['selection_identity']==fine['selection_identity'],'Cannot pair different selection populations'
        comp,_=comparisons[fine['selection_identity']]
        ev=comp.compare(np.load(Path(fine['result']).parent/'G.npy',mmap_mode='r'),np.load(Path(coarse['result']).parent/'G.npy',mmap_mode='r'))
        adjacent.append(dict(coarse=coarse['length'],fine=fine['length'],comparison=ev))
    summary=dict(scope=scope,rows=rows,best_observed_per_length=winners,adjacent_length_comparisons=adjacent,controls=controls,
        visual_production=str(store.out/'production/visual_production.json'),
        outstanding=['adaptive rank/head and joint qualification','production replication and model freeze','calibration and frozen confirmation','corpus scores and place products','local extensions and photographic characterization'],
        interpretation='Completed frozen-visual screen evidence, not a final jointly fitted geographic model.',updated=time.time())
    atomic_json(OUT/'summary.json',summary)
    table=''.join(f"<tr><td>{r['length']:g}</td><td>{r['ridge']:g}</td><td>{r['comparison_against_cell_mean']['primary']['mean_candidate']:.6f}</td><td>{r['comparison_against_cell_mean']['primary']['delta']:.6f}</td><td>{html.escape(r['comparison_against_cell_mean']['inference_scope'])}</td></tr>" for r in winners)
    page='<!doctype html><meta charset="utf-8"><title>Local synthesis through 2048</title><style>body{font:17px system-ui;max-width:1100px;margin:40px auto;padding:20px;color:#202124}td,th{padding:12px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse}</style><h1>Local synthesis through 2048</h1>'
    page+=f"<p>{len(paths)} of {len(expected)} geographic screen fits verified. Three matched local controls complete. This snapshot uses training and selection evidence only.</p><p>Geographic length is a model support parameter, not guaranteed map resolution. The 2048 boundary is the current computational scope. A later successful 1024 comparison enters a new version.</p><h2>Best observed ridge at each completed length</h2><table><tr><th>Length (m)</th><th>Ridge</th><th>Selection loss</th><th>Gain over cell mean</th><th>Inference scope</th></tr>{table}</table><p>Ridges at the grid edge remain boundary optima. This table does not establish landscape meanings or final joint-model acceptance.</p><h2>Remaining release work</h2><ul>"+''.join('<li>'+html.escape(x)+'</li>' for x in summary['outstanding'])+'</ul><p><a href="summary.json">Complete evidence and provenance</a> · <a href="scope.json">Scope and extension policy</a></p>'
    (OUT/'index.html').write_text(page)
    atomic_json(OUT/'status.json',dict(state='selection_synthesis_complete',completed=len(rows),expected=len(expected),all_scope_fits_available=len(paths)==len(expected),updated=time.time()))

if __name__=='__main__':
    try:main()
    except BaseException as e:
        OUT.mkdir(exist_ok=True);atomic_json(OUT/'status.json',dict(state='failed',error=str(e),updated=time.time()));raise
