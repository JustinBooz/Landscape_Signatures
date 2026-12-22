#!/usr/bin/env python
"""Join eight existing localized atom examples to stored S39 geographic evidence.

No new fitting, p-values, map, semantic label, or classification is produced. The
existing signed associations and photographic observations stay separate.
"""
from pathlib import Path
import hashlib
import html
import json
import os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO=Path(__file__).resolve().parents[2]
GP=REPO/'graph_pipeline'
OLD=GP/'outputs_v2_vitl/regional_atoms'
GLOBAL=GP/'outputs_v2_7b/global_atom_landscape_20260923'
PHOTOS=GP/'outputs_v2_7b/stl_visual_features_20260923/localization_review'
OUT=GP/'outputs_v2_7b/landscape_content_separation_20260923/localization_geography'
CONFIG='lattice8_vitl_m32768_k64_s0_conv'
DICT=GP/'outputs_v2_vitl/region_sae'/CONFIG
ATOMS=[1314,2615,2985,3077,2148,3496,13760,31096]
BIO=REPO/'geodata/LABES/labes_all_social_indicators_23_24_25_27_29_30_neu16_neu17_neu18_neu20_neu22_neu23/LABES_Rep_2020.csv'

def ident(p):
    p=Path(p);s=p.stat();h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=str(p),resolved_path=str(p.resolve()),bytes=s.st_size,mtime_ns=s.st_mtime_ns,sha256=h.hexdigest())

def write_json(p,value):
    tmp=p.with_suffix('.json.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)

def clean_records(frame):
    # Preserve tiny existing p/q values; pandas.to_json decimal precision can round
    # values near 1e-15 to a different value, despite the underlying parquet exactness.
    records=[]
    for row in frame.to_dict('records'):
        item={}
        for key,value in row.items():
            if isinstance(value,np.generic):value=value.item()
            if isinstance(value,float) and not np.isfinite(value):value=None
            item[key]=value
        records.append(item)
    return records

def relative(p):return os.path.relpath(p,OUT)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    fields=json.loads((OLD/'fields/fields_meta.json').read_text())
    units=json.loads((OLD/'units/units_meta.json').read_text())
    reg=json.loads((OLD/'registration.json').read_text())
    pooled=json.loads((OLD/'fields/codes_frame_max64_meta.json').read_text())
    score=json.loads((DICT/'score_meta.json').read_text())
    assert pooled['config']==score['config']==CONFIG and CONFIG in fields['source']
    assert 'UNTRUNCATED' in fields['source'] and fields['n_frames']==9525693
    assert units['place_units']=='lattice' and units['cell_m']==1000 and units['n_frames']==9525693
    selector_file=OLD/'units/frame_units.parquet'
    decode_file=GP/'outputs_v2_7b/landscape_signal_index_20260923/patch_decode_valid.npy'
    selector=pq.read_table(selector_file,columns=['row'])['row'].to_numpy()
    decoded=np.load(decode_file,mmap_mode='r')
    assert len(selector)==units['n_frames'] and selector.min()>=0 and selector.max()<len(decoded)
    assert len(np.unique(selector))==len(selector)
    decode_missing=int((~decoded[selector]).sum())
    frames={}
    for name in ['membership','atom_layer_class','atoms_geography']:
        t=pq.read_table(OLD/(name+'.parquet'),filters=[('atom','in',ATOMS)]);d=t.to_pandas()
        assert set(d.atom)==set(ATOMS)
        keys={'membership':['atom','layer','class_label'],'atom_layer_class':['atom','layer'],'atoms_geography':['atom']}[name]
        assert not d.duplicated(keys).any()
        p=OUT/(name+'_selected.parquet');tmp=p.with_suffix('.parquet.tmp');pq.write_table(t,tmp);tmp.replace(p)
        frames[name]=d
    labels=pd.read_csv(BIO,sep=';',usecols=['BIOGREG_C6','BIOGREG_R6'],dtype=str).drop_duplicates()
    assert not labels.BIOGREG_C6.duplicated().any()
    names={int(r.BIOGREG_C6):r.BIOGREG_R6 for r in labels.itertuples()}
    edges=units['alt_edges_m']
    alt={0:f'<{edges[0]} m',len(edges):f'≥{edges[-1]} m'}
    alt.update({i:f'[{edges[i-1]}, {edges[i]}) m' for i in range(1,len(edges))})
    loc=json.loads((PHOTOS/'examples.json').read_text())['examples']
    assert len(loc)==12 and set(x['atom'] for x in loc)==set(ATOMS[:4])
    assert all(x['frame_max_agrees'] for x in loc)
    photo_records=[]
    for x in loc:
        p=PHOTOS/f"t{x['card_type']}-a{x['atom']}-{x['image_uid']}.jpg";assert p.exists()
        photo_records.append(dict(atom=x['atom'],image_uid=x['image_uid'],native_row=x['native_row'],
          source=x['source'],stl_type=x['stl_type'],path=str(p),grid=x['grid'],frame_max_agrees=x['frame_max_agrees']))
    # Existing observations are copied as observations, never converted into training labels.
    record=(REPO/'v2/RESULTS.md').read_text()
    paragraph=record.split('**Initial qualitative findings (four selected atoms, not prevalence estimates):**',1)[1].split('\n\n',1)[0].strip()
    observations={str(a):[] for a in ATOMS}
    for a in ATOMS[:4]:observations[str(a)].append(dict(source=str(REPO/'v2/RESULTS.md'),scope='Existing four-atom qualitative paragraph; no new inspection in this audit',observation=paragraph))
    initial=json.loads((GLOBAL/'illustrative_reviews.json').read_text())
    diag=json.loads((GLOBAL/'anchors/diagnostic_review/observations.json').read_text())
    for a in ATOMS:
        if str(a) in initial['reviews']:observations[str(a)].append(dict(source=str(GLOBAL/'illustrative_reviews.json'),**initial['reviews'][str(a)]))
        if str(a) in diag['observations']:observations[str(a)].append(dict(source=str(GLOBAL/'anchors/diagnostic_review/observations.json'),status=diag['status'],observation=diag['observations'][str(a)]))
    summaries=[];m=frames['membership'];classes=frames['atom_layer_class'];geo=frames['atoms_geography']
    display_cols=['atom','layer','class_label','class_powered','d_obs','z','p','p_emp','q','log2_lift','n_draws','member']
    for a in ATOMS:
        d=m[(m.atom==a)&m.layer.isin(['biogeoregion','alt_band'])].copy()
        d['class_display']=[names[int(c)] if layer=='biogeoregion' else alt[int(c)] for layer,c in zip(d.layer,d.class_label)]
        d['signed_raw_effect']=np.where(d.log2_lift>0,'positive',np.where(d.log2_lift<0,'negative','zero'))
        admitted=d[d.member]
        summaries.append(dict(atom=a,existing_associations=clean_records(admitted[display_cols+['class_display','signed_raw_effect']]),
          all_bioregion_altitude_rows=clean_records(d[display_cols+['class_display','signed_raw_effect']]),
          existing_layer_class=clean_records(classes[classes.atom==a]),existing_geography=clean_records(geo[geo.atom==a])[0],
          existing_photographic_observations=observations[str(a)],localized_12_example_count=sum(x['atom']==a for x in photo_records)))
    # Known counterexamples and sign preservation: these are extraction checks, not new inference.
    dashboard=m[(m.atom==2148)&(m.layer=='biogeoregion')&m.member]
    assert len(dashboard)==1 and dashboard.class_label.iloc[0]==3 and dashboard.log2_lift.iloc[0]>0
    woodland=m[(m.atom==3496)&(m.layer=='alt_band')&m.member]
    assert len(woodland)==2 and (woodland.log2_lift<0).all()
    assert classes[(classes.atom==3496)&(classes.layer=='alt_band')].geo_class.iloc[0]=='unstructured'
    oldphoto=json.loads((PHOTOS/'done.json').read_text())
    historic_score_sha=oldphoto['inputs'][str(DICT/'score_meta.json')]['sha256']
    assert historic_score_sha==ident(DICT/'score_meta.json')['sha256']
    inputs=[OLD/(n+'.parquet') for n in ['membership','atom_layer_class','atoms_geography']]+[
      OLD/'registration.json',OLD/'membership_meta.json',OLD/'classify_meta.json',OLD/'units/units_meta.json',
      OLD/'fields/fields_meta.json',OLD/'fields/codes_frame_max64_meta.json',DICT/'atoms.npy',DICT/'params.pt',
      DICT/'score_meta.json',DICT/'summary_e149_cool2.json',PHOTOS/'examples.json',PHOTOS/'done.json',
      GLOBAL/'illustrative_reviews.json',GLOBAL/'anchors/diagnostic_review/observations.json',
      REPO/'v2/RESULTS.md',BIO,selector_file,decode_file,GP/'s39c_region_fields_stream.py',Path(__file__)]
    summary=dict(scope='Read-only join of existing selected atom localization and stored geographic results; no new fit, test, p-value or map.',
      atoms=ATOMS,source_tables={n:len(d) for n,d in frames.items()},dictionary_configuration=CONFIG,
      identity_status='Same recorded dictionary configuration and atom namespace; current decoder/parameter hashes recorded now. Historical S39 metadata does not provide a decoder-content hash, so bit-identical historical decoder provenance is not retroactively claimed.',
      localization_score_metadata_historical_sha_matches_current=True,
      geographic_scope=dict(selector_frames=fields['n_frames'],all_cells=units['n_cells'],powered_cells=units['n_cells_powered'],
        place_units='1-km comparison lattice',pooling=fields['source'],motif_pooling=fields['motif_codes'],
        capture_design_columns=fields['design_columns'],altitude_edges_m=edges,
        selector_decode_missing_rows=decode_missing,selector_decode_missing_fraction=decode_missing/len(selector),
        selector_decode_valid_rows=len(selector)-decode_missing,
        decode_audit='Exact intersection of stored S39 frame_units.row with authoritative full native-row patch_decode_valid.npy. Historical stream selected by selector membership without excluding original decode failures or invalid norms.',
        class_assignment='Majority geographic class per 1-km cell; municipality-derived biogeoregion and camera-location elevation.'),
      biogeoregion_labels=names,observations_are='Previously recorded qualitative image observations, copied separately; not classifier training labels or newly verified semantic admissions.',
      conclusions=['Atom 2148 has stored positive Alpennordflanke association despite inspected vehicle-equipment activations; geographic association alone cannot define landscape meaning.',
        'Atom 3496 has stored negative high-altitude associations while its stored layer class is unstructured. This classification means no positive admitted enrichment, not absence of geographic structure or landscape content.',
        'Positive and negative stored effects are preserved. Raw log2_lift and residual-field d_obs are separate measures.',
        'The records use 9,525,693 selector frames and a 1-km comparison grid, not new adaptive full-corpus means. Untruncated frame maxima feed fields; top-64 pooled codes are for motifs only.',
        f'The old selector includes {decode_missing:,} original patch-decode failures ({100*decode_missing/len(selector):.4f}%). Missing-input bias is possible; these fields support candidate discovery but do not certify a new decoded-only analysis. This audit does not quantify impact or invalidate all stored tests.',
        'Stored p/q/member values retain their original S39 method and qualifications; no new significance or calibration is performed.'],
      summaries=summaries,inputs=[ident(p) for p in inputs],checks=['All 8 requested atom IDs occur uniquely at table keys',
        'Converged configuration agrees in score and pooled metadata and untruncated-field description',
        'Recorded 1-km and 9,525,693 selector scope retained','All 12 original photo paths and max agreements verified',
        'Historical localization score-metadata hash matches current','2148 positive bioregion counterexample retained',
        '3496 negative-only altitude effects retained separately from unstructured class',
        'Exact selector rows are unique and in the authoritative decode-mask native namespace',
        'Tiny stored p/q values preserved as float64 rather than decimal-rounded JSON'])
    write_json(OUT/'summary.json',summary);write_json(OUT/'photo_evidence.json',photo_records)
    e=html.escape
    chunks=['<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Localized atoms and existing geography</title><style>body{font:16px system-ui;color:#16252b;background:#f7f8f5;max-width:1200px;margin:32px auto;padding:0 24px;line-height:1.5}article{background:white;border:1px solid #d5dfdf;padding:24px;margin:24px 0;border-radius:8px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;border-bottom:1px solid #ddd;padding:8px}.photos{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:12px}figure{margin:12px 0}img{width:100%;height:auto}.note{padding:18px;background:#e8eee8}.muted{color:#54646b}details{margin:16px 0}summary{cursor:pointer}</style></head><body><h1>Localized atoms and existing geographic evidence</h1><p>Eight existing atom examples, with their stored geographic results. This page performs no new fitting or semantic classification.</p>',
      '<div class="note"><strong>Geography supports interpretation; it does not establish what an atom depicts.</strong> Atom 2148 has a positive stored biogeoregional association and inspected vehicle-equipment activations. Atom 3496 has negative high-altitude effects despite the stored “unstructured” label.</div>',
      '<p class="muted">Scope: 9,525,693 selector frames; 38,588 observed 1-km cells (33,412 powered). Geography uses untruncated per-frame regional maxima. The top-64 pooled cache is used for motifs only. This is the older comparison grid, not an adaptive full-corpus map.</p>',
      f'<p class="note">The historical selector includes <strong>{decode_missing:,} original patch-decode failures ({100*decode_missing/len(selector):.4f}%)</strong>. Their codes can contain encoder-bias activity. These stored fields support candidate discovery, but cannot certify a new decoded-only analysis. The impact on individual stored results has not been measured here.</p>',
      f'<p><a href="{e(relative(OUT/"summary.json"))}">Provenance and all selected records</a> · <a href="{e(relative(GLOBAL/"anchors/diagnostic_review/index.html"))}">Existing diagnostic photographs</a></p>']
    for s in summaries:
        a=s['atom'];chunks.append(f'<article id="atom-{a}"><h2>Atom {a}</h2><h3>Stored geographic associations</h3>')
        if s['existing_associations']:
            chunks.append('<table><thead><tr><th>Layer / class</th><th>Direction</th><th>log₂ lift</th><th>Residual contrast</th><th>Stored q</th></tr></thead><tbody>')
            for r in s['existing_associations']:chunks.append(f'<tr><td>{e(r["layer"])}: {e(r["class_display"])}</td><td>{e(r["signed_raw_effect"])}</td><td>{r["log2_lift"]:+.3f}</td><td>{r["d_obs"]:+.5f}</td><td>{r["q"]:.3g}</td></tr>')
            chunks.append('</tbody></table>')
        else:chunks.append('<p>No stored admitted biogeoregion or altitude association. This is not a finding that the atom lacks landscape content.</p>')
        g=s['existing_geography'];chunks.append(f'<p class="muted">Stored residual Moran’s I: {g["morans_i_resid"]:.3f}; incidence Gini: {g["gini_incidence"]:.3f}. Both can also describe geographic capture patterns.</p><h3>Existing photographic observations</h3>')
        for o in s['existing_photographic_observations']:chunks.append(f'<details><summary>Recorded observation ({e(Path(o["source"]).name)})</summary><p>{e(o["observation"])}</p></details>')
        photos=[p for p in photo_records if p['atom']==a]
        if photos:
            chunks.append('<div class="photos">')
            for p in photos:chunks.append(f'<figure><a href="{e(relative(Path(p["path"])))}"><img loading="lazy" src="{e(relative(Path(p["path"])))}" alt="Stored atom {a} activation photograph"></a><figcaption>{e(p["source"])} · STL context {p["stl_type"]} · native row {p["native_row"]}</figcaption></figure>')
            chunks.append('</div>')
        else:chunks.append(f'<p><a href="{e(relative(GLOBAL/"anchors/diagnostic_review/index.html"))}">Open existing diagnostic review</a></p>')
        chunks.append('</article>')
    chunks.append('<p class="muted">Activation supports are 8×8 regional evidence, not segmentation masks. Dictionary identity is linked by recorded configuration and atom number; current file hashes do not retroactively supply missing historical decoder hashes.</p></body></html>')
    page=''.join(chunks)
    tmp=OUT/'index.html.tmp';tmp.write_text(page);tmp.replace(OUT/'index.html')
    products=[OUT/(n+'_selected.parquet') for n in frames]+[OUT/'summary.json',OUT/'photo_evidence.json',OUT/'index.html']
    write_json(OUT/'complete.json',dict(outputs=[ident(p) for p in products],inputs=summary['inputs'],checks=len(summary['checks'])))
    print(json.dumps(dict(output=str(OUT),table_rows=summary['source_tables'],checks=len(summary['checks']),associations={str(s['atom']):s['existing_associations'] for s in summaries}),indent=2))

if __name__=='__main__':main()
