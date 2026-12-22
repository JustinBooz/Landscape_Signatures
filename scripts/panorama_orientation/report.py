"""Build an offline inspection map, photo gallery and interoperable pose export."""
import argparse,collections,csv,html,json,math
from pathlib import Path
from pyproj import Transformer


def build(out):
    status=json.loads((out/'status.json').read_text());rows=status['records']
    review=json.loads((out/'visual_review.json').read_text()) if (out/'visual_review.json').exists() else {}
    seqdir=out/('sequence_v2' if (out/'sequence_v2/results.json').exists() else 'sequence')
    sequence=json.loads((seqdir/'results.json').read_text()) if (seqdir/'results.json').exists() else {}
    sequence_nodes={r['capture_id']:r for r in sequence.get('nodes',[])}
    gps=json.loads((seqdir/'gps_anchor.json').read_text()) if (seqdir/'gps_anchor.json').exists() else {}
    gps_nodes={r['capture_id']:r for r in gps.get('nodes',[])}
    gps_review=json.loads((seqdir/'previews/visual_review.json').read_text()) if (seqdir/'previews/visual_review.json').exists() else {}
    es=[r['e'] for r in rows];ns=[r['n'] for r in rows]
    esc=html.escape
    colors={'candidate_supported':'#16795b','ambiguous':'#c97810','missing_ground':'#777','missing_geometry':'#777','insufficient_roofline':'#777','image_invalid':'#9f3434'}
    counts=collections.Counter(r['status'] for r in rows)
    def fmt(v):return '—' if v is None else f'{v:.2f}'
    def map_svg(provider=None,method='baseline'):
        subset=[(i,r) for i,r in enumerate(rows) if provider is None or r.get('provider')==provider]
        if not subset:return '<p>No completed captures yet.</p>'
        es=[r['e'] for _,r in subset];ns=[r['n'] for _,r in subset]
        loe,hie=min(es)-30,max(es)+30;lon,hin=min(ns)-30,max(ns)+30
        scale=min(1120/(hie-loe),470/(hin-lon))
        def xy(e,n):return 60+(e-loe)*scale,500-(n-lon)*scale
        s=['<svg viewBox="0 0 1200 550" role="img" aria-label="Camera locations and estimated compass headings in Swiss LV95"><rect x="0" y="0" width="1200" height="550" fill="#eef2ef"/>']
        step=max(50,math.ceil(max(hie-loe,hin-lon)/8/50)*50)
        for e in range(math.ceil(loe/step)*step,math.floor(hie/step)*step+1,step):
            x,_=xy(e,lon);s.append(f'<path d="M{x} 20V500" stroke="#ccd5cf"/><text x="{x}" y="525" font-size="12">{e}</text>')
        for n in range(math.ceil(lon/step)*step,math.floor(hin/step)*step+1,step):
            _,y=xy(loe,n);s.append(f'<path d="M60 {y}H1180" stroke="#ccd5cf"/><text x="2" y="{y}" font-size="12">{n}</text>')
        for i,r in subset:
            x,y=xy(r['e'],r['n']);c=colors.get(r['status'],'#777');heading=r.get('centre_heading_deg')
            if method=='gps':
                heading=gps_nodes.get(r['capture_id'],{}).get('gps_translation_centre_heading_deg');c='#34658c' if heading is not None else '#888'
            s.append(f'<a href="#p{i}"><title>{esc(r["capture_id"])}: {esc(r["status"])}</title>')
            if heading is not None:
                a=math.radians(heading);s.append(f'<path d="M{x} {y}l{16*math.sin(a)} {-16*math.cos(a)}" stroke="{c}" stroke-width="2"/>')
            s.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{c}" stroke="white"/></a>')
        return ''.join(s)+'</svg>'
    ledger=json.loads((out/'transfer_ledger.json').read_text()) if (out/'transfer_ledger.json').exists() else {}
    cards=[]
    features=[];tr=Transformer.from_crs(2056,4326,always_xy=True)
    for i,r in enumerate(rows):
        import hashlib
        key=hashlib.sha256(r['capture_id'].encode()).hexdigest()[:20]
        overlay=out/'captures'/key/'overlay.jpg'
        heading=r.get('centre_heading_deg');reference=r.get('reference_heading_deg')
        body=f'<article id="p{i}" data-status="{esc(r["status"])}"><h2>{i+1}. {esc(r["provider"] or "unknown")} · {esc(r["capture_id"][:12])}</h2><p class="tag" style="color:{colors.get(r["status"],"#777")}">{esc(r["status"].replace("_"," "))}</p><p>Image-centre heading: <b>{fmt(heading)}°</b> · recorded compass: {fmt(reference)}° · difference: {fmt(r.get("difference_from_reference_deg"))}° · sector disagreement: {fmt(r.get("sector_disagreement_deg"))}°</p><p>LV95 {r["e"]:.2f}, {r["n"]:.2f}. {esc("; ".join(r.get("reasons",[])) or r.get("reason", "Operational support screen passed; precision is unvalidated."))}</p>'
        vr=review.get('records',{}).get(r['capture_id'])
        if vr:body+=f'<p class="notice"><b>Visual review: {esc(vr["assessment"].replace("_"," "))}.</b> {esc(vr["reason"])}</p>'
        sn=sequence_nodes.get(r['capture_id'])
        if sn:
            body+=f'<p>Image-only rotation relative to route anchor: {fmt(sn.get("relative_offset_deg"))}°. Sequence/LiDAR heading hypothesis: {fmt(sn.get("sequence_centre_heading_deg"))}°. <b>Not accepted:</b> {esc("; ".join(sn.get("warnings",[])) or sn["status"])}.</p>'
        gn=gps_nodes.get(r['capture_id'])
        if gn:body+=f'<p>Image-motion + recorded-position heading: <b>{fmt(gn.get("gps_translation_centre_heading_deg"))}°</b>. {esc(gn["status"].replace("_"," "))}; external absolute accuracy remains unvalidated.</p>'
        if (seqdir/'previews'/f'{key}.jpg').exists():
            body+=f'<h3>Translation/GPS candidate</h3><img loading="lazy" src="{seqdir.name}/previews/{key}.jpg" alt="Panorama and LiDAR rooflines at the translation/GPS candidate heading">'
            gv=gps_review.get('records',{}).get(r['capture_id'])
            if gv:body+=f'<p>{esc(gv["reason"])}</p>'
            if overlay.exists():body+=f'<details><summary>Original roofline-only baseline</summary><img loading="lazy" src="captures/{key}/overlay.jpg" alt="Original baseline overlay, retained for comparison"></details>'
        elif overlay.exists():body+=f'<p>Roofline-only baseline overlay (not the translation/GPS pose):</p><img loading="lazy" src="captures/{key}/overlay.jpg" alt="Source panorama with baseline projected rooflines">'
        body+=f'<p><a href="captures/{key}/result.json">Source, geometry and pose evidence</a></p></article>';cards.append(body)
        lon,lat=tr.transform(r['e'],r['n'])
        features.append(dict(type='Feature',geometry=dict(type='Point',coordinates=[lon,lat]),properties={k:r.get(k) for k in ['capture_id','provider','e','n','status','centre_heading_deg','eye_height_m','ground_z_m','sector_disagreement_deg','reference_heading_deg','difference_from_reference_deg','pose_scope','orientation_accuracy']}))
        features[-1]['properties'].update(heading_reference='EPSG:2056 grid north',visual_review=vr,production_accepted=False)
        features[-1]['properties']['sequence']=sn
        features[-1]['properties']['gps_translation_anchor']=gn
    (out/'orientations.geojson').write_text(json.dumps(dict(type='FeatureCollection',features=features),indent=2)+'\n')
    (out/'orientations.jsonl').write_text(''.join(json.dumps(f['properties'])+'\n' for f in features))
    counts_html=' · '.join(f'<b>{v}</b> {esc(k.replace("_"," "))}' for k,v in sorted(counts.items()))
    content='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Biel/Bienne panorama orientation pilot</title><style>body{font:16px/1.55 system-ui,sans-serif;color:#20322b;background:#f6f7f3;max-width:1200px;margin:32px auto;padding:0 24px}h1{font-size:32px;line-height:1.2}h2{font-size:21px}p{max-width:1000px}a{color:#12694c}article{background:white;border:1px solid #d9e0da;border-radius:8px;padding:20px;margin:24px 0}img,svg{display:block;width:100%;height:auto}.tag{font-weight:700}select{font:inherit;padding:8px}nav{margin:20px 0}.notice{border-left:4px solid #be8b40;padding-left:16px}article:target{outline:3px solid #16795b}small{color:#55675e}</style><h1>Biel/Bienne: panorama orientation pilot</h1>'''
    content+=f'<p><b>{status["completed"]}</b> processed of {status["total_candidates"]} cached candidates; {status["remaining"]} remain. The local batch is complete; all geographic headings remain provisional.</p>'
    content+='<p><b>Scope:</b> 71 full Panoramax photographs along one approximately 384 m route near the northwest edge of the 15 km Biel study frame, plus one separate Apple development panorama. This is an initial operational batch, not citywide coverage or 72 independent places.</p>'
    if sequence:
        components=[c for c in sequence['components'] if len(c['nodes'])>1]
        content+=f'<h2>Whole-panorama relative registration</h2><p><b>{sequence["accepted_edges"]} of {sequence["planned_edges"]} neighboring-image comparisons</b> passed image-geometric checks, connecting {sum(len(c["nodes"]) for c in components)} panoramas. The saved graph retains full relative rotations, translation directions where supported, out-of-fit matches and triangle checks. These overlapping route comparisons are dependent observations.</p><p>The current extraction uses an explicit −15° to +35° elevation band to exclude the camera vehicle and upper sky. The first unmasked run is retained as a failed control: self-matching vehicle features made its apparent success unreliable.</p>'
        for c in components:
            content+=f'<p class="notice"><b>Absolute roofline consensus remains unresolved.</b> Its root heading is {fmt(c.get("root_heading_deg"))}°, but alternating azimuth sectors disagree by {fmt(c.get("sector_split_deg"))}° and contiguous route halves disagree by {fmt(c.get("contiguous_half_disagreement_deg"))}°. Relative registration does not by itself determine north.</p>'
        if (seqdir/'relative_strip.jpg').exists():
            content+=f'<figure><img src="{seqdir.name}/relative_strip.jpg" alt="Three full panoramas rotated into one common relative frame"><figcaption>Three route photographs aligned to one image-defined frame. Parallax remains; no north direction is asserted.</figcaption></figure>'
        content+=f'<p><a href="{seqdir.name}/results.json">Relative pose graph and absolute-consensus diagnostics</a> · <a href="{seqdir.name}/contract.json">Sequence input and implementation identities</a></p>'
        if gps:
            content+='<h2>Absolute orientation from image motion and known positions</h2><p>The recovered translation direction between photographs is compared with their recorded geographic displacement. This determines a candidate north direction without using recorded compass headings or LiDAR rooflines. Position errors, near-zero motion and incorrect visual translation can still bias it.</p>'
            for c in gps.get('components',[]):
                if c.get('circular_median_deg') is not None:content+=f'<p>Route anchor: {fmt(c["circular_median_deg"])}°; median absolute angular deviation among contributing edges: {fmt(c.get("median_absolute_deviation_deg"))}°. This spread is descriptive, not an absolute-error confidence interval.</p>'
            content+=f'<p><a href="{seqdir.name}/gps_anchor.json">Translation/GPS evidence, baseline sensitivity and limitations</a></p>'+map_svg('panoramax','gps')
            if gps_review:content+=f'<p class="notice"><b>Photographic check:</b> {esc(gps_review["conclusion"])} <a href="{seqdir.name}/previews/visual_review.json">Six-image review</a>.</p>'
            content+='<p><small>Blue arrows show provisional translation/GPS image-centre headings; north up. No pose is automatically accepted for training or 3D indexing.</small></p>'
        content+='<h2>Per-camera roofline baseline</h2>'
    content+=f'<p>Baseline screening outcomes: {counts_html}. Visual review below overrides any implication of automatic acceptance.</p>'
    if review:content+=f'<p class="notice"><b>Photo review finding:</b> {esc(review["conclusion"])} <a href="visual_review.json">Review evidence</a>.</p>'
    content+='<p>Headings are estimated from LiDAR rooflines at each recorded camera position, relative to Swiss LV95 grid north. Recorded compass metadata is withheld from estimation and shown afterwards for comparison; the small grid-to-true-north convergence is not corrected in this descriptive difference. The arrows indicate the estimated heading of the original image’s centre column.</p><p class="notice">Exploratory yaw-and-height estimates, assuming level panoramas and fixed horizontal positions. Supported means a heuristic consistency screen passed; it does not mean surveyed accuracy. Recorded compass-to-image-centre convention is not independently established. No scene-graph nodes or training pairs are qualified by this run.</p>'
    content+=f'<p>Geometry transfer: {ledger.get("bytes_received",0)/1e6:.1f} MB in {ledger.get("requests_started",0)} requests. Cached geometry is reused between nearby cameras. Stop: {esc(status.get("stop_reason") or "batch complete")}.</p>'
    content+='<nav><a href="orientations.geojson">Geographic orientation export</a> · <a href="orientations.jsonl">Pose records</a> · <a href="status.json">Run status</a> · <a href="contract.json">Bound run configuration</a></nav><h2>Observed camera locations · LV95</h2><p><button onclick="document.getElementById(\'overview\').hidden=false;document.getElementById(\'route\').hidden=true">All locations</button> <button onclick="document.getElementById(\'overview\').hidden=true;document.getElementById(\'route\').hidden=false">Panoramax route</button></p><div id="overview">'+map_svg()+'</div><div id="route" hidden>'+map_svg('panoramax')+'</div>'
    content+='<p><small>Local coordinate map, north up; no inferred geographic coverage between cameras. Click a camera to inspect its photograph. Green: supported candidate; amber: ambiguous; grey: insufficient geometry.</small></p><label>Show <select id="filter"><option value="all">all outcomes</option>'+''.join(f'<option value="{esc(k)}">{esc(k.replace("_"," "))}</option>' for k in sorted(counts))+'</select></label>'
    content+=''.join(cards)+'''<script>document.getElementById('filter').addEventListener('change',e=>{for(const a of document.querySelectorAll('article'))a.hidden=e.target.value!=='all'&&a.dataset.status!==e.target.value});</script></html>'''
    temp=out/'report.tmp.html';temp.write_text(content);temp.replace(out/'report.html')
    print(json.dumps(dict(report=str(out/'report.html'),counts=counts,completed=len(rows),geometry_MB=ledger.get('bytes_received',0)/1e6)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);build(p.parse_args().out)
