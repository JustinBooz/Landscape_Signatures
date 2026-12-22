"""Internal evidence report. Stage existence is never treated as scientific success."""
import html,json,time
from pathlib import Path
import numpy as np
from .store import atomic_json


def read(path,default=None):
    path=Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def render(data):
    esc=lambda x:html.escape(str(x))
    axes=[]
    language=data.get('language') or {};terms={}
    for claim in language.get('claims',[]):
        terms.setdefault(claim['axis'],[]).append(claim)
    variance=data.get('variance',[]);total=sum(max(0,v) for v in variance)
    for axis,value in enumerate(variance):
        poles=[]
        for sign in (-1,1):
            rows=[r for r in terms.get(axis,[]) if r.get('sign')==sign]
            poles.append('<br>'.join(esc(r['term'])+' <small>('+esc(r['lang'])+'; '+esc(r['naming'])+')</small>' for r in rows) or 'Uncharacterized')
        axes.append(f'<tr><td>{axis+1}</td><td>{value:.6g}</td><td>{100*value/total if total else 0:.3f}%</td><td>{poles[0]}</td><td>{poles[1]}</td></tr>')
    stages=''.join('<tr><td>'+esc(k)+'</td><td>'+esc(v)+'</td></tr>' for k,v in data['status'].items())
    evaluations=[]
    for key,value in (data.get('confirmation') or {}).get('evaluations',{}).items():
        s=value['summary'];f=s.get('fidelity',{})
        evaluations.append('<tr><td>'+esc(key[:12])+'</td><td>'+esc(s.get('T'))+'</td><td>'+esc(s.get('S'))+'</td><td><pre>'+esc(json.dumps(f,indent=2))+'</pre></td></tr>')
    claims=''.join('<li>'+esc(c.get('id'))+': '+('confirmed within its stated scope' if c.get('confirmed') else 'not confirmed / unresolved')+'</li>' for c in (data.get('freeze') or {}).get('claims',[]))
    return '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Multilevel landscape axes: evidence release</title><style>
body{font:16px/1.5 system-ui;margin:0;color:#17221d;background:#f6f4ed}main{max-width:1300px;margin:auto;padding:32px}h1{font-size:2.3rem}
table{border-collapse:collapse;width:100%;background:white}td,th{padding:10px;text-align:left;border-bottom:1px solid #ddd;vertical-align:top}small{color:#526058}
pre{white-space:pre-wrap;font-size:12px}aside{padding:18px;background:#e9ede2;border-left:4px solid #58715d}input{padding:10px;margin:12px 0;width:60%}a{color:#18553e}
</style><main><h1>Multilevel landscape axes</h1><p>Internal research release. The current instrument links retained sparse atom tokens, their original image positions, scene fields and geographic evidence.</p>
<aside>Numerical projection coverage, scene-score variance, geographic predictability and photographic meaning are different results. A fitted model or completed stage does not establish a named landscape dimension.</aside>
<h2>Execution and evidence status</h2><table><tr><th>Product</th><th>Status</th></tr>'''+stages+'''</table>
<h2>Frozen model comparisons</h2><ul>'''+claims+'''</ul><table><tr><th>Model</th><th>Observed-token T</th><th>Held-out-cell S</th><th>Coverage definitions and values</th></tr>'''+''.join(evaluations)+'''</table>
<h2>Every scene axis, in frozen variance order</h2><p>These percentages describe variation of estimated scene fields. They are not percentages of original token variation or explained named landscape variation. Captions characterize already frozen axes. No label below has received human photographic validation unless an actual review record says so.</p>
<input id="filter" aria-label="Filter axis terms" placeholder="Filter by axis number or measured term"><table id="axes"><thead><tr><th>Axis</th><th>Score variance</th><th>Share of estimated field variance</th><th>Low pole</th><th>High pole</th></tr></thead><tbody>'''+''.join(axes)+'''</tbody></table>
<h2>Place and local evidence</h2><p>Observed capture distributions and geographic predictions remain separate. Distinct coordinates and panorama IDs do not certify independent acquisition. Unresolved acquisition identity stays visible. Local gains are conditional on their overlapping contexts and are never added as national explained variance.</p>
<h2>Limits and unfinished work</h2><pre>'''+esc(json.dumps(data.get('remaining',{}),indent=2))+'''</pre>
<p><a href="evidence.json">Download the complete evidence index</a>. This report does not select the final 18 study sites or alter the published website.</p></main>
<script>document.getElementById('filter').oninput=e=>{const q=e.target.value.toLowerCase();document.querySelectorAll('#axes tbody tr').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(q))}</script></html>'''


def run(store,args):
    begun=time.time();directory=store.out/'release'/'report';directory.mkdir(parents=True,exist_ok=True)
    status={}
    for stage in ('visual_fit','geographic_fit','production_fit','calibrate','final_test','freeze','corpus_score','place_estimates','local_extensions','characterize'):
        try:
            receipt=store.verify(stage);status[stage]='partial completed product' if receipt.get('extra',{}).get('partial') else 'receipt verified; inspect claim statuses separately'
        except Exception as error:status[stage]='unavailable or stale: '+str(error)
    def pointed(name):
        pointer=read(store.out/'release'/name)
        return read(pointer['path']) if pointer and 'path' in pointer else pointer
    freeze=read(store.out/'release'/'freeze.json');production=read(store.out/'production'/'final.json')
    variance=[]
    if freeze and production:
        with np.load(production['models'][freeze['primary']]['axes']['axes']) as z:variance=z['scene_variance'].tolist()
    calibration=read(store.out/'calibration'/'calibration.json',{})
    data=dict(generation=store.gen.name,status=status,freeze=freeze,confirmation=read(store.out/'confirmation'/'confirmation.json'),
        variance=variance,language=pointed('language.json'),local=pointed('local.json'),places=read(store.out/'release'/'places'/'places.json'),
        remaining=dict(geographic_and_source_transfer='separate held-out spatial/source experiments pending',
            place_predictive_calibration={k:v.get('place_predictive_variation') for k,v in calibration.items()},
            photographic_review='two blinded human reviewers not yet supplied',
            neighborhood_atlas='exact on-demand profiles available; comprehensive cross-axis neighborhood atlas not completed',
            study_sites='final 18-site joint selection criterion not specified'),
        source_generation='current frozen multilevel model only; previous-generation discoveries not relabeled')
    atomic_json(directory/'evidence.json',data);(directory/'index.html').write_text(render(data))
    store.write_receipt('report',[directory/'evidence.json',directory/'index.html'],started=begun,
                        counts=dict(axes=len(variance)),extra=dict(partial=True,internal_only=True))
    return data
