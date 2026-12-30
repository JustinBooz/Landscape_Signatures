"""CPU-only eight-view Layer-12 public-graph augmentation readout.

The old three-phase rings are read from their accepted saved readout. Only the
new 67.5-degree public graphs are opened. No graph producer or image is run.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import step9_crop_phase_relations as old

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
OLD = ROOT/'step9_crop_phase_20261230'
NEW = ROOT/'step9_augmentation_20261230'
OUT = NEW/'relations'
WIDTHS = (1024,512)
PHASES = (0,22.5,45,67.5)
ENSEMBLES = {'A':(0,45),'B':(22.5,67.5)}
COLUMNS = old.COLUMNS
MAX_GRAPH_BYTES = 3*1024**3
MAX_OUTPUT_BYTES = 100*1024**2


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    payload=(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    if len(payload)>MAX_OUTPUT_BYTES: raise RuntimeError('100 MB output allowance exceeded')
    tmp.write_bytes(payload);tmp.replace(path)


def spec() -> dict:
    return {
        'schema':'step9_augmentation_relations_specification/1',
        'input':'saved Step9 Layer-12 public-graph face/ring readout at 0,22.5,45 degrees; new 67.5-degree saved public graphs only',
        'source_layer':12,
        'ensemble_A':[0,45], 'ensemble_B':[22.5,67.5],
        'ensemble_operator':'per-column arithmetic mean of two complete four-face ring scalar descriptors, equivalently equal mean of all eight face descriptors; never average pairwise squared distances',
        'eligibility':'each ensemble column needs eight observed face column means and both source four-view rings complete; a contrast needs both ensembles for both images; missing never zero-filled',
        'matched_baseline':'equal average of the two four-face squared-distance contrasts 0 versus 22.5 and 45 versus 67.5 degrees, each computed on exactly the same per-column complete eight-face population as A versus B; reference and repeat comparisons apply corresponding A/B component assignments',
        'nuisance':'one A versus B squared scalar difference for each same image, width, quartet',
        'reference':'same-month between-place iA-jA and iB-jB, all four A/B ensemble assignments: eight squared scalar distances per quartet and width; baseline uses all four 0/22.5 phase assignments for those same image pairs',
        'repeat':'descriptive scalar place-difference inner product (iA-jA)*(iB-jB), where each observation is first averaged equally over its A and B eight-view ensemble values (equivalent to all 16 independent A/B assignments); may be negative. Report raw contrast, same-month between-place energy mean 0.5*((iA-jA)^2+(iB-jB)^2), and their ratio only for positive energy. Verify distance-polarization identity. Same-place across-visit squared distances are separate diagnostics.',
        'resolution':'A high versus A low and B high versus B low for each image; descriptive only',
        'ratio':'per quartet, width and column, mean of all four supported nuisance squared distances divided by mean of all eight supported reference squared distances; 4/4 and 8/8 required with positive reference denominator; baseline computed on exactly same eligible comparison rows. Repeat inner product uses four complete grand-mean images and its own energy denominator.',
        'aggregate':'equal-quartet mean of nuisance and reference means only across fully supported quartets, separately by width and column; no cross-column score',
        'coverage':'per-face status, actual directed observation denominators and category counts retained; complete face/column support counts explicit',
        'algebraic':'unweighted bidirectional sin_delta_azimuth is zero and target_elevation_rad duplicates source_elevation_rad; ratios for these two columns suppressed',
        'scope':'within-face graph relations only; no invented cross-face edges, full-sphere graph, scene meaning, independent validation or national claim',
    }


def existing_spec() -> None:
    p=OUT/'specification.json'; desired=json.loads(json.dumps(spec()))
    if p.exists():
        if json.loads(p.read_text())!=desired: raise ValueError('Frozen augmentation specification differs')
    else: save(p,desired)


def mean(values: list[float]) -> float | None:
    return sum(values)/len(values) if values else None


def index_prior(doc: dict) -> tuple[dict,dict]:
    face={(r['quartet'],r['width'],r['phase'],r['capture'],r['face']):r for r in doc['face_rows']}
    ring={(r['quartet'],r['width'],r['phase'],r['capture']):r for r in doc['ring_rows']}
    if len(face)!=1152 or len(ring)!=288:
        raise ValueError('Prior saved face/ring universe differs')
    return face,ring


def new_675() -> tuple[dict,dict,int,dict]:
    receipt=NEW/'run'/'run_receipt.json'
    if not receipt.exists() or json.loads(receipt.read_text()).get('status')!='complete':
        raise RuntimeError('New 67.5-degree extraction has not completed')
    faces={};rings={};graph_bytes=0;counts=Counter()
    for q in range(12):
        for w in WIDTHS:
            sid=f'q{q:02d}_w{w}_p675'
            for ci in range(4):
                base=NEW/'run'/'sets'/sid/f'c{ci}'
                ring_meta_path=base/'ring.json'
                ring_meta=json.loads(ring_meta_path.read_text()) if ring_meta_path.exists() else None
                one=[]
                for fi in range(4):
                    path=base/f'f{fi}'/'graph.json'
                    if not path.exists():
                        row={'status':'graph_file_missing','columns':{c:None for c in COLUMNS},
                             'reason':'graph_file_missing'}
                    else:
                        size=path.stat().st_size;graph_bytes+=size
                        if graph_bytes>MAX_GRAPH_BYTES: raise RuntimeError('3 GB graph read allowance exceeded')
                        row=old.face_readout(json.loads(path.read_text()),67.5+90*fi)
                    one.append(row)
                    faces[(q,w,67.5,ci,fi)]=row
                    counts[row['status']]+=1
                ring=old.ring_readout(one)
                rings[(q,w,67.5,ci)]=ring
                if ring_meta and ring_meta['status']=='complete_four_view_ring' and ring['status']!='complete_four_view_ring':
                    raise ValueError('Producer complete ring differs from graph readout')
    return faces,rings,graph_bytes,dict(counts)


def combine_rings(ring_a: dict, ring_b: dict, fa: list[dict], fb: list[dict]) -> dict:
    """Mean explicit scalar descriptors with exact eight-face support."""
    if len(fa)!=4 or len(fb)!=4: raise ValueError('Expected four faces in each ring')
    ring_ok=(ring_a['status']=='complete_four_view_ring' and
             ring_b['status']=='complete_four_view_ring')
    cols={};support={}
    for c in COLUMNS:
        face_list=fa+fb
        available=[f for f in face_list if f['status']=='measured_public_graph' and
                   f['columns'][c] is not None]
        observed_faces=len(available)
        observed_directed=sum(f.get('denominators',{}).get(c,0) for f in available)
        valid=ring_ok and observed_faces==8 and ring_a['columns'][c] is not None and ring_b['columns'][c] is not None
        cols[c]=(ring_a['columns'][c]+ring_b['columns'][c])/2 if valid else None
        support[c]={'observed_faces':observed_faces,'required_faces':8,
                    'directed_observations':observed_directed,
                    'eligible':bool(valid)}
        if valid:
            direct=mean([f['columns'][c] for f in face_list])
            if not math.isclose(cols[c],direct,rel_tol=1e-11,abs_tol=1e-11):
                raise ValueError('Eight-face aggregation identity failed')
    categories={}
    for relation in ('depth','occlusion','touch'):
        aggregate=Counter()
        for f in fa+fb: aggregate.update(f.get('categories',{}).get(relation,{}))
        categories[relation]=dict(aggregate)
    return {'status':'complete_eight_view_ring' if ring_ok else 'incomplete_eight_view_ring',
            'columns':cols,'support':support,'categories':categories,
            'four_view_statuses':[ring_a['status'],ring_b['status']]}


def pair(kind: str,q: int,w_a: int,w_b: int,ci_a: int,ci_b:int,
         label_a:str,label_b:str,ensemble:dict,rings:dict) -> dict:
    a=ensemble[q,w_a,ci_a,label_a];b=ensemble[q,w_b,ci_b,label_b]
    # All baseline contrasts use exactly the same eight-face eligible images.
    phase_a=ENSEMBLES[label_a]
    phase_b=ENSEMBLES[label_b]
    columns={};baseline={}
    for c in COLUMNS:
        x,y=a['columns'][c],b['columns'][c]
        eligible=x is not None and y is not None
        columns[c]=(x-y)**2 if eligible else None
        partial=[]
        for p_a,p_b in zip(phase_a,phase_b):
            vx=rings[q,w_a,p_a,ci_a]['columns'][c]
            vy=rings[q,w_b,p_b,ci_b]['columns'][c]
            if vx is None or vy is None:break
            partial.append((vx-vy)**2)
        baseline[c]=mean(partial) if eligible and len(partial)==2 else None
    return {'kind':kind,'quartet':q,'width_a':w_a,'width_b':w_b,
            'capture_a':ci_a,'capture_b':ci_b,'ensemble_a':label_a,'ensemble_b':label_b,
            'squared_difference':columns,'matched_baseline_squared_difference':baseline,
            'complete_eight_view_images':a['status']=='complete_eight_view_ring' and b['status']=='complete_eight_view_ring'}


def repeat_polarized(q:int,w:int,ensemble:dict) -> dict:
    vals={}
    for c in COLUMNS:
        phase_values=[ensemble[q,w,ci,label]['columns'][c] for ci in range(4) for label in ('A','B')]
        if any(v is None for v in phase_values):
            vals[c]={'complete_images':0,'raw_inner_product':None,'between_place_energy':None,
                     'inner_product_over_energy':None,'polarization_residual':None}
            continue
        x=[mean([ensemble[q,w,ci,label]['columns'][c] for label in ('A','B')]) for ci in range(4)]
        first=x[0]-x[2];second=x[1]-x[3]
        inner=first*second
        energy=(first*first+second*second)/2
        polarized=((x[0]-x[3])**2+(x[2]-x[1])**2-
                   (x[0]-x[1])**2-(x[2]-x[3])**2)/2
        if not math.isclose(inner,polarized,rel_tol=1e-10,abs_tol=1e-12):
            raise ValueError('Repeat distance-polarization identity failed')
        vals[c]={'complete_images':4,'raw_inner_product':inner,
                 'between_place_energy':energy,
                 'inner_product_over_energy':inner/energy if energy>0 and
                    c not in ('sin_delta_azimuth','target_elevation_rad') else None,
                 'polarization_residual':inner-polarized}
    return {'quartet':q,'width':w,'grand_mean':'equal A/B per observation',
            'columns':vals}


def ratio_rows(rows:list[dict]) -> list[dict]:
    bykind=defaultdict(list)
    for row in rows: bykind[row['kind']].append(row)
    output=[]
    for q in range(12):
        for w in WIDTHS:
            nuisance=[r for r in bykind['same_image_ensemble_shift'] if r['quartet']==q and r['width_a']==w]
            reference=[r for r in bykind['same_month_between_place'] if r['quartet']==q and r['width_a']==w]
            sameplace=[r for r in bykind['same_place_across_visit'] if r['quartet']==q and r['width_a']==w]
            if (len(nuisance),len(reference),len(sameplace))!=(4,8,8):
                raise ValueError('Expected 4 nuisance, 8 reference and 8 repeat rows')
            cols={}
            for c in COLUMNS:
                one={}
                for metric in ('squared_difference','matched_baseline_squared_difference'):
                    ns=[r[metric][c] for r in nuisance];rs=[r[metric][c] for r in reference]
                    ts=[r[metric][c] for r in sameplace]
                    nc,rc,tc=(sum(x is not None for x in xs) for xs in (ns,rs,ts))
                    nm=mean(ns) if nc==4 else None
                    rm=mean(rs) if rc==8 else None
                    tm=mean(ts) if tc==8 else None
                    suppressed=c in ('sin_delta_azimuth','target_elevation_rad')
                    one[metric]={'nuisance_supported':nc,'reference_supported':rc,
                                 'same_place_supported':tc,'nuisance_mean':nm,'reference_mean':rm,
                                 'same_place_mean':tm,'nuisance_to_reference_ratio':nm/rm if not suppressed and nm is not None and rm is not None and rm>0 else None}
                cols[c]=one
            output.append({'quartet':q,'width':w,'nuisance_rows':4,'reference_rows':8,
                           'same_place_rows':8,'columns':cols})
    return output


def aggregate_quartets(ratios:list[dict]) -> list[dict]:
    output=[]
    for w in WIDTHS:
        group=[r for r in ratios if r['width']==w]
        if len(group)!=12: raise ValueError('Expected twelve quartets per width')
        cols={}
        for c in COLUMNS:
            detail={}
            for metric in ('squared_difference','matched_baseline_squared_difference'):
                eligible=[r['columns'][c][metric] for r in group
                          if r['columns'][c][metric]['nuisance_to_reference_ratio'] is not None]
                nm=mean([r['nuisance_mean'] for r in eligible]);rm=mean([r['reference_mean'] for r in eligible]);
                tm=mean([r['same_place_mean'] for r in eligible if r['same_place_mean'] is not None])
                detail[metric]={'complete_quartets':len(eligible),'equal_quartet_nuisance_mean':nm,
                                'equal_quartet_reference_mean':rm,'same_place_mean_on_supported_quartets':tm,
                                'same_place_complete_quartets':sum(r['same_place_mean'] is not None for r in eligible),
                                'ratio_of_equal_quartet_means':nm/rm if nm is not None and rm is not None and rm>0 else None}
            cols[c]=detail
        output.append({'width':w,'quartets_total':12,'columns':cols})
    return output


def aggregate_repeat(rows:list[dict]) -> list[dict]:
    output=[]
    for w in WIDTHS:
        group=[r for r in rows if r['width']==w]
        if len(group)!=12: raise ValueError('Repeat quartet count differs')
        columns={}
        for c in COLUMNS:
            valid=[r['columns'][c] for r in group if r['columns'][c]['raw_inner_product'] is not None]
            inner=mean([r['raw_inner_product'] for r in valid])
            energy=mean([r['between_place_energy'] for r in valid])
            columns[c]={'complete_quartets':len(valid),
                        'equal_quartet_inner_product_mean':inner,
                        'equal_quartet_between_place_energy_mean':energy,
                        'inner_product_over_energy':inner/energy if inner is not None and energy is not None and energy>0 and c not in ('sin_delta_azimuth','target_elevation_rad') else None}
        output.append({'width':w,'quartets_total':12,'columns':columns})
    return output


def run() -> None:
    started=time.monotonic()
    oldread=OLD/'relations'/'readout.json'
    prior=json.loads(oldread.read_text())
    oldfaces,oldrings=index_prior(prior)
    newfaces,newrings,graph_bytes,graph_statuses=new_675()
    faces={**oldfaces,**newfaces};rings={**oldrings,**newrings}
    ensemble={}
    for q in range(12):
        for w in WIDTHS:
            for ci in range(4):
                for label,(pa,pb) in ENSEMBLES.items():
                    fa=[faces[q,w,pa,ci,fi] for fi in range(4)]
                    fb=[faces[q,w,pb,ci,fi] for fi in range(4)]
                    ensemble[q,w,ci,label]=combine_rings(rings[q,w,pa,ci],rings[q,w,pb,ci],fa,fb)
    if len(ensemble)!=192: raise ValueError('Expected 192 ensemble rows')
    pairs=[]
    for q in range(12):
        for w in WIDTHS:
            for ci in range(4):
                pairs.append(pair('same_image_ensemble_shift',q,w,w,ci,ci,'A','B',ensemble,rings))
            for ca,cb in ((0,2),(1,3)):
                for la,lb in itertools.product(('A','B'),repeat=2):
                    pairs.append(pair('same_month_between_place',q,w,w,ca,cb,la,lb,ensemble,rings))
            for ca,cb in ((0,1),(2,3)):
                for la,lb in itertools.product(('A','B'),repeat=2):
                    pairs.append(pair('same_place_across_visit',q,w,w,ca,cb,la,lb,ensemble,rings))
        for ci in range(4):
            for label in ('A','B'):
                pairs.append(pair('same_image_resolution',q,1024,512,ci,ci,label,label,ensemble,rings))
    counts=Counter(r['kind'] for r in pairs)
    if counts!={'same_image_ensemble_shift':96,'same_month_between_place':192,
                'same_place_across_visit':192,'same_image_resolution':96}:
        raise ValueError('Comparison universe differs')
    identities=[(r['kind'],r['quartet'],r['width_a'],r['width_b'],r['capture_a'],r['capture_b'],r['ensemble_a'],r['ensemble_b']) for r in pairs]
    if len(set(identities))!=len(pairs): raise ValueError('Duplicate pair identity')
    ratios=ratio_rows(pairs)
    repeat=[repeat_polarized(q,w,ensemble) for q in range(12) for w in WIDTHS]
    output={'schema':'step9_augmentation_relations_readout/1',
            'prior_readout_sha256':digest(oldread),
            'prior_specification_sha256':digest(OLD/'relations'/'specification.json'),
            'new_run_receipt_sha256':digest(NEW/'run'/'run_receipt.json'),
            'augmentation_specification_sha256':digest(OUT/'specification.json'),
            'source_sha256':digest(Path(__file__)),
            'new_graph_bytes_read':graph_bytes,'new_graph_status_counts':graph_statuses,
            'ensemble_rows':[{'quartet':q,'width':w,'capture':ci,'ensemble':lab,**r}
                             for (q,w,ci,lab),r in ensemble.items()],
            'comparison_rows':pairs,'matched_quartet_ratios':ratios,
            'polarized_repeat_rows':repeat,
            'equal_quartet_aggregates':aggregate_quartets(ratios),
            'equal_quartet_repeat_aggregates':aggregate_repeat(repeat),
            'coverage':{'eight_view_ring_complete':sum(r['status']=='complete_eight_view_ring' for r in ensemble.values()),
                        'eight_view_ring_total':len(ensemble),
                        'by_column':{c:sum(r['columns'][c] is not None for r in ensemble.values()) for c in COLUMNS},
                        'comparison_support_by_kind_and_column':{kind:{c:sum(r['squared_difference'][c] is not None for r in pairs if r['kind']==kind) for c in COLUMNS} for kind in counts}},
            'measured_elapsed_seconds':time.monotonic()-started,
            'scope':'development 48-capture panel, within-face Layer-12 relations only; no national inference'}
    save(OUT/'readout.json',output)


def self_test() -> None:
    cols={c:float(i+1) for i,c in enumerate(COLUMNS)}
    face={'status':'measured_public_graph','columns':cols,
          'denominators':{c:2 for c in COLUMNS},'categories':{}}
    a=old.ring_readout([face]*4)
    b=old.ring_readout([{**face,'columns':{c:3*v for c,v in cols.items()}}]*4)
    out=combine_rings(a,b,[face]*4,[{**face,'columns':{c:3*v for c,v in cols.items()}}]*4)
    for c,v in cols.items():
        assert out['columns'][c]==2*v
        assert out['support'][c]['directed_observations']==16
    triple={**face,'columns':{c:3*v for c,v in cols.items()}}
    missing={**triple,'columns':{**triple['columns'],COLUMNS[0]:None}}
    miss=combine_rings(a,b,[face]*4,[triple,triple,triple,missing])
    assert miss['columns'][COLUMNS[0]] is None and miss['support'][COLUMNS[0]]['observed_faces']==7
    assert miss['columns'][COLUMNS[1]] is not None
    # Squaring follows ensemble averaging, never an average of squared distances.
    es={};rings={}
    for ci in range(4):
        for lab,ps in ENSEMBLES.items():
            value=float(ci+1)+(2 if lab=='B' else 0)
            es[0,1024,ci,lab]={'status':'complete_eight_view_ring',
                               'columns':{c:value for c in COLUMNS}}
            for p in ps:rings[0,1024,p,ci]={'columns':{c:value for c in COLUMNS}}
    contrast=pair('same_image_ensemble_shift',0,1024,1024,0,0,'A','B',es,rings)
    assert contrast['squared_difference'][COLUMNS[0]]==4
    assert contrast['matched_baseline_squared_difference'][COLUMNS[0]]==4
    rep=repeat_polarized(0,1024,es)
    assert rep['columns'][COLUMNS[0]]['raw_inner_product']==4
    assert rep['columns'][COLUMNS[0]]['between_place_energy']==4
    assert abs(rep['columns'][COLUMNS[0]]['polarization_residual'])<1e-12


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument('--spec-only',action='store_true');parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    self_test()
    if args.self_test:return
    existing_spec()
    if not args.spec_only:run()


if __name__=='__main__':main()
