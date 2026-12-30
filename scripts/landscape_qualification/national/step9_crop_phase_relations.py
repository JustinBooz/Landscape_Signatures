"""Prespecified CPU readout of Step 9 saved layer-12 public part graphs.

No teacher, image, model, GPU, or layer-18 graph is accessed here. Every
comparison is on complete four-face rings and remains conditional on support.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_crop_phase_20261230')
OUT = BASE / 'relations'
PHASES = (0, 22.5, 45)
WIDTHS = (1024, 512)
FACE_YAWS = (0, 90, 180, 270)
DEPTH = {'a_nearer': 1, 'b_nearer': -1, 'indeterminate': 0}
OCC = {'a_occludes_b': 1, 'b_occludes_a': -1, 'none': 0, 'undetermined': 0}
COLUMNS = (
    'angular_separation_rad', 'source_elevation_rad', 'target_elevation_rad',
    'cos_delta_azimuth', 'sin_delta_azimuth', 'attention',
    'attention_x_angular_separation', 'attention_x_source_elevation',
    'attention_x_target_elevation', 'attention_x_cos_delta_azimuth',
    'attention_x_sin_delta_azimuth', 'touch_fraction',
    'attention_x_touch', 'depth_order_x_sin_delta_azimuth',
    'occlusion_order_x_sin_delta_azimuth',
)
DEPTH_COL = COLUMNS[-2]
OCC_COL = COLUMNS[-1]


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def specification() -> dict:
    return {
        'schema': 'step9_crop_phase_relations_specification/1',
        'status': 'fixed_before_new_graph_outcomes',
        'input': 'unchanged graph_from_saved_measurements public graph; deepest p3.0..p3.7 and part_relations only',
        'graph_layer': 12,
        'layer18': 'raw measurements retained by producer; no public graph readout here',
        'geometry': 'mean native 33x33 cell-center of each p3 part; pixel-center symmetric 90-degree renderer rays, +image-right Y and +top Z; face yaw plus phase; no historical half-pixel offset or sign',
        'direction': 'each measured undirected relation contributes both directions; target azimuth minus source azimuth wrapped to [-pi,pi]',
        'angular_separation': 'great-circle angle between part-centroid rays in radians',
        'columns': list(COLUMNS),
        'support': 'per-face mean of directed observations for each column; depth and occlusion columns use observed labels only, with indeterminate/none/undetermined as explicit neutral categories; null means unavailable and is never zero-imputed',
        'ring': 'one equal-weight mean of four face means per column only if all four face column means exist',
        'comparison': 'separate raw scalar squared difference per column, never a combined score; both rings must be complete; no cross-face relation is inferred',
        'matched_ratios': 'physical phase: for each quartet, width, and phase pair, ratio of sum of four same-image squared differences to sum of 18 same-month between-place reference squared differences (both roles, all nine phase combinations) at that width. Resolution: for each quartet and fixed phase, sum of four high-versus-low squared differences against separate high and low 18-row same-month reference sums (all nine cross-phase combinations). Each column requires 4/4 and 18/18 support and positive denominator.',
        'algebraic_degeneracy': 'unweighted bidirectional mean sin_delta_azimuth is exactly zero; source_elevation_rad and target_elevation_rad are equal under symmetric bidirectional averaging. Keep raw columns; suppress the sine ratio as undefined and the target-elevation ratio as an exact duplicate. Source-elevation remains available.',
        'pairs': {'physical_phase': list(itertools.combinations(PHASES, 2)),
                  'resolution': '1024 versus 512 at each fixed phase',
                  'same_month_between_place': 'iA-jA and iB-jB, all nine ordered phase combinations per width'},
        'interpretation_limit': 'within-face support-conditional layer-12 phase sensitivity only; no full sphere, face-edge, gravity truth, or landscape meaning claim',
    }


def _part_direction(part: dict, yaw: float) -> tuple[float, float, tuple[float, float, float]]:
    cells = part['cells']
    if not cells:
        raise ValueError('Absent part has no ray')
    if any(not isinstance(c, int) or c < 0 or c >= 1089 for c in cells):
        raise ValueError('Part cell outside native 33 grid')
    col = sum(c % 33 for c in cells) / len(cells)
    row = sum(c // 33 for c in cells) / len(cells)
    u = 2 * (col + .5) / 33 - 1
    v = 1 - 2 * (row + .5) / 33
    length = math.sqrt(1 + u*u + v*v)
    x, y, z = 1/length, u/length, v/length
    a = math.radians(yaw)
    xx, yy = math.cos(a)*x-math.sin(a)*y, math.sin(a)*x+math.cos(a)*y
    return math.atan2(yy, xx), math.atan2(z, math.hypot(xx, yy)), (xx, yy, z)


def _mean(vals: list[float]) -> float | None:
    return sum(vals)/len(vals) if vals else None


def face_readout(public: dict, yaw: float) -> dict:
    if public.get('graph_status') != 'measured_public_graph' or not isinstance(public.get('graph'), dict):
        return {'status': 'graph_unavailable', 'columns': {c: None for c in COLUMNS},
                'reason': public.get('graph_status')}
    graph = public['graph']
    if graph.get('grid', {}).get('n') != 33:
        raise ValueError('Unexpected graph grid')
    parts = {p['id']: p for p in graph['parts'] if p.get('level') == 3}
    expected = {f'p3.{i}' for i in range(8)}
    if set(parts) != expected:
        raise ValueError('Deepest eight parts absent')
    rays = {pid: _part_direction(p, yaw) for pid, p in parts.items() if p['cells']}
    relations = graph['part_relations']['items']
    if len(relations) != 28 or {frozenset((r['a'], r['b'])) for r in relations} != {
        frozenset(pair) for pair in itertools.combinations(sorted(expected), 2)}:
        raise ValueError('Unexpected deepest part relation universe')
    values = defaultdict(list)
    cats = {'depth': Counter(), 'occlusion': Counter(), 'touch': Counter()}
    for r in relations:
        a, b = r['a'], r['b']
        if r['relative_depth'] is not None and r['relative_depth'] not in DEPTH:
            raise ValueError('Unexpected depth label')
        if r['occlusion'] is not None and r['occlusion'] not in OCC:
            raise ValueError('Unexpected occlusion label')
        if not r['both_present'] or a not in rays or b not in rays:
            cats['depth']['unknown'] += 2; cats['occlusion']['unknown'] += 2
            cats['touch']['unknown'] += 2
            continue
        cats['depth'][r['relative_depth'] or 'unknown'] += 2
        cats['occlusion'][r['occlusion'] or 'unknown'] += 2
        cats['touch'][str(r['touch']).lower() if r['touch'] is not None else 'unknown'] += 2
        for src, dst, sign, attention in ((a,b,1,r['attention_a_to_b']),
                                          (b,a,-1,r['attention_b_to_a'])):
            az_s, el_s, vec_s = rays[src]
            az_t, el_t, vec_t = rays[dst]
            delta = math.atan2(math.sin(az_t-az_s), math.cos(az_t-az_s))
            cosine, sine = math.cos(delta), math.sin(delta)
            geom = math.acos(max(-1.0,min(1.0,sum(x*y for x,y in zip(vec_s,vec_t)))))
            base = {'angular_separation_rad':geom, 'source_elevation_rad':el_s,
                    'target_elevation_rad':el_t, 'cos_delta_azimuth':cosine,
                    'sin_delta_azimuth':sine}
            for col, val in base.items(): values[col].append(val)
            if attention is not None and math.isfinite(float(attention)):
                att = float(attention)
                values['attention'].append(att)
                for col, val in base.items():
                    suffix = col.replace('_rad','')
                    values['attention_x_'+suffix].append(att*val)
                if r['touch'] is not None:
                    values['attention_x_touch'].append(att*float(r['touch']))
            if r['touch'] is not None: values['touch_fraction'].append(float(r['touch']))
            if r['relative_depth'] is not None:
                values[DEPTH_COL].append(DEPTH[r['relative_depth']]*sign*sine)
            if r['occlusion'] is not None:
                values[OCC_COL].append(OCC[r['occlusion']]*sign*sine)
    return {'status': 'measured_public_graph', 'columns': {c:_mean(values[c]) for c in COLUMNS},
            'denominators': {c:len(values[c]) for c in COLUMNS},
            'categories': {k:dict(v) for k,v in cats.items()},
            'relations_total': len(relations), 'directed_possible': 56}


def ring_readout(faces: list[dict]) -> dict:
    if len(faces) != 4 or any(f['status'] != 'measured_public_graph' for f in faces):
        return {'status':'incomplete_four_view_ring', 'columns':{c:None for c in COLUMNS}}
    cols = {c:_mean([f['columns'][c] for f in faces]) if all(f['columns'][c] is not None for f in faces)
            else None for c in COLUMNS}
    return {'status':'complete_four_view_ring', 'columns':cols}


def comparison(kind: str, qi: int, width_a: int, width_b: int, phase_a: float,
               phase_b: float, ci_a: int, ci_b: int, rings: dict) -> dict:
    a = rings.get((qi,width_a,phase_a,ci_a))
    b = rings.get((qi,width_b,phase_b,ci_b))
    complete = bool(a and b and a['status']=='complete_four_view_ring' and b['status']=='complete_four_view_ring')
    columns = {c:(a['columns'][c]-b['columns'][c])**2 if complete and
               a['columns'][c] is not None and b['columns'][c] is not None else None for c in COLUMNS}
    return {'kind':kind, 'quartet':qi, 'width_a':width_a, 'width_b':width_b,
            'phase_a':phase_a, 'phase_b':phase_b, 'capture_a':ci_a, 'capture_b':ci_b,
            'complete_population_row':complete, 'squared_differences':columns,
            'missing_reason':None if complete else 'one_or_both_four_view_rings_incomplete'}


def correct_ratio_rows(ratios: list[dict]) -> None:
    """Use comparable 4-pair and 18-pair means, preserving support gates."""
    for row in ratios:
        for c in COLUMNS:
            col=row['columns'][c]
            col.pop('ratio_of_sums', None)
            ps,rs=col['physical_sum'],col['reference_sum']
            pm=ps/4 if col['physical_observed']==4 and ps is not None else None
            rm=rs/18 if col['reference_observed']==18 and rs is not None else None
            col['physical_mean']=pm
            col['reference_mean']=rm
            enabled=c not in ('sin_delta_azimuth','target_elevation_rad')
            col['ratio_of_means']=pm/rm if enabled and pm is not None and rm is not None and rm>0 else None
            col['ratio_status']=('algebraically_zero' if c=='sin_delta_azimuth' else
                'exact_duplicate_of_source_elevation' if c=='target_elevation_rad' else
                'complete_positive_denominator' if col['ratio_of_means'] is not None else
                'missing_support_or_zero_reference')


def equal_quartet_aggregates(ratios: list[dict]) -> list[dict]:
    groups=defaultdict(list)
    for row in ratios:
        key=(row['kind'],row['width'],row['phase_a'],row['phase_b'])
        groups[key].append(row)
    if len(groups)!=12 or any(len(group)!=12 for group in groups.values()):
        raise ValueError('Expected 12 conditions with 12 quartets each')
    output=[]
    for (kind,width,pa,pb),group in sorted(groups.items()):
        columns={}
        for c in COLUMNS:
            eligible=[r['columns'][c] for r in group
                      if r['columns'][c]['ratio_of_means'] is not None]
            pm=_mean([v['physical_mean'] for v in eligible])
            rm=_mean([v['reference_mean'] for v in eligible])
            columns[c]={'complete_quartets':len(eligible),
                        'equal_quartet_physical_mean':pm,
                        'equal_quartet_reference_mean':rm,
                        'ratio_of_equal_quartet_means':pm/rm if pm is not None and rm is not None and rm>0 else None}
        output.append({'kind':kind,'width':width,'phase_a':pa,'phase_b':pb,
                       'quartets_total':12,'columns':columns})
    return output


def amend_existing() -> None:
    path=OUT/'readout.json'
    if not path.exists(): raise RuntimeError('Saved readout absent')
    old_hash=sha(path)
    readout=json.loads(path.read_text())
    if readout.get('arithmetic_amendment'):
        raise RuntimeError('Readout already amended')
    if len(readout.get('comparison_rows',[]))!=864 or len(readout.get('matched_quartet_ratios',[]))!=144:
        raise ValueError('Saved comparison universe differs')
    # Verify every old sum against the saved raw comparison rows, without graph IO.
    rows=readout['comparison_rows']
    for ratio in readout['matched_quartet_ratios']:
        qi,w,pa,pb=ratio['quartet'],ratio['width'],ratio['phase_a'],ratio['phase_b']
        kind=ratio['kind']
        physical=[r for r in rows if r['quartet']==qi and
                  ((kind=='physical_phase' and r['kind']=='same_image_physical_phase'
                    and r['width_a']==w and r['phase_a']==pa and r['phase_b']==pb) or
                   (kind=='resolution_vs_reference' and r['kind']=='same_image_resolution'
                    and r['phase_a']==pa))]
        reference=[r for r in rows if r['quartet']==qi and
                   r['kind']=='same_month_between_place_cross_phase' and r['width_a']==w]
        if len(physical)!=4 or len(reference)!=18: raise ValueError('Saved matched rows differ')
        for c in COLUMNS:
            col=ratio['columns'][c]
            pv=[r['squared_differences'][c] for r in physical]
            rv=[r['squared_differences'][c] for r in reference]
            if col['physical_observed']!=sum(v is not None for v in pv) or col['reference_observed']!=sum(v is not None for v in rv):
                raise ValueError('Saved matched support differs')
            if col['physical_sum'] is not None and not math.isclose(col['physical_sum'],sum(pv),rel_tol=1e-12,abs_tol=1e-12):
                raise ValueError('Saved physical sum differs')
            if col['reference_sum'] is not None and not math.isclose(col['reference_sum'],sum(rv),rel_tol=1e-12,abs_tol=1e-12):
                raise ValueError('Saved reference sum differs')
    correct_ratio_rows(readout['matched_quartet_ratios'])
    readout['equal_quartet_condition_aggregates']=equal_quartet_aggregates(readout['matched_quartet_ratios'])
    readout['arithmetic_amendment']={'kind':'pre_publication_normalization_correction',
                                    'original_readout_sha256':old_hash,
                                    'correction':'ratio_of_sums was (four-pair sum)/(eighteen-pair sum); replaced by (four-pair mean)/(eighteen-pair mean); graph and raw comparison rows unchanged',
                                    'source':'saved comparison_rows only; no graph reread'}
    write_json(OUT/'arithmetic_amendment.json',{
        'schema':'step9_crop_phase_relations_arithmetic_amendment/1',
        'original_readout_sha256':old_hash,
        'original_specification_sha256':sha(OUT/'specification.json'),
        'original_ratio_status':'invalid normalization by unequal pair counts; superseded',
        'corrected_ratio':'physical_sum/4 divided by reference_sum/18',
        'scope':'same prespecified populations and columns; no graph, image, or model reread',
        'original_graph_bytes_read':readout['graph_bytes_read']})
    write_json(path,readout)


def run() -> None:
    protocol_path, role_path = BASE/'protocol.json', BASE/'role_binding.json'
    protocol, roles = json.loads(protocol_path.read_text()), json.loads(role_path.read_text())
    if protocol['conditions']['phase_degrees'] != list(PHASES) or len(roles['quartets']) != 12:
        raise ValueError('Registered protocol/role universe differs')
    if not (BASE/'run'/'run_receipt.json').exists():
        raise RuntimeError('Extraction has not completed; do not read new graphs yet')
    receipt = json.loads((BASE/'run'/'run_receipt.json').read_text())
    if receipt.get('status') != 'complete': raise RuntimeError('Extraction receipt not complete')
    rings, face_rows = {}, []
    graph_bytes = 0
    for qi in range(12):
        for width in WIDTHS:
            for phase in PHASES:
                sid = f'q{qi:02d}_w{width}_p{int(round(phase*10)):03d}'
                for ci in range(4):
                    root = BASE/'run'/'sets'/sid/f'c{ci}'
                    ring_path = root/'ring.json'
                    ring_meta = json.loads(ring_path.read_text()) if ring_path.exists() else None
                    faces = []
                    for fi, offset in enumerate(FACE_YAWS):
                        path = root/f'f{fi}'/'graph.json'
                        if path.exists():
                            size=path.stat().st_size; graph_bytes+=size
                            if graph_bytes > 400*1024*1024:
                                raise RuntimeError('400 MiB declared graph read allowance exceeded')
                            face=face_readout(json.loads(path.read_text()),phase+offset)
                        else:
                            face={'status':'graph_file_missing','columns':{c:None for c in COLUMNS}}
                        faces.append(face)
                        face_rows.append({'quartet':qi,'width':width,'phase':phase,'capture':ci,
                                          'face':fi,'face_yaw':phase+offset,**face})
                    rings[(qi,width,phase,ci)] = ring_readout(faces)
                    if ring_meta and ring_meta['status']=='complete_four_view_ring' and rings[(qi,width,phase,ci)]['status']!='complete_four_view_ring':
                        raise ValueError('Producer ring complete but graph readout incomplete')
    rows=[]
    for qi in range(12):
        for width in WIDTHS:
            for ci in range(4):
                for pa,pb in itertools.combinations(PHASES,2):
                    rows.append(comparison('same_image_physical_phase',qi,width,width,pa,pb,ci,ci,rings))
            for ca,cb in ((0,2),(1,3)):
                for pa,pb in itertools.product(PHASES,repeat=2):
                    rows.append(comparison('same_month_between_place_cross_phase',qi,width,width,pa,pb,ca,cb,rings))
        for phase in PHASES:
            for ci in range(4):
                rows.append(comparison('same_image_resolution',qi,1024,512,phase,phase,ci,ci,rings))
    identities=[(r['kind'],r['quartet'],r['width_a'],r['width_b'],r['phase_a'],r['phase_b'],
                 r['capture_a'],r['capture_b']) for r in rows]
    if len(rows)!=864 or len(set(identities))!=864:
        raise ValueError('Comparison row count or unique identity differs from prespecified 864')
    bykind=defaultdict(list)
    for row in rows: bykind[row['kind']].append(row)
    if {k:len(v) for k,v in bykind.items()}!={'same_image_physical_phase':288,
            'same_image_resolution':144,'same_month_between_place_cross_phase':432}:
        raise ValueError('Comparison kind counts differ')
    summary={kind:{'rows_total':len(group),
                   'complete_population_rows':sum(r['complete_population_row'] for r in group),
                   'columns':{c:{'observed_rows':len(vals:= [r['squared_differences'][c] for r in group if r['squared_differences'][c] is not None]),
                                 'mean_raw_squared_difference':_mean(vals)} for c in COLUMNS}}
             for kind,group in bykind.items()}
    ratios=[]
    def ratio_columns(physical: list[dict], reference: list[dict]) -> dict:
        if len(physical)!=4 or len(reference)!=18:
            raise ValueError('Matched physical/reference universe differs from 4/18')
        columns={}
        for c in COLUMNS:
            numer=[r['squared_differences'][c] for r in physical]
            denom=[r['squared_differences'][c] for r in reference]
            observed=(sum(x is not None for x in numer),sum(x is not None for x in denom))
            duplicate_or_zero = c in ('sin_delta_azimuth','target_elevation_rad')
            ratio=((sum(numer)/4)/(sum(denom)/18) if not duplicate_or_zero
                   and observed==(4,18) and sum(denom)>0 else None)
            columns[c]={'physical_observed':observed[0], 'reference_observed':observed[1],
                        'physical_sum':sum(x for x in numer if x is not None) if observed[0]==4 else None,
                        'reference_sum':sum(x for x in denom if x is not None) if observed[1]==18 else None,
                        'physical_mean':sum(numer)/4 if observed[0]==4 else None,
                        'reference_mean':sum(denom)/18 if observed[1]==18 else None,
                        'ratio_of_means':ratio,
                        'ratio_status':('algebraically_zero' if c=='sin_delta_azimuth' else
                          'exact_duplicate_of_source_elevation' if c=='target_elevation_rad' else
                          'complete_positive_denominator' if ratio is not None else
                          'missing_support_or_zero_reference')}
        return columns
    for qi in range(12):
        for width in WIDTHS:
            reference=[r for r in bykind['same_month_between_place_cross_phase']
                       if r['quartet']==qi and r['width_a']==width]
            for pa,pb in itertools.combinations(PHASES,2):
                physical=[r for r in bykind['same_image_physical_phase']
                          if r['quartet']==qi and r['width_a']==width and
                          r['phase_a']==pa and r['phase_b']==pb]
                ratios.append({'kind':'physical_phase','quartet':qi,'width':width,
                               'phase_a':pa,'phase_b':pb,'physical_pair_count':4,
                               'reference_pair_count':18,'columns':ratio_columns(physical,reference)})
        for phase in PHASES:
            physical=[r for r in bykind['same_image_resolution']
                      if r['quartet']==qi and r['phase_a']==phase]
            for width in WIDTHS:
                reference=[r for r in bykind['same_month_between_place_cross_phase']
                           if r['quartet']==qi and r['width_a']==width]
                ratios.append({'kind':'resolution_vs_reference','quartet':qi,
                               'width':width,'phase_a':phase,'phase_b':phase,
                               'physical_pair_count':4,'reference_pair_count':18,
                               'columns':ratio_columns(physical,reference)})
    if len(ratios)!=144 or len({(r['kind'],r['quartet'],r['width'],r['phase_a'],r['phase_b']) for r in ratios})!=144:
        raise ValueError('Matched ratio row count/identity differs')
    write_json(OUT/'readout.json',{'schema':'step9_crop_phase_relations_readout/1',
                'protocol_sha256':sha(protocol_path),'role_binding_sha256':sha(role_path),
                'producer_receipt_sha256':sha(BASE/'run'/'run_receipt.json'),
                'graph_bytes_read':graph_bytes,'graph_layer':12,
                'face_rows':face_rows,
                'ring_rows':[{'quartet':q,'width':w,'phase':p,'capture':ci,**r}
                             for (q,w,p,ci),r in rings.items()],
                'comparison_rows':rows,'matched_quartet_ratios':ratios,
                'equal_quartet_condition_aggregates':equal_quartet_aggregates(ratios),
                'summary':summary,
                'algebraic_degeneracy':{'identically_zero':'sin_delta_azimuth',
                                        'duplicate_pair':['source_elevation_rad','target_elevation_rad'],
                                        'ratio_suppressed_for':['sin_delta_azimuth','target_elevation_rad']},
                'scope':'support-conditional within-face spatial relations only; no full-sphere or landscape interpretation'})


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument('--spec-only',action='store_true'); parser.add_argument('--amend-existing',action='store_true'); args=parser.parse_args()
    spec_path=OUT/'specification.json'
    if spec_path.exists():
        if json.loads(spec_path.read_text()) != json.loads(json.dumps(specification())):
            raise ValueError('Frozen specification differs from source; no automatic rewrite')
    elif args.spec_only:
        write_json(spec_path, specification())
    else:
        raise RuntimeError('Pre-outcome specification absent; run --spec-only first')
    if args.amend_existing: amend_existing()
    elif not args.spec_only: run()


if __name__=='__main__': main()
