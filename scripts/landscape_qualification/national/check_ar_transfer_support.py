#!/usr/bin/env python3
"""Independent arithmetic review of the frozen support recurrence, no producer imports."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import time

E=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/ar_transfer_20261231')
OLD=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_decisive_expansion_20261230/cohort_v1/analysis.json')
ROOT=Path('/home/jubooz/landscape_signatures')
SOURCE=ROOT/'scripts/landscape_qualification/national/ar_transfer_support.py'
PROTOCOL=ROOT/'v2/ar_transfer_protocol_20261231.md'
FILES=(E/'analysis/descriptors.json',E/'support_recurrence.json',OLD,SOURCE,PROTOCOL)
LIMIT=80*1024**2
ARMS=('cross_provider','apple_repeat','google_repeat')
PAIRS=('AA','AB','BA','BB')


def close(a,b,label,diffs):
    if a is None or b is None:
        assert a is b, (label,a,b)
        return
    if isinstance(a,(float,int)) and isinstance(b,(float,int)):
        delta=abs(a-b)
        diffs['max_abs']=max(diffs['max_abs'],delta)
        diffs['comparisons']+=1
        assert math.isclose(a,b,rel_tol=2e-12,abs_tol=2e-14),(label,a,b,delta)
    else:
        assert a==b,(label,a,b)


def main():
    t0=time.monotonic()
    sizes={str(p):p.stat().st_size for p in FILES}
    if sum(sizes.values())>LIMIT//2:
        raise RuntimeError('One-pass named files exceed half of total 80MiB allowance')
    raw={p:p.read_bytes() for p in FILES}
    assert all(len(raw[p])==sizes[str(p)] for p in FILES)
    desc=json.loads(raw[FILES[0]])
    out=json.loads(raw[FILES[1]])
    cohort=json.loads(raw[OLD])
    assert desc['schema']=='ar_transfer_compact_descriptors/1'
    assert out['schema']=='ar_transfer_support_recurrence/1'
    assert cohort['status']=='frozen' and len(cohort['captures'])==354 and len(cohort['quartets'])==191
    assert len(desc['scalar_columns'])==708
    assert len(out['layout_support'])==708 and len(out['quartet_rows'])==11460
    assert len(out['quartet_layout_expectation'])==2865 and len(out['aggregate'])==45
    for p in (FILES[0],OLD,SOURCE,PROTOCOL):
        item=out['bindings'][str(p.resolve())]
        assert item['bytes']==sizes[str(p)] and item['sha256']==sha256(raw[p]).hexdigest()
    assert sizes[str(FILES[0])]<20*1024**2 and sizes[str(OLD)]<2*1024**2
    assert sizes[str(SOURCE)]<2*1024**2 and sizes[str(PROTOCOL)]<2*1024**2
    # Source self-test has five independently countable assertions/branches.
    source_text=raw[SOURCE].decode()
    self_test=source_text.split('def self_test():',1)[1].split('\ndef main(',1)[0]
    assert self_test.count('    assert ')==5 and "'checks': 5" in self_test
    caps={x['capture_key']:x for x in cohort['captures']}
    records={(x['capture_key'],x['layout']):x for x in desc['scalar_columns']}
    assert len(records)==708 and set(records)=={(k,l) for k in caps for l in ('A','B')}
    cols=tuple(sorted(desc['scalar_columns'][0]['support']))
    assert len(cols)==15
    layout_map={(x['capture_key'],x['layout']):x for x in out['layout_support']}
    assert set(layout_map)==set(records)
    support={}
    diff={'max_abs':0.,'comparisons':0}
    support_checks=0
    missing=0
    for ident,rec in records.items():
        shown=layout_map[ident]
        assert shown['provider']==caps[ident[0]]['provider'] and shown['area_id']==caps[ident[0]]['area_id']
        assert set(rec['support'])<=set(cols) and set(shown['columns'])==set(cols)
        for col in cols:
            item=rec['support'].get(col)
            displayed=shown['columns'][col]
            if item is None:
                expected={'fraction':None,'known':None,'unknown':None,'possible':448,
                          'known_faces':None,'status':'support_metadata_missing'}
                missing+=1
            else:
                k=item['directed_observations'];faces=item['known_faces']
                assert item['required_faces']==8 and isinstance(k,int) and 0<=k<=448
                assert isinstance(faces,int) and 0<=faces<=8
                expected={'fraction':k/448,'known':k,'unknown':448-k,'possible':448,
                          'known_faces':faces,'status':'complete_eight_face_value' if faces==8 else 'incomplete_eight_face_value'}
            assert set(displayed)==set(expected)
            for field in expected:close(expected[field],displayed[field],f'{ident}/{col}/{field}',diff)
            support[ident,col]=expected
            support_checks+=1
    qrows={(x['quartet_id'],x['column'],x['layout_pair']):x for x in out['quartet_rows']}
    qexpect={(x['quartet_id'],x['column']):x for x in out['quartet_layout_expectation']}
    assert len(qrows)==11460 and len(qexpect)==2865
    areas=defaultdict(list)
    arm_keys=defaultdict(set)
    area_qcount=defaultdict(int)
    primary=[q for q in cohort['quartets'] if 'primary' in q['strata']]
    assert len(primary)==191
    defined_pairs=defined_expect=0
    for q in primary:
        arm,area,qid=q['arm'],q['area_id'],q['quartet_id']
        assert arm in ARMS
        keys=[q[x] for x in ('ep','eq','lp','lq')]
        assert len(set(keys))==4 and set(keys)<=set(caps)
        arm_keys[arm].update(keys)
        area_qcount[arm,area]+=1
        for col in cols:
            effects=[]
            for pair in PAIRS:
                layouts=(pair[0],pair[0],pair[1],pair[1])
                fractions=[support[(keys[i],layouts[i]),col]['fraction'] for i in range(4)]
                r=qrows[qid,col,pair]
                assert (r['area_id'],r['arm'],r['status'])==(area,arm,'defined' if all(v is not None for v in fractions) else 'missing_support_metadata')
                assert len(r['support'])==4
                for i,s in enumerate(r['support']):
                    assert s['capture_key']==keys[i] and s['layout']==layouts[i]
                    for field,value in support[(keys[i],layouts[i]),col].items():
                        close(value,s[field],f'{qid}/{col}/{pair}/support/{i}/{field}',diff)
                if all(v is not None for v in fractions):
                    ep,eq,lp,lq=fractions
                    early=ep-eq;late=lp-lq
                    c=early*late;d=(early*early+late*late)/2
                    close(c,r['C'],f'{qid}/{col}/{pair}/C',diff)
                    close(d,r['D'],f'{qid}/{col}/{pair}/D',diff)
                    effects.append((c,d));defined_pairs+=1
                else:
                    assert 'C' not in r and 'D' not in r
            mixed=qexpect[qid,col]
            assert mixed['area_id']==area and mixed['arm']==arm
            if len(effects)==4:
                c=math.fsum(v[0] for v in effects)/4
                d=math.fsum(v[1] for v in effects)/4
                assert mixed['status']=='defined'
                close(c,mixed['C'],f'{qid}/{col}/expect/C',diff)
                close(d,mixed['D'],f'{qid}/{col}/expect/D',diff)
                areas[arm,col,area].append((c,d))
                defined_expect+=1
            else:
                assert mixed['status']=='incomplete_layout_pairings' and mixed['C'] is None and mixed['D'] is None
    area_rows={(x['arm'],x['column'],x['area_id']):x for x in out['area_rows']}
    assert len(area_rows)==len(out['area_rows'])
    area_ids={arm:{area for (a,area) in area_qcount if a==arm} for arm in ARMS}
    area_stats={}
    for arm in ARMS:
        for col in cols:
            for area in area_ids[arm]:
                r=area_rows[arm,col,area]
                entries=areas.get((arm,col,area),[])
                assert r['quartets_expected']==area_qcount[arm,area]
                assert r['quartets_available']==r['rows']==len(entries)
                if entries:
                    c=math.fsum(v[0] for v in entries)/len(entries)
                    d=math.fsum(v[1] for v in entries)/len(entries)
                    ratio=c/d if d>0 else None
                    status='defined' if d>0 else 'zero_constant_or_unresolved'
                else:
                    c=d=ratio=None;status='no_supported_rows'
                for field,val in (('C',c),('D',d),('C_over_D',ratio),('D_status',status)):
                    close(val,r[field],f'{arm}/{col}/{area}/{field}',diff)
                area_stats[arm,col,area]=(c,d,ratio)
    assert set(area_rows)==set(area_stats)
    aggregate={(x['arm'],x['column']):x for x in out['aggregate']}
    assert len(aggregate)==45
    for arm in ARMS:
        for col in cols:
            r=aggregate[arm,col]
            valid=[area_stats[arm,col,a] for a in area_ids[arm] if area_stats[arm,col,a][2] is not None]
            undefined=sorted(a for a in area_ids[arm] if area_stats[arm,col,a][2] is None)
            values=[support[(key,lay),col] for key in arm_keys[arm] for lay in ('A','B')]
            known=[v['known'] for v in values if v['known'] is not None]
            wanted={'areas_expected':len(area_ids[arm]),'areas_with_defined_D':len(valid),
                    'areas_undefined_D':undefined,'capture_layout_support_count':len(values),
                    'missing_support_metadata_count':len(values)-len(known),
                    'known_directed_total':sum(known),'unknown_directed_total':len(known)*448-sum(known),
                    'possible_directed_total':len(known)*448,
                    'support_fraction_min_max':None if not known else [min(known)/448,max(known)/448],
                    'constant_support_fraction':len(known)==len(values) and len(set(known))<=1,
                    'area_equal_C_over_D':None if not valid else math.fsum(v[2] for v in valid)/len(valid),
                    'area_equal_C':None if not valid else math.fsum(v[0] for v in valid)/len(valid),
                    'area_equal_D':None if not valid else math.fsum(v[1] for v in valid)/len(valid)}
            for field,val in wanted.items():
                if isinstance(val,list) and field=='support_fraction_min_max':
                    for i,x in enumerate(val):close(x,r[field][i],f'{arm}/{col}/{field}/{i}',diff)
                else:close(val,r[field],f'{arm}/{col}/{field}',diff)
    review={'schema':'ar_transfer_support_independent_review/1','status':'passed',
            'scope':'primary frozen quartets; all three arms and 15 support columns',
            'counts':{'captures':len(caps),'capture_layouts':len(layout_map),'support_cells':support_checks,
                      'primary_quartets':len(primary),'pair_rows':len(qrows),'defined_pair_rows':defined_pairs,
                      'expectation_rows':len(qexpect),'defined_expectation_rows':defined_expect,
                      'area_rows':len(area_rows),'aggregate_rows':len(aggregate),
                      'missing_capture_layout_support_cells':missing},
            'arithmetic':diff,'source_bytes_this_pass':sum(sizes.values()),
            'cumulative_including_prior_schema_inspection_bytes':2*sum(sizes.values())-sizes[str(SOURCE)]-sizes[str(PROTOCOL)],
            'read_budget_bytes':LIMIT,'named_source_sizes':sizes,
            'source_self_test_claim':'five source assertions counted; no source self-test used as empirical validation',
            'limits':'Descriptive support recurrence only; support fractions do not residualize relation values or establish causation, independence, or national prevalence.',
            'elapsed_seconds':time.monotonic()-t0,
            'support_result_sha256':sha256(raw[FILES[1]]).hexdigest()}
    assert review['cumulative_including_prior_schema_inspection_bytes']<LIMIT
    target=E/'independent/support_review.json'
    target.write_text(json.dumps(review,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'status':review['status'],'counts':review['counts'],
                      'max_abs':diff['max_abs'],'cumulative_read_bytes':review['cumulative_including_prior_schema_inspection_bytes']}))


if __name__=='__main__':main()
