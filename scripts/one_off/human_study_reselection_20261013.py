#!/usr/bin/env python3
"""Bounded exploratory site nominations from existing, frozen national scores.

This does not fit a model or select the final study. It preserves an explicit
reference-bank search scope and uses all 2,112 coordinates for nominations.
"""
from pathlib import Path
import json, hashlib, time, resource
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/human_study_20261001/reselection_20261013'
ANALYSIS = Path('/home/jubooz/.cache/landscape-signatures/national-structure-20261013')
BANK = Path('/media/jubooz/DISK_4/visual_analogue_dispersion_20261013/prepared')
NAT = Path('/media/jubooz/DISK_4/study_panel_20261010/national')
META = Path('/media/jubooz/EXTERNAL_3/human_study_preparation_20261007/national_v1/captures')
LEADS = ['P0012', 'P0206', 'P0016', 'P0018', 'P0030', 'P0007', 'P0234']

def dump(path, x):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(x, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)

def main():
    start = time.monotonic()
    handoff = json.loads((ANALYSIS/'HUMAN_STUDY_HANDOFF.json').read_text())
    assert handoff['complete']
    assert hashlib.sha256((ANALYSIS/'CANDIDATE_INDEX.parquet').read_bytes()).hexdigest() == handoff['candidate_index_sha256']
    receipt = json.loads((ANALYSIS/'MEMBERSHIPS_COMPLETE.json').read_text())
    prepared_bytes=(BANK/'PREPARED.json').read_bytes()
    assert hashlib.sha256(prepared_bytes).hexdigest()==receipt['binding']['prepared_sha256']
    prepared=json.loads(prepared_bytes)
    profile_binding=prepared['artifacts']['profiles']
    assert profile_binding['sha256']==receipt['binding']['profiles_sha256']
    profile_stat=(BANK/'profiles.npy').stat()
    assert profile_stat.st_size==profile_binding['bytes'] and profile_stat.st_mtime_ns==profile_binding['mtime_ns']
    meta_path = Path(receipt['artifacts']['bank_metadata']['path'])
    assert hashlib.sha256(meta_path.read_bytes()).hexdigest() == receipt['artifacts']['bank_metadata']['sha256']
    meta = pd.read_parquet(receipt['artifacts']['bank_metadata']['path'])
    ids = meta.capture_id.to_numpy(np.int64)
    original = pd.read_parquet(BANK/'reference.parquet', columns=['capture_id','capture_e','capture_n'])
    assert np.array_equal(original.capture_id.to_numpy(), ids)
    assert np.array_equal(original[['capture_e','capture_n']].to_numpy(), meta[['capture_e','capture_n']].to_numpy())
    x = np.load(BANK/'profiles.npy', mmap_mode='r')
    assert x.shape == (len(meta), 2112)
    nid = np.load(NAT/'capture_id.npy', mmap_mode='r')
    row = np.full(9945391, -1, np.int32)
    row[nid] = np.arange(len(nid), dtype=np.int32)
    nr = row[ids]
    assert (nr >= 0).all() and np.array_equal(nid[nr], ids)
    env = np.asarray(np.load(NAT/'env10.npy', mmap_mode='r')[nr], np.float64)
    names = json.loads((NAT/'TABLE.json').read_text())['env_fields']
    border = np.load(NAT/'border.npz')['border_distance_m'][nr]
    # The Swiss-window rule is adopted; old source/season/support filters are not.
    eligible = (border >= 1024) & (meta.split.to_numpy() != 2)
    finite_fields = np.isfinite(env).sum(axis=1)
    envrank = np.full_like(env, np.nan)
    for j in range(env.shape[1]):
        ref = np.sort(env[eligible & np.isfinite(env[:, j]), j])
        ok = np.isfinite(env[:, j])
        envrank[ok, j] = (np.searchsorted(ref, env[ok, j], 'left') + np.searchsorted(ref, env[ok, j], 'right')) / (2*len(ref))
    picks, alternatives, summaries = [], [], []
    for pid in LEADS:
        record = json.loads((ANALYSIS/'candidates'/f'{int(pid[1:]):04d}.json').read_text())
        conditions = record['conditions']
        masks = [(x[:, c['axis']] >= c['threshold'] if c['pole'] == 'high' else x[:, c['axis']] <= c['threshold']) for c in conditions]
        joint = masks[0] & masks[1]
        rows_joint = np.flatnonzero(eligible & joint)
        assert len(rows_joint)
        center = np.asarray(x[rows_joint], np.float64).mean(0)
        envcenter = np.nanmedian(envrank[rows_joint], axis=0)
        role_masks = {'joint':joint, 'a_only':masks[0] & ~masks[1], 'b_only':~masks[0] & masks[1]}
        for role, mask in role_masks.items():
            rows = np.flatnonzero(eligible & mask)
            d = np.empty(len(rows))
            for a in range(0, len(rows), 2048):
                delta = np.asarray(x[rows[a:a+2048]], np.float64) - center
                d[a:a+2048] = np.einsum('ij,ij->i',delta,delta)
            ed = np.sqrt(np.nanmean((envrank[rows]-envcenter)**2,axis=1))
            # Equal rank components make this a transparent nomination heuristic,
            # not a claim that environmental and model distances are calibrated.
            mr = pd.Series(d).rank(method='average',pct=True).to_numpy()
            er = pd.Series(ed).rank(method='average',pct=True).to_numpy()
            score = (mr+er)/2
            # Missing metadata is a separate, retained stratum; it cannot gain
            # a favourable distance simply through fewer observed fields.
            order = np.lexsort((ids[rows], score, -finite_fields[rows]))
            used_blocks=set(); retained=[]
            for k in order:
                i=int(rows[k]); r=meta.iloc[i]
                block=(int(r.capture_e//10000),int(r.capture_n//10000))
                if block in used_blocks: continue
                used_blocks.add(block)
                item={'pattern_id':pid,'role':role,'capture_id':int(ids[i]),'bank_row':i,
                      'e':float(r.capture_e),'n':float(r.capture_n),'source':str(r.source_name),
                      'supported_views':int(r.n_supported_views),'support_fraction':float(r.support_fraction),
                      'bank_split':int(r.split),'group_id':int(r.group_id),
                      'full_profile_distance_to_joint_center':float(np.sqrt(d[k])),
                      'environment_rank_distance_to_joint_median':float(ed[k]),
                      'nomination_mean_rank':float(score[k]),'conditions':conditions,
                      'finite_environment_fields':int(finite_fields[i]),'screen_border_distance_m':float(border[i]),
                      'environment1024':{name:float(v) if np.isfinite(v) else None for name,v in zip(names,env[i])}}
                retained.append(item)
                if len(retained)==12: break
            picks.extend(retained[:3]);alternatives.extend(retained)
            summaries.append({'pattern_id':pid,'role':role,'eligible_bank_members':len(rows),'members_missing_environment_fields':int((finite_fields[rows]<10).sum()),'review_nominees':len(retained[:3]),'retained_alternatives':len(retained)})
            print(pid,role,len(rows),[(r['capture_id'],r['source']) for r in retained[:3]],flush=True)
    unique=sorted({r['capture_id'] for r in alternatives})
    frames=[]
    cols=['capture_id','municipality_name_2025','canton_2025','municipality_polygon_match_count','year','date_resolution']
    for block in sorted({i//50000 for i in unique}):
        wanted=[i for i in unique if i//50000==block]
        frames.append(pd.read_parquet(META/f'part-{block:05d}.parquet',columns=cols,filters=[('capture_id','in',wanted)]))
    canonical=pd.concat(frames).set_index('capture_id')
    for r in alternatives:
        q=canonical.loc[r['capture_id']]
        matched = int(q.municipality_polygon_match_count) if pd.notna(q.municipality_polygon_match_count) else 0
        r['municipality_polygon_match_count']=matched
        r['municipality']=str(q.municipality_name_2025) if matched==1 and pd.notna(q.municipality_name_2025) else None
        r['canton']=str(q.canton_2025) if matched==1 and pd.notna(q.canton_2025) else None
        r['year']=int(q.year) if pd.notna(q.year) else None
        r['date_resolution']=str(q.date_resolution)
    dump(OUT/'BANK_NOMINEES.json',{'schema':'human-study-bank-nominations-v1','complete':True,
        'candidate_index_sha256':handoff['candidate_index_sha256'],'search_population':'262144 reference captures; split2 excluded, approximate raster border-distance1024m screen. Finalists require exact boundary check.',
        'potential_national_supported_captures':len(nid),'eligible_bank_rows':int(eligible.sum()),
        'nomination_rule':'Rank complete environmental records first, then equal mean of within-role ranks of full2112-profile distance to joint center and 10-field environmental-rank distance to joint median; at most one nominee per10km block; twelve alternatives and first three photograph nominations per role. These are exploratory review budgets, not scientific boundaries; no actual site-pair matching is claimed.',
        'environment_screen_scope':'Existing ten-field1024m cache, not the full2094-field inventory; three-radius metadata to be examined for finalists.',
        'lead_scope':'Seven declared analytical/contextual leads, not exhaustive study of3461 patterns',
        'producer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'profile_binding':profile_binding,
        'role_counts':summaries,'photograph_nominees':picks,'alternatives':alternatives,
        'seconds':time.monotonic()-start,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        'model_fits':0,'gpu_used':False,'new_source_image_decoding':False})

if __name__=='__main__':
    with threadpool_limits(4): main()
