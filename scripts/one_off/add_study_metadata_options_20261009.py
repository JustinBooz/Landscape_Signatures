#!/usr/bin/env python3
"""Explicit comparison-led alternatives, with full-population quantile thresholds.

These nominate review images, never impose a final quota or quality label. The
1024m contrast menu is an exploratory option; all three radii remain on each card.
"""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts/one_off'))
from build_study_model_options_20261009 import load,dump,sha

def main():
    c,r,out,s=load();base=pd.read_parquet(out/'coverage_options.parquet');full=pd.read_parquet(out/'all_capture_coverage.parquet');n=int(full.capture_id.max())+1
    group=np.full(n,-1,np.int8);distance=np.full(n,np.nan,np.float32);group[full.capture_id]=full.coverage_group;distance[full.capture_id]=full.distance_to_prototype
    cols=['building_union_cover_fraction_estimate','building_known_period_record_area_share_estimate','building_period_8011_record_area_share_estimate','building_period_8012_record_area_share_estimate','building_full_record_area_mean_m2_centre_allocation','landuse_AS72_entropy','ndvi_mean','forest_cover_fraction_estimate','water_cover_fraction_estimate','road_source_group_union_length_m_per_ha_estimate','terrain_elevation_mean_m','population_BBTOT_reported_density_per_ha_cell_centre_estimate']
    v={k:np.full(n,np.nan) for k in cols};xy=np.full((n,2),np.nan);support_writer=None;canonical_count=0;model_supported_count=0
    for p in sorted((out/'metadata_r1024').glob('part-*.parquet')):
        t=pq.read_table(p,columns=['capture_id','capture_e','capture_n']+cols);ids=t['capture_id'].to_numpy();use=ids<n
        supported_here=np.zeros(len(ids),bool);supported_here[use]=group[ids[use]]>=0
        ledger=pa.table(dict(capture_id=ids,capture_e=t['capture_e'],capture_n=t['capture_n'],frozen_model_supported=supported_here))
        if support_writer is None:support_writer=pq.ParquetWriter(out/'candidate_model_support.parquet',ledger.schema,compression='zstd')
        support_writer.write_table(ledger);canonical_count+=len(ids);model_supported_count+=int(supported_here.sum());ids=ids[use]
        xy[ids]=np.column_stack([t[k].to_numpy()[use] for k in ['capture_e','capture_n']])
        for k in cols:v[k][ids]=t[k].to_numpy()[use]
    support_writer.close();assert model_supported_count==s['captures'];dump(out/'candidate_model_support_receipt.json',dict(all_canonical_captures=canonical_count,supported_captures=model_supported_count,unscored_captures=canonical_count-model_supported_count,unscored_policy='Retained in the candidate ledger; no invented model coordinates or silent imputation.'))
    supported=group>=0;b=v[cols[0]];built_q75=float(np.quantile(b[supported&np.isfinite(b)],.75))
    known=v[cols[1]];old=np.divide(v[cols[2]]+v[cols[3]],known,out=np.full(n,np.nan),where=known>0)
    variables=[('Building cover',b,supported),('Pre-1946 share of dated building area, within higher building cover',old,supported&(b>=built_q75)),('Mean footprint area, within higher building cover',v[cols[4]],supported&(b>=built_q75)),('Land-use diversity',v[cols[5]],supported),('NDVI',v[cols[6]],supported),('Forest cover',v[cols[7]],supported),('Water cover',v[cols[8]],supported),('Road length per hectare',v[cols[9]],supported),('Mean terrain elevation',v[cols[10]],supported),('Reported residents per hectare',v[cols[11]],supported)]
    choices=[];thresholds=[]
    for name,value,condition in variables:
        condition=condition&np.isfinite(value);lo,hi=np.quantile(value[condition],[.25,.75]);thresholds.append(dict(measurement=name,lower_quartile=float(lo),upper_quartile=float(hi),reference_captures=int(condition.sum()),upper_tail_strict_when_quartiles_tie=bool(lo==hi)))
        for tail,cut in [('lower quartile',value<=lo),('above tied upper-quartile threshold' if lo==hi else 'upper quartile',value>hi if lo==hi else value>=hi)]:
            for g in range(12):
                eligible=np.flatnonzero(condition&cut&(group==g))
                if not len(eligible):continue
                i=int(eligible[np.lexsort((eligible,distance[eligible]))[0]])
                choices.append(dict(coverage_group=g+1,capture_id=i,distance_to_prototype=float(distance[i]),display_cell_rank=-1,option_number=1,reason=f'{name}: {tail} at 1024 m',capture_e=float(xy[i,0]),capture_n=float(xy[i,1]),comparison_value=float(value[i]),comparison_threshold=float(lo if tail.startswith('lower') else hi),comparison_eligible_captures=len(eligible)))
    extra=pd.DataFrame(choices);combined=pd.concat([base,extra],ignore_index=True,sort=False);combined.to_parquet(out/'review_options.parquet',index=False)
    dump(out/'metadata_option_receipt.json',dict(reference_population=s['captures'],metadata_radius_for_this_menu=1024,primary_radius_adopted=False,built_cover_upper_quartile=built_q75,thresholds=thresholds,additional_option_rows=len(extra),combined_unique_captures=int(combined.capture_id.nunique()),selection_rule='Within each of 12 visual browsing groups and each declared measurement quartile, the full-population capture nearest its visual prototype; no image/municipality/source inspection. Missing measurements excluded only from their own contrast. Higher building cover means upper national supported-capture quartile.',no_placelessness_or_modernism_label=True,final_design_quota=False,code_sha256=sha(__file__)))
    print('Combined unique review captures',combined.capture_id.nunique(),flush=True)

if __name__=='__main__':main()
