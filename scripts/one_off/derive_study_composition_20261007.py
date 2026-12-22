"""Physical-area densities and disclosure/location-aware composition intervals."""
from pathlib import Path
import argparse,json,math,time
import numpy as np,pyarrow as pa,pyarrow.parquet as pq
from assemble_study_population_20261007 import DEFAULT_OUT,digest,dump,guard
from derive_environment_neighborhoods_20261007 import POP_COLUMNS

def share_bounds(nlo,nhi,dlo,dhi):
    lo=np.divide(nlo,dhi,out=np.full_like(nlo,np.nan,dtype=float),where=dhi>0)
    hi=np.divide(nhi,dlo,out=np.where(dhi>0,1.,np.nan),where=dlo>0)
    return np.clip(lo,0,1),np.clip(hi,0,1)

def derive(tables,radius):
    first=tables[0];columns={}
    for t in tables:
        for key in ['capture_id','capture_e','capture_n','radius_m']:
            if not first[key].equals(t[key]):raise ValueError('Input identity/coordinate/radius mismatch')
        columns.update({c:t[c].to_numpy() for c in t.column_names})
    area=math.pi*radius**2/10000;out={};v=columns
    def census(prefix,code):return [v[prefix+'_'+code+'_'+s].astype(float) for s in ['location_disclosure_lower','cell_centre_estimate','location_disclosure_upper']]
    for prefix,codes in [('population',POP_COLUMNS),('activity',['B08T','B08EMPT','B08EMPTS1','B08EMPTS2','B08EMPTS3'])]:
        for code in codes:
            low,centre,high=census(prefix,code)
            if code in ['BBTOT','HPTOT','B08T','B08EMPT']:
                for suffix,a in [('lower',low),('cell_centre_estimate',centre),('upper',high)]:out[f'{prefix}_{code}_reported_density_per_ha_{suffix}']=a/area
            denominator='HPTOT' if code.startswith('HP') else 'BBTOT' if prefix=='population' else 'B08EMPT'
            if code==denominator or code=='B08T':continue
            dlo,dmid,dhi=census(prefix,denominator);lo,hi=share_bounds(low,high,dlo,dhi)
            out[f'{prefix}_{code}_share_location_disclosure_lower']=lo;out[f'{prefix}_{code}_share_location_disclosure_upper']=hi
            # No point share from disclosure-coded counts is promoted to an identified proportion.
    for suffix in ['lower','centre_allocation','upper']:out['building_centroid_record_density_per_ha_'+suffix]=v['building_record_count_'+suffix]/area
    out['building_centre_allocated_area_iqr_bin_lower_m2']=np.maximum(0,v['building_area_q75_bin_lower_m2']-v['building_area_q25_bin_upper_m2'])
    out['building_centre_allocated_area_iqr_bin_upper_m2']=v['building_area_q75_bin_upper_m2']-v['building_area_q25_bin_lower_m2']
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=DEFAULT_OUT);ap.add_argument('--radii',type=float,nargs='+',required=True);a=ap.parse_args();root=a.out;out=root/'neighborhood_composition';out.mkdir(exist_ok=True);names=['population','demography','activity','buildings'];contract=dict(implementation_sha256=digest(__file__),source_receipts={n:digest(root/('neighborhood_'+n)/'DONE.json') for n in names},radii=a.radii)
    if (out/'INPUTS.json').exists() and json.loads((out/'INPUTS.json').read_text())!=contract:raise ValueError('Changed input')
    dump(out/'INPUTS.json',contract)
    if (out/'DONE.json').exists():return
    start=time.time();totals={}
    for r in a.radii:
        target_dir=out/f'r{r:g}';target_dir.mkdir(exist_ok=True);total=0
        for source in sorted((root/'neighborhood_population'/f'r{r:g}').glob('*.parquet')):
            target=target_dir/source.name
            if target.exists() and target.with_suffix('.json').exists():total+=pq.ParquetFile(target).metadata.num_rows;continue
            guard(out);tables=[pq.read_table(root/('neighborhood_'+n)/f'r{r:g}'/source.name) for n in names];values=derive(tables,r);t=tables[0];result=pa.table(dict(**{k:t[k] for k in ['capture_id','capture_e','capture_n','radius_m']},**values));tmp=target.with_suffix('.tmp');pq.write_table(result,tmp,compression='zstd');tmp.replace(target);dump(target.with_suffix('.json'),dict(rows=len(t),sha256=digest(target)));total+=len(t)
        totals[str(r)]=total;print(json.dumps(dict(radius=r,rows=total,seconds=time.time()-start)),flush=True)
    dump(out/'DONE.json',dict(rows_per_radius=totals,radii=a.radii,complete_population=True,seconds=time.time()-start,inputs_sha256=digest(out/'INPUTS.json'),scope='Reported-source densities per full-circle hectare; source incompleteness is not enclosed. Population/age/sex/residence shares use BBTOT, household shares HPTOT, sector shares B08EMPT. Ratios conditional on nonzero true denominator; no point ratio of disclosure codes. Building counts/grain are centroid/centre-allocation measures; IQR bin endpoints do not enclose spatial membership uncertainty.'))
if __name__=='__main__':main()
