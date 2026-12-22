"""Verified keyed metadata bundle and bounded numeric-column materialization."""
from pathlib import Path
import argparse,json,time
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from assemble_study_population_20261007 import DEFAULT_OUT,digest,dump,guard
NEIGHBORHOODS=['land','population','activity','buildings','rasters','geometry','demography','education','terrain','cultural','predictors','composition']
KEYS={'capture_id','capture_e','capture_n','radius_m'}

def source_sets(root,radius):
 yield 'captures',root/'captures',sorted((root/'captures').glob('part*.parquet')),False
 for group in ['point_context','reference_context_v2']:
  p=root/group
  if not (p/'DONE.json').exists():raise ValueError('Incomplete '+str(p))
  parent=json.loads((p/'DONE.json').read_text());expected=set(parent.get('layers',parent.get('schemes',[])));observed={d.name for d in p.iterdir() if d.is_dir()}
  if not expected or expected!=observed:raise ValueError('Declared source layers differ from available directories: '+group)
  for directory in sorted(p.iterdir()):
   if directory.is_dir():yield group+'/'+directory.name,directory,sorted(directory.glob('part*.parquet')),False
 for name in NEIGHBORHOODS:
  directory=root/('neighborhood_'+name);files=sorted((directory/f'r{radius:g}').glob('*.parquet'))
  yield 'neighborhood_'+name,directory,files,True

def identity_check(table,seen,coordinates):
 ids=table['capture_id'].to_numpy()
 if not np.issubdtype(ids.dtype,np.integer) or (ids<0).any() or (ids>=len(seen)).any() or len(np.unique(ids))!=len(ids) or seen[ids].any():raise ValueError('Duplicate or invalid capture identity')
 seen[ids]=True
 for j,c in enumerate(['capture_e','capture_n']):
  if c in table.column_names and not np.array_equal(table[c].to_numpy(),coordinates[ids,j]):raise ValueError('Coordinate mismatch')
 return ids

def bounds_checks(table):
 names=set(table.column_names);checked=0
 for name in names:
  if '_lower' not in name:continue
  base,tail=name.rsplit('_lower',1);upper=base+'_upper'+tail
  if upper not in names:continue
  lo=table[name].to_numpy();hi=table[upper].to_numpy()
  if not np.issubdtype(lo.dtype,np.number):continue
  good=~np.isnan(lo)&~np.isnan(hi);finite=np.isfinite(lo)&np.isfinite(hi);tolerance=1e-7*np.maximum(1,np.maximum(np.where(finite,np.abs(lo),0),np.where(finite,np.abs(hi),0)))
  if np.any(good&(lo>hi)&((~finite)|(lo-hi>tolerance))):raise ValueError('Inverted measurement enclosure: '+name)
  checked+=1
 return checked

def geometry_partition_check(table):
 # Categories partition source records even where their footprints overlap.
 suffix='_area_m2_estimate';parts=['building_record_'+s+suffix for s in ['unmatched','ambiguous','period_unknown_unique']]+['building_record_period_'+str(p)+suffix for p in range(8011,8024)]
 total=table['building_record_all'+suffix].to_numpy();partition=sum((table[c].to_numpy() for c in parts),start=np.zeros(len(table)))
 if not np.allclose(total,partition,atol=1e-6,rtol=0):raise ValueError('Building source-record area categories fail to partition the total')
 if np.any(table['building_union'+suffix].to_numpy()>total+1e-6):raise ValueError('Union area exceeds summed record area')

def validate(root,radii,out):
 out.mkdir(parents=True,exist_ok=True);guard(out);start=time.time();base=json.loads((root/'captures/DONE.json').read_text());n=base['rows'];coordinates=np.empty((n,2));seen=np.zeros(n,bool)
 for path in sorted((root/'captures').glob('part*.parquet')):
  t=pq.read_table(path,columns=['capture_id','capture_e','capture_n']);ids=t['capture_id'].to_numpy()
  if len(np.unique(ids))!=len(ids) or seen[ids].any():raise ValueError('Duplicate canonical identity')
  seen[ids]=True;coordinates[ids]=np.column_stack([t[c].to_numpy() for c in ['capture_e','capture_n']])
 if not seen.all() or not np.isfinite(coordinates).all():raise ValueError('Incomplete canonical frame')
 registry={};reports=[];done_common=set()
 for radius in radii:
  for name,directory,files,is_neighborhood in source_sets(root,radius):
   if not (directory/'DONE.json').exists() or not files:raise ValueError('Incomplete source '+name)
   if not is_neighborhood and name in done_common:continue
   guard(out);seen[:]=False;columns={};summaries={};bound_pairs=0;receipts=[]
   for file in files:
    file_digest=digest(file);checkpoint=file.with_suffix('.json')
    if checkpoint.exists():expected_digest=json.loads(checkpoint.read_text())['sha256']
    else:
     tile_receipt=directory/(file.stem+'.json')
     if not tile_receipt.exists():raise ValueError('Missing output checkpoint: '+str(file))
     expected_digest={r['path']:r['sha256'] for r in json.loads(tile_receipt.read_text())['outputs']}.get(str(file))
    if file_digest!=expected_digest:raise ValueError('Stage output changed before verification: '+str(file))
    table=pq.read_table(file);identity_check(table,seen,coordinates)
    if is_neighborhood and not np.all(table['radius_m'].to_numpy()==radius):raise ValueError('Radius mismatch')
    bound_pairs+=bounds_checks(table)
    if name=='neighborhood_geometry':geometry_partition_check(table)
    for field in table.schema:
     if field.name in KEYS:continue
     kind=str(field.type)
     column=table[field.name];summary=summaries.setdefault(field.name,dict(present_rows=0,null_rows=0));summary['present_rows']+=len(table);summary['null_rows']+=column.null_count
     if pa.types.is_integer(field.type) or pa.types.is_floating(field.type) or pa.types.is_boolean(field.type):
      values=pc.cast(column,pa.float64()).to_numpy();valid=np.isfinite(values);summary['finite_rows']=summary.get('finite_rows',0)+int(valid.sum());summary['infinite_rows']=summary.get('infinite_rows',0)+int(np.isinf(values).sum())
      if valid.any():
       minimum=float(values[valid].min());maximum=float(values[valid].max());summary['finite_min']=min(summary.get('finite_min',minimum),minimum);summary['finite_max']=max(summary.get('finite_max',maximum),maximum)
     elif pa.types.is_string(field.type) or pa.types.is_large_string(field.type):summary['empty_string_rows']=summary.get('empty_string_rows',0)+(pc.sum(pc.cast(pc.equal(column,''),pa.int64())).as_py() or 0)
     if field.name in columns and columns[field.name]!=kind:
      previous=columns[field.name];integers={'int8','int16','int32','int64','uint8','uint16','uint32'};floats={'float','double'}
      if previous in integers and kind in integers:kind='int64'
      elif previous in integers|floats and kind in integers|floats:kind='double'
      else:raise ValueError('Inconsistent column type: '+field.name)
     columns[field.name]=kind
    receipts.append(dict(path=str(file),bytes=file.stat().st_size,sha256=file_digest))
   if not seen.all():raise ValueError('Source omits canonical candidates: '+name)
   key=name+(f'/r{radius:g}' if is_neighborhood else '')
   for col,kind in columns.items():
    zero_class=(name=='neighborhood_geometry' and col.startswith(('road__','rail__'))) or (name=='neighborhood_cultural' and col.startswith('stl__class_'))
    record=dict(source=name,type=kind,neighborhood=is_neighborhood,missing_field_value='zero mapped measure within completed tile for this source class' if zero_class else 'missing; do not impute')
    if col in registry and registry[col]!=record:
     old=registry[col]
     if {k:v for k,v in old.items() if k!='type'}!={k:v for k,v in record.items() if k!='type'}:raise ValueError('Conflicting field ownership: '+col)
     if old['type'] in ['int32','int64'] and kind in ['int32','int64']:record['type']='int64'
     elif old['type'] in ['float','double'] and kind in ['float','double']:record['type']='double'
     else:raise ValueError('Incompatible radius field types: '+col)
    registry[col]=record
   for col,summary in summaries.items():
    absent=n-summary['present_rows'];summary['absent_field_rows']=absent;summary['absent_field_meaning']=registry[col]['missing_field_value']
   report=dict(source=key,rows=int(seen.sum()),files=len(files),columns=len(columns),enclosure_column_pairs_checked=bound_pairs,source_receipt_sha256=digest(directory/'DONE.json'));reports.append(report);dump(out/(key.replace('/','__')+'.json'),dict(**report,outputs=receipts,field_summaries=summaries));print(json.dumps(report),flush=True)
   if not is_neighborhood:done_common.add(name)
 for group in ['zh_survey_context_v2']:
  if not (root/group/'DONE.json').exists():raise ValueError('Incomplete context table '+group)
 dump(out/'FIELDS.json',registry);dump(out/'DONE.json',dict(rows=n,radii=radii,fields=len(registry),sources=reports,all_candidates_preserved=True,all_sources_identity_checked=True,seconds=time.time()-start,implementation_sha256=digest(__file__),field_registry_sha256=digest(out/'FIELDS.json'),real_model_values_present=False,scientific_choices_pending=['primary neighborhood radius','reference weights','explanatory terms/scenarios','D-efficiency requirement','field-access/recording eligibility','qualified model release and profiles'],excluded_legacy_fields=['municipal urban-green percentage from wrong mask','unfiltered legacy LABES31a freely-walkable-water distance']))


def project(root,radius,columns,out):
 """Materialize explicit numeric fields over ALL candidates, preserving missingness."""
 verification=root/'verified_bundle';registry=json.loads((verification/'FIELDS.json').read_text());ready=json.loads((verification/'DONE.json').read_text())
 if radius not in ready['radii']:raise ValueError('Unprepared radius')
 if len(columns)!=len(set(columns)):raise ValueError('Duplicate requested columns')
 if any(c not in registry for c in columns):raise ValueError('Unknown field')
 if len(columns)>64:raise ValueError('Request at most64columns per projection; bundle itself retains every field')
 if any(registry[c]['type'] not in ['double','float','int64','int32','int16','int8','uint64','uint32','uint16','uint8','bool'] for c in columns):raise ValueError('Numeric projection only; categorical coding requires an explicit declared design contrast')
 out.mkdir(parents=True,exist_ok=True);guard(out);contract=dict(bundle_receipt_sha256=digest(verification/'DONE.json'),radius=radius,columns=columns,implementation_sha256=digest(__file__))
 if (out/'INPUTS.json').exists() and json.loads((out/'INPUTS.json').read_text())!=contract:raise ValueError('Changed-input resume refused')
 dump(out/'INPUTS.json',contract)
 if (out/'DONE.json').exists():return
 n=ready['rows'];scratch=out/'numeric_projection.tmp.npy';matrix=np.lib.format.open_memmap(scratch,mode='w+',dtype=np.float64,shape=(len(columns),n));matrix[:]=np.nan
 coordinates=np.empty((n,2));canonical_receipt=json.loads((verification/'captures.json').read_text());canonical_hashes={r['path']:r['sha256'] for r in canonical_receipt['outputs']};seen_coordinates=np.zeros(n,bool)
 for file in sorted((root/'captures').glob('part*.parquet')):
  if digest(file)!=canonical_hashes.get(str(file)):raise ValueError('Canonical coordinates changed after verification')
  t=pq.read_table(file,columns=['capture_id','capture_e','capture_n']);ids=t['capture_id'].to_numpy();coordinates[ids]=np.column_stack([t[c].to_numpy() for c in ['capture_e','capture_n']]);seen_coordinates[ids]=True
 if not seen_coordinates.all():raise ValueError('Canonical projection omits candidates')
 index={c:i for i,c in enumerate(columns)}
 for name,directory,files,near in source_sets(root,radius):
  desired=[c for c in columns if registry[c]['source']==name]
  if not desired:continue
  report_key=name+(f'/r{radius:g}' if near else '');source_receipt=json.loads((verification/(report_key.replace('/','__')+'.json')).read_text());expected_hashes={r['path']:r['sha256'] for r in source_receipt['outputs']}
  for c in desired:
   if registry[c]['missing_field_value'].startswith('zero'):matrix[index[c]]=0
  seen=np.zeros(n,bool)
  for file in files:
   if digest(file)!=expected_hashes.get(str(file)):raise ValueError('Source changed after verification: '+str(file))
   names=pq.read_schema(file).names;present=[c for c in desired if c in names];table=pq.read_table(file,columns=['capture_id']+present);ids=table['capture_id'].to_numpy()
   if seen[ids].any():raise ValueError('Duplicate source identities after verification')
   seen[ids]=True
   for c in present:matrix[index[c],ids]=table[c].to_numpy().astype(float)
  if not seen.all():raise ValueError('Missing source identities after verification')
 matrix.flush();parts=[]
 for start in range(0,n,50000):
  target=out/f'part-{start//50000:06d}.parquet';table=pa.table(dict(capture_id=np.arange(start,min(start+50000,n)),capture_e=coordinates[start:start+50000,0],capture_n=coordinates[start:start+50000,1],radius_m=np.full(min(50000,n-start),radius),**{c:matrix[j,start:start+50000] for j,c in enumerate(columns)}));temp=target.with_suffix('.tmp');pq.write_table(table,temp,compression='zstd');temp.replace(target);parts.append(dict(path=str(target),rows=len(table),sha256=digest(target)))
 del matrix;scratch.unlink();dump(out/'DONE.json',dict(rows=n,columns=columns,radius=radius,outputs=parts,all_candidates_preserved=True,inputs_sha256=digest(out/'INPUTS.json')))


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=DEFAULT_OUT);sub=ap.add_subparsers(dest='action',required=True);v=sub.add_parser('verify');v.add_argument('--radii',type=float,nargs='+',required=True);p=sub.add_parser('project');p.add_argument('--radius',type=float,required=True);p.add_argument('--columns-json',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=ap.parse_args()
 if args.action=='verify':validate(args.root,args.radii,args.root/'verified_bundle')
 else:project(args.root,args.radius,json.loads(args.columns_json.read_text()),args.out)
if __name__=='__main__':main()
