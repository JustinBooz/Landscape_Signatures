#!/usr/bin/env python3
"""Read-only source audit for the human-study environmental metadata inventory.

Writes small audit receipts only. No candidate selection, joins, model changes,
downloads, GPU work, or dense observation-by-observation matrices.
"""
from pathlib import Path
from collections import Counter
import argparse, csv, io, json, os, re, sqlite3, struct, time, zipfile
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/human_study_20261001/environmental_metadata_inventory_20261007'
PROXY = Path('/media/jubooz/DISK_2/proxy_data')

def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / (name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str, allow_nan=False)+'\n')
    tmp.replace(OUT / name)

def identity(path):
    path = Path(path)
    result = dict(path=str(path), exists=path.exists())
    if path.exists():
        s = path.stat(); result.update(bytes=s.st_size, mtime_ns=s.st_mtime_ns)
    return result

def text_header(data):
    try: text = data.decode('utf-8-sig')
    except UnicodeDecodeError: text = data.decode('cp1252', errors='replace')
    lines = text.splitlines()
    if not lines: return dict(error='empty')
    first = lines[0]
    sep = max([';', '\t', ','], key=first.count)
    fields = next(csv.reader([first], delimiter=sep))
    return dict(separator=sep, fields=fields, header_complete=len(data)<262144 or '\n' in text,
                first_record=next(csv.reader([lines[1]], delimiter=sep)) if len(lines)>1 and len(fields)<150 else None)

def dbf_header(data):
    hlen = int.from_bytes(data[8:10], 'little'); fields=[]
    for k in range(32, min(hlen-1, len(data)), 32):
        if data[k:k+1] == b'\r': break
        fields.append(dict(name=data[k:k+11].split(b'\0')[0].decode(errors='replace'),
                           type=chr(data[k+11]), length=data[k+16], decimals=data[k+17]))
    return dict(rows=int.from_bytes(data[4:8], 'little'), fields=fields)

def inspect_file(path):
    p=Path(path); result=identity(p)
    if not p.is_file(): return result
    with p.open('rb') as f: head=f.read(262144)
    result['magic_hex']=head[:16].hex()
    try:
        if head.startswith(b'PK'):
            with zipfile.ZipFile(p) as z:
                result['format']='zip'; result['members']=[dict(name=a.filename,bytes=a.file_size) for a in z.infolist()]
                schemas=[]
                for n in z.namelist():
                    if n.lower().endswith(('.csv','.dbf')):
                        with z.open(n) as f: b=f.read(262144)
                        schemas.append(dict(member=n, **(dbf_header(b) if n.lower().endswith('.dbf') else text_header(b))))
                    elif n.lower().endswith(('.xtf','.gml')):
                        with z.open(n) as f: b=f.read(262144)
                        tags=sorted(set(re.findall(rb'<([A-Za-z][\w.:-]*)[\s>]',b)))
                        schemas.append(dict(member=n,xml_tags_first_256KiB=[x.decode() for x in tags]))
                result['schemas']=schemas
        elif p.suffix.lower() in ('.csv','.tsv') or head.startswith(b'"RELI";"E_COORD";'):
            result.update(format='delimited',**text_header(head))
            if p.suffix.lower() not in ('.csv','.tsv'):
                result['extension_mismatch']='Delimited text stored with '+p.suffix+' extension'
        elif head.lstrip().lower().startswith((b'<!doctype html', b'<html')):
            result.update(format='html_instead_of_dataset',preview=head[:250].decode(errors='replace'))
        elif head.startswith(b'SQLite format 3'):
            result['format']='sqlite'
            c=sqlite3.connect('file:'+str(p)+'?mode=ro',uri=True)
            tabs=[x[0] for x in c.execute("select name from sqlite_master where type='table'")]
            result['tables']=tabs
            if 'gpkg_contents' in tabs:
                result['layers']=[dict(name=t,fields=[x[1] for x in c.execute('pragma table_info("'+t.replace('"','""')+'")')]) for t, in c.execute('select table_name from gpkg_contents')]
            c.close()
        elif head.startswith(b'%PDF'): result['format']='pdf'
        elif p.suffix.lower()=='.geojson':
            result['format']='geojson'
            match=re.search(rb'"properties"\s*:\s*',head)
            if match:
                value,_=json.JSONDecoder().raw_decode(head[match.end():].decode('utf-8',errors='replace'))
                result['fields_first_feature']=list(value)
            else: result['schema_note']='First properties object not found in bounded header'
        elif p.suffix.lower()=='.json':
            result['format']='json'
            if p.stat().st_size<2000000:
                a=json.loads(p.read_text());result['top_keys']=list(a)[:40] if isinstance(a,dict) else None
            if b'"bindings"' in head:result['format']='sparql_json'
        elif p.suffix.lower()=='.pbf': result['format']='osm_pbf_not_decoded'
        elif p.suffix.lower()=='.px': result['format']='px_statistical_cube';result['header_excerpt']=head[:2000].decode(errors='replace')
        elif p.suffix.lower() in ('.tif','.tiff'): result['format']='tiff_header_only'
        else:result['format']='unclassified';result['header_excerpt']=head[:100].decode(errors='replace')
    except Exception as e: result['inspection_error']=f'{type(e).__name__}: {e}'
    return result

def holdings():
    ledger=json.loads((PROXY/'_acquisition_ledger.json').read_text())
    manifest=yaml.safe_load((ROOT/'config/proxy_acquisition_manifest.yaml').read_text())
    entries=[]
    for d in manifest['datasets']:
        old=ledger['datasets'].get(d['id'],{})
        entries.append(dict(id=d['id'],name=d.get('name'),declared=d,
                            acquisition_status=old.get('status','not_in_ledger'),
                            acquired_at=old.get('finished_at'),
                            files=[dict(inspect_file(f['path']), expected_bytes=f.get('bytes'),
                                        source_url=f.get('url'), acquired_at=f.get('retrieved_at')) for f in old.get('files',[])]))
    save('proxy_holdings.json',entries)
    local=[]
    for directory,dirs,files in os.walk(ROOT/'geodata'):
        for d in list(dirs):
            if d.lower().endswith('.gdb'):
                local.append(dict(path=str(Path(directory)/d),format='file_geodatabase',schema='not_read'))
                dirs.remove(d)
        for f in files:
            p=Path(directory)/f
            if p.suffix.lower() in ('.gpkg','.shp','.tif','.tiff','.csv','.zip','.json','.geojson','.xlsx','.pdf','.prj'):
                local.append(dict(identity(p),format=p.suffix.lower()[1:]))
    save('local_assets.json',local)
    save('tlm_layers.json',inspect_file(ROOT/'geodata/SWISSTLM3D_2026_LV95_LN02.gpkg'))
    print('holdings',len(entries),'local_assets',len(local),flush=True)

def sidecar(name, path):
    out=OUT/(name+'_completeness.json');ident=identity(path)
    if out.exists():
        old=json.loads(out.read_text())
        if old.get('input')==ident:
            print(name,'cached',flush=True);return old
    pf=pq.ParquetFile(path);fields={};n=0;badindex=0;t=time.time()
    for field in pf.schema_arrow:
        if field.name in ('global_index','image_uid'):continue
        fields[field.name]=dict(type=str(field.type),valid=0,missing=0,zero=0,min=None,max=None,
                                distinct_values_capped=[],distinct_over_100=False)
    sets={k:set() for k in fields}
    for b in pf.iter_batches(batch_size=131072):
        ix=b.column(b.schema.get_field_index('global_index')).to_numpy()
        badindex+=int(np.count_nonzero(ix!=np.arange(n,n+len(b))));n+=len(b)
        for k,d in fields.items():
            a=b.column(b.schema.get_field_index(k))
            if pa.types.is_integer(a.type) or pa.types.is_floating(a.type) or pa.types.is_boolean(a.type):
                v=a.to_numpy(zero_copy_only=False)
                if v.dtype==object:v=np.asarray([float(x) if x is not None else np.nan for x in v])
                ok=np.isfinite(v);vv=v[ok]
                d['valid']+=int(ok.sum());d['missing']+=int((~ok).sum());d['zero']+=int((vv==0).sum())
                if len(vv):
                    lo=float(vv.min());hi=float(vv.max());d['min']=lo if d['min'] is None else min(lo,d['min']);d['max']=hi if d['max'] is None else max(hi,d['max'])
                    if not d['distinct_over_100']:
                        vals=np.unique(vv);sets[k].update(vals[:101].tolist())
                        if len(vals)>100 or len(sets[k])>100:d['distinct_over_100']=True
            else:
                valid=pc.is_valid(a)
                if pa.types.is_string(a.type) or pa.types.is_large_string(a.type):valid=pc.and_(valid,pc.fill_null(pc.not_equal(a,''),False))
                count=pc.sum(pc.cast(valid,pa.int64())).as_py();d['valid']+=count;d['missing']+=len(a)-count
                if not d['distinct_over_100']:
                    vals=pc.unique(pc.filter(a,valid)).to_pylist();sets[k].update(vals[:101])
                    if len(vals)>100 or len(sets[k])>100:d['distinct_over_100']=True
    for k,d in fields.items():
        d['missing_fraction']=d['missing']/n;d['distinct_values_capped']=sorted(sets[k],key=str)[:100] if not d['distinct_over_100'] else []
        d['constant_when_observed']=d['valid']>0 and not d['distinct_over_100'] and len(sets[k])==1
    result=dict(input=ident,rows=n,index_noncanonical=badindex,fields=fields,seconds=time.time()-t,
                scope='Full image-row completeness, not independent-site coverage. Nonfinite numeric and null/empty text values count missing; semantic codes and imputation are assessed separately.')
    save(name+'_completeness.json',result);print(name,n,'fields',len(fields),'seconds',round(time.time()-t,1),flush=True)
    return result

def schema_inventory():
    paths=[ROOT/'graph_pipeline/outputs_v2_vitl/manifest.parquet',ROOT/'graph_pipeline/outputs_v2_vitl/labes/labes_enriched.parquet',ROOT/'graph_pipeline/outputs_v2_vitl/geodata_enriched.parquet']
    base=ROOT/'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002'
    paths += [base/x for x in ['views.parquet','rows.parquet','captures_partition.parquet','groups_partition.parquet']]
    out=[]
    for p in paths:
        f=pq.ParquetFile(p);out.append(dict(identity(p),rows=f.metadata.num_rows,fields=[dict(name=x.name,type=str(x.type)) for x in f.schema_arrow]))
    save('schemas.json',out)
    spec=yaml.safe_load((ROOT/'config/labes_indicators.yaml').read_text())
    for ind in spec['indicators']:
        src=ind.get('source',{}).get('path')
        if src:ind['local_source_exists']=(ROOT/src).exists()
    save('labes_spec_snapshot.json',spec)

def supplemental_audits():
    """Small official codebooks, actual land-use epochs, and a flagged source field."""
    import pandas as pd
    import openpyxl
    import subprocess
    books={};bookdir=OUT/'codebooks';bookdir.mkdir(exist_ok=True)
    for dataset,filename in [('statpop_hectare','statpop_geodaten_latest.zip'),
                              ('statent_hectare','statent_geodaten_latest.zip'),
                              ('bfs_erreichbarkeit','erreichbarkeit.zip')]:
        path=PROXY/dataset/filename
        with zipfile.ZipFile(path) as z:
            member=next(n for n in z.namelist() if n.endswith('.xlsx'))
            wb=openpyxl.load_workbook(io.BytesIO(z.read(member)),read_only=True,data_only=True)
            books[dataset]=dict(archive=str(path),member=member,
                sheets={s.title:[[str(v) if v is not None else '' for v in row] for row in s.values] for s in wb})
            for name in z.namelist():
                if name.startswith('be-d-') and name.endswith('.pdf'):
                    dest=bookdir/Path(name).name;dest.write_bytes(z.read(name))
                    subprocess.run(['pdftotext','-layout',str(dest),str(dest.with_suffix('.txt'))],check=True)
    save('statistical_codebook_tables.json',books)
    path=ROOT/'geodata/external/arealstatistik/arealstatistik_2056.csv.zip'
    counts=Counter();n=0
    with zipfile.ZipFile(path) as z:
        member=next(x for x in z.namelist() if x.endswith('.csv'))
        with z.open(member) as f: header=text_header(f.read(262144))
        with z.open(member) as f:
            for b in pd.read_csv(f,sep=';',usecols=['FJ'],chunksize=200000):
                counts.update({str(k):int(v) for k,v in b.FJ.value_counts(dropna=False).items()});n+=len(b)
    save('arealstatistik_year_audit.json',dict(input=identity(path),member=member,rows=n,
          fields=header['fields'],FJ_counts=dict(sorted(counts.items()))))
    base=ROOT/'geodata/LABES/labes_2a_nutzungsvielfalt_in_der_lw_flaeche'
    sources=[]
    for path in sorted(base.rglob('*.dbf')):
        data=path.read_bytes();schema=dbf_header(data)
        start=int.from_bytes(data[8:10],'little');width=int.from_bytes(data[10:12],'little')
        rows=[]
        for i in range(schema['rows']):
            record=data[start+i*width:start+(i+1)*width]
            if record[:1]==b'*':continue
            pos=1;row={}
            for field in schema['fields']:
                v=record[pos:pos+field['length']].decode('cp1252',errors='replace').strip();pos+=field['length']
                if field['name'] in ['bfs_nummer','name','FREQUENCY','SUM_KULT_6','SUM_KULT_3','DURCHSCHNI','JAHR']:
                    row[field['name']]=float(v) if field['type'] in 'NF' and v else v
            rows.append(row)
        ranges={}
        for key in ['FREQUENCY','SUM_KULT_6','SUM_KULT_3','DURCHSCHNI']:
            vals=[r[key] for r in rows if isinstance(r.get(key),(float,int))]
            if vals:ranges[key]=dict(min=min(vals),max=max(vals),n=len(vals))
        sources.append(dict(input=identity(path),schema=schema,sample_records=rows[:5],ranges=ranges))
    save('labes2a_source_audit.json',dict(sources=sources,issue='The joined field is DURCHSCHNI; diversity interpretation is unresolved. No source or joined data changed.'))
    protocol=next(base.glob('*.pdf'))
    subprocess.run(['pdftotext','-layout',str(protocol),str(bookdir/'labes_2a.txt')],check=True)
    years=[]
    for path in [PROXY/'bfs_erreichbarkeit/erreichbarkeit_2056.csv',
                 PROXY/'bfs_erreichbarkeit_2018/bfs_erreichbarkeit_2018.zip']:
        counts=Counter()
        with path.open('rb') as f: # the second file is CSV despite its suffix
            for b in pd.read_csv(f,sep=';',usecols=['YEAR'],chunksize=200000):
                counts.update({str(k):int(v) for k,v in b.YEAR.value_counts(dropna=False).items()})
        years.append(dict(input=identity(path),YEAR_counts=dict(sorted(counts.items()))))
    save('accessibility_year_audit.json',years)
    import rasterio
    raster_rows=[]
    for path in sorted((ROOT/'geodata/external').rglob('*.tif')):
        d=identity(path)
        try:
            with rasterio.open(path) as src:
                d.update(crs=str(src.crs),resolution=list(src.res),bounds=list(src.bounds),
                         width=src.width,height=src.height,nodata=str(src.nodata),dtype=src.dtypes[0])
        except Exception as e:d['error']=str(e)
        raster_rows.append(d)
    save('raster_metadata.json',raster_rows)
    print('supplemental codebooks, land-use epochs and LABES 2a field checks complete',flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['all','sources','sidecars'],default='all');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.stage in ('all','sources'):holdings();schema_inventory();supplemental_audits()
    if args.stage in ('all','sidecars'):
        sidecar('geodata',ROOT/'graph_pipeline/outputs_v2_vitl/geodata_enriched.parquet')
        sidecar('labes',ROOT/'graph_pipeline/outputs_v2_vitl/labes/labes_enriched.parquet')

if __name__=='__main__':main()
