"""Year/support/category distributions from the held Zürich survey; never numeric code means."""
from pathlib import Path
import json,math,time
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from assemble_study_population_20261007 import DEFAULT_OUT,dump,digest,binding
SOURCE=Path('/media/jubooz/DISK_2/proxy_data/zh_bevoelkerungsbefragung')

def categories(values,weights):
 values=np.asarray(values,object);weights=np.asarray(weights,float);valid=np.array([x is not None and not pd.isna(x) for x in values])&np.isfinite(weights)&(weights>0);x=values[valid];w=weights[valid];sw=w.sum();sw2=np.square(w).sum();rows=[]
 if not len(x):return rows
 for code in sorted(set(x)):
  y=x==code;count=int(y.sum());share=float(w[y].sum()/sw);variance=float(np.sum(w*w*(y-share)**2)/(sw*sw));rows.append(dict(response_code=str(code),n_response=count,n_nonmissing=len(x),n_missing_or_invalid_weight=len(values)-len(x),population_weight_sum=float(sw),response_population_weight_sum=float(w[y].sum()),weighted_response_share=share,unweighted_response_share=count/len(x),kish_effective_n=float(sw*sw/sw2),conditional_fixed_weight_standard_error=math.sqrt(variance)))
 return rows

def response_identity(raw,lookup):
 raw=str(raw)
 exact=[str(code) for code,label in lookup.items() if label==raw]
 if exact:return dict(response_value=raw,response_label=raw,response_code=exact[0] if len(exact)==1 else None,codebook_codes=json.dumps(sorted(exact)),codebook_match='native_label_exact')
 stripped=[str(code) for code,label in lookup.items() if isinstance(label,str) and label.strip()==raw.strip()]
 if stripped:return dict(response_value=raw,response_label=raw,response_code=stripped[0] if len(stripped)==1 else None,codebook_codes=json.dumps(sorted(stripped)),codebook_match='native_label_whitespace_only')
 if raw in lookup:return dict(response_value=raw,response_label=lookup[raw],response_code=raw,codebook_codes=json.dumps([raw]),codebook_match='native_code_exact')
 return dict(response_value=raw,response_label=raw,response_code=None,codebook_codes='[]',codebook_match='unmapped_native_value')

def main():
 out=DEFAULT_OUT/'zh_survey_context_v2';out.mkdir(parents=True,exist_ok=True);paths=[SOURCE/'BEV473OD4732.csv',SOURCE/'Codeliste_BVB_OGD.csv'];contract=dict(sources=binding(paths),implementation_sha256=digest(__file__),weight='pgewicht',primary_documentation='https://data.stadt-zuerich.ch/dataset/prd_stez_bevoelkerungsbefragungen_seit2019_od4732',scope='Contextual resident reports, not proposed-study outcomes; category distributions include labelled nonresponse codes; no ordinal/nominal-code averages')
 if (out/'INPUTS.json').exists() and json.loads((out/'INPUTS.json').read_text())!=contract:raise ValueError('Changed input')
 dump(out/'INPUTS.json',contract)
 if (out/'DONE.json').exists():return
 start=time.time();d=pd.read_csv(paths[0],encoding='utf-8-sig',dtype=str);book=pd.read_csv(paths[1],encoding='cp1252',dtype=str);d['pgewicht']=pd.to_numeric(d['pgewicht'],errors='raise');questions=[c for c in d if c.startswith(('A','B')) and c not in ['A1BVSKreis01','A1BVSQuar03','A1BVSSex01','A1BVSAlterV03']];labels={};definitions={}
 for variable,g in book.groupby('Variable'):
  labels[variable]={r.Code:r.Beschreibung for r in g.itertuples()};definitions[variable]=dict(title=g.Titel.dropna().unique().tolist(),question=g.Frage.dropna().unique().tolist())
 rows=[];missing=[]
 for year,frame in d.groupby('Jahr'):
  groups=[('city','261',frame)]
  for label,column in [('district','A1BVSKreis01'),('quarter','A1BVSQuar03')]:groups.extend((label,str(code),g) for code,g in frame.groupby(column,dropna=True))
  for kind,key,g in groups:
   for variable in questions:
    result=categories(g[variable].to_numpy(),g.pgewicht.to_numpy())
    if not result:missing.append(dict(year=str(year),support_kind=kind,support_id=key,variable=variable,status='no_nonmissing_responses'));continue
    for r in result:
     raw=r.pop('response_code');identity=response_identity(raw,labels.get(variable,{}))
     rows.append(dict(year=int(year),support_kind=kind,support_id=key,variable=variable,question_title=' | '.join(definitions.get(variable,{}).get('title',[])),weighting_basis='pgewicht; within year/support',uncertainty_scope='Independent-respondent fixed-weight plug-in standard error; not a full stratified/calibrated survey interval',**identity,**r))
 table=pa.Table.from_pylist(rows);pq.write_table(table,out/'response_distributions.parquet',compression='zstd');pq.write_table(pa.Table.from_pylist(missing),out/'unavailable_items.parquet',compression='zstd');pq.write_table(pa.Table.from_pandas(book,preserve_index=False),out/'codebook.parquet',compression='zstd')
 check=table.to_pandas();sums=check.groupby(['year','support_kind','support_id','variable']).weighted_response_share.sum()
 if not np.allclose(sums,1,atol=1e-12) or (check.kish_effective_n>check.n_nonmissing+1e-8).any():raise ValueError('Survey aggregation invariant failed')
 dump(out/'DONE.json',dict(source_respondent_rows=len(d),years=sorted(int(x) for x in d.Jahr.unique()),questions=len(questions),response_distribution_rows=len(rows),unavailable_item_supports=len(missing),unmapped_native_value_rows=int(check.codebook_match.eq('unmapped_native_value').sum()),ambiguous_code_rows=int((check.response_code.isna() & ~check.codebook_match.eq('unmapped_native_value')).sum()),source_value_semantics='Native labelled responses retained verbatim; reverse code lookup only when uniquely matched. Source nonresponse categories retained; all-nonresponse cells do not establish that a question was asked that year.',automatic_capture_join_scope='2025 city only, municipality_bfs_2025==261 with unique polygon match. District/quarter/historical joins require matching geography.',seconds=time.time()-start,inputs_sha256=digest(out/'INPUTS.json')))
if __name__=='__main__':main()
