"""Render the bounded pilot receipts, including limits and measured costs."""
from pilot import OUT,BASE
import json,html
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run():
 d=json.loads((OUT/'summary.json').read_text());f=pd.read_parquet(OUT/'frames.parquet');fig,ax=plt.subplots(figsize=(8,5))
 for s,g in f.groupby('split'):ax.scatter(g.lv95_easting,g.lv95_northing,s=15,label=f'{s} ({len(g)})',alpha=.7)
 ax.set_aspect('equal');ax.set_xlabel('LV95 easting (m)');ax.set_ylabel('LV95 northing (m)');ax.legend();ax.set_title('Pilot camera locations and frozen partitions');fig.tight_layout();fig.savefig(OUT/'partitions.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(2,2,figsize=(12,8));body=[]
 for ax,(rep,r) in zip(axes.ravel(),d['results'].items()):
  directory=OUT/rep;recs=[]
  for p in directory.glob('*_r*_l*.json'):recs.append(json.loads(p.read_text()))
  df=pd.DataFrame(recs)
  for (model,lam),g in df.groupby(['model','lambda']):
   g=g.sort_values('rank');ax.plot(g['rank'],g.validation_error,marker='o',label=f'{model}, ridge {lam}')
  ax.set_title(rep);ax.set_xlabel('Computational rank rung');ax.set_ylabel('Validation image-mean squared error');ax.legend(fontsize=6)
  rows=''.join(f'<tr><td>{html.escape(m)}</td><td>{v:.5f}</td></tr>' for m,v in r['mean_test_errors'].items())
  choices=''.join(f'<tr><td>{m}</td><td>{v["rank"]}</td><td>{v["lambda"]}</td><td>{v["loading_parameters"]:,}</td><td>{v["iterations"]}</td><td>{v["converged"]}</td></tr>' for m,v in r['selected'].items())
  low,high=r['gain_95pct_block_bootstrap'];gain=r['configuration_gain_over_content_position']
  body.append(f'<h2>{html.escape(rep)}</h2><p>Configuration gain over content with the same position mean: <b>{gain:.5f}</b>; paired spatial-block bootstrap 95% interval [{low:.5f}, {high:.5f}]. Positive means lower test error. {r["test_images"]} test images in {r["test_blocks"]} blocks.</p><table><tr><th>Control/model</th><th>Test error</th></tr>{rows}</table><table><tr><th>Model</th><th>Rank</th><th>Ridge</th><th>Loading parameters</th><th>Iterations</th><th>Converged</th></tr>{choices}</table>')
 fig.tight_layout();fig.savefig(OUT/'capacity.png',dpi=160);plt.close(fig)
 conf=OUT/'confidence/summary.json';extra='<p>Confidence follow-up is pending.</p>'
 if conf.exists():
  c=json.loads(conf.read_text());extra='<h2>Frozen-choice replication</h2><table><tr><th>Repeat</th><th>Gain</th><th>95% block interval</th></tr>'
  for name,r in c['replication'].items():extra+=f'<tr><td>{name}</td><td>{r["gain"]:.5f}</td><td>{r["ci95"][0]:.5f} to {r["ci95"][1]:.5f}</td></tr>'
  extra+='</table><h2>Observed-support sensitivity</h2><table><tr><th>Fraction of context retained</th><th>Model</th><th>Test error</th></tr>'
  for r in c['support']:extra+=f'<tr><td>{r["fraction_of_context"]:.0%}</td><td>{r["model"]}</td><td>{r["image_mean_error"]:.5f}</td></tr>'
  extra+='</table><h2>Stronger content-only controls</h2><table><tr><th>Representation</th><th>Content rank selected</th><th>Configuration gain</th><th>95% interval</th></tr>'
  for name,r in c.get('expanded_content_control',{}).items():extra+=f'<tr><td>{name}</td><td>{r["selected_content_rank"]}</td><td>{r["configuration_gain_over_expanded_content"]:.5f}</td><td>{r["ci95"][0]:.5f} to {r["ci95"][1]:.5f}</td></tr>'
  extra+='</table><p>The extra content-only rungs use the previously selected ridge. This is a stronger baseline sensitivity, not an exhaustive capacity optimization.</p><h2>Score-family replication</h2><table><tr><th>Repeat</th><th>Held-out R² after training-only linear alignment</th></tr>'
  for name,r in c.get('score_family_stability',{}).items():extra+=f'<tr><td>{name}</td><td>{r["test_score_family_r2_after_training_alignment"]:.3f}</td></tr>'
  extra+='</table><p>These are latent-family comparisons. Individual axis names and identifiability remain untested.</p>'
 text='''<!doctype html><meta charset="utf-8"><title>Content and configuration pilot</title><style>body{font:17px system-ui;line-height:1.6;max-width:1100px;margin:40px auto;padding:20px;background:#faf9f5;color:#20231f}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{padding:8px;border-bottom:1px solid #ccc;text-align:left}img{max-width:100%}.notice{padding:20px;background:#eee9d9}</style><a href="../index.html">Model design</a><h1>Content and configuration: direct token-field pilot</h1><p>Full 32,768 atom coordinates, all retained original 8×8 positions, no PCA bottleneck, no geographic inputs and no CLS.</p><div class="notice"><b>This is a bounded predictive pilot.</b> It evaluates conditional reconstruction of withheld stored token outputs, not unseen pixels, semantic names or national landscape dimensions. Rank rungs are numerical budgets. A boundary selection or nonconvergence requires follow-up, not promotion to a final instrument.</div><h2>What is being compared</h2><p>Content models use the same atom loading at every position. The configuration model learns a loading at each of the 64 positions, with common scene coefficients. It can represent recurring arrangements, but has more parameters. Validation selects each model's rank and ridge independently. Test results are read only after selections are saved.</p><p>Images each receive one unit of fitting/evaluation weight. The panel was sampled equally across eight sources; results are not national prevalence estimates. The different representation errors use different target spaces and must not be ranked against one another as if they measured the same loss.</p><img src="partitions.png"><h2>Validation capacity and cost</h2><img src="capacity.png">'''+''.join(body)+extra+'''<h2>What remains unproven</h2><p>Dictionary fitting already used this corpus, and the historical validation blocks informed stopping. The pilot withholds places only from these new models. UID parent grouping and a 1km buffer reduce dependence but do not establish complete duplicate/sequence independence. Random support thinning does not reproduce every real mask footprint. Neither reconstruction nor shuffle sensitivity establishes landscape meaning. Geography, CLS, native unaligned patches and prospective field recapture remain separate stages.</p><p><a href="summary.json">Full results</a> · <a href="configuration.json">Frozen configuration</a> · <a href="frames.parquet">Selected images and splits</a></p>'''
 if conf.exists():
  verdict='<div class="notice"><b>Decision: retain the atom substrate, but do not promote this configuration model.</b><p>At the original matched rank, configuration improves held-out prediction and replicates across dictionary seeds. A stronger content-only model selected at rank 64 nevertheless beats the rank-16 configuration model in atom and aligned-feature space, with paired block intervals excluding zero. The 64-factor atom content model uses 2,097,152 loading parameters versus 33,554,432 for configuration at rank 16. Neither count is a scientific dimension estimate.</p><p>The next model should give content and configuration separate capacity and test the incremental arrangement contribution on top of an adequate content baseline. Preserve every retained token and original position. This result does not support replacing the token-field instrument with pooled summaries. Individual names, native-feature equivalence, whole-corpus transfer and calibrated uncertainty remain unproven.</p></div>'
  text=text.replace('<h2>What is being compared</h2>',verdict+'<h2>What is being compared</h2>')
 decision='<div class="notice"><b>The scientific design is complete; this pilot supplies an initialization and predictive baseline.</b><p>All retained atom tokens and original positions remain authoritative. Add configuration with separate capacity, then geographic recurrence, conditional whole-image information, and measured naming. The 64-factor checkpoint is a starting capacity, not a final landscape dimension count. The finished specification defines the new model and implementation rules. The joint production model has not yet been built or fitted.</p><p><a href="../index.html">Read the finished scientific specification</a> · <a href="../continuation/working_baseline.json">Frozen working baseline</a></p></div>'
 text=text.replace('<h2>What is being compared</h2>',decision+'<h2>What is being compared</h2>')
 (OUT/'index.html').write_text(text)
 print(OUT/'index.html')
if __name__=='__main__':run()
