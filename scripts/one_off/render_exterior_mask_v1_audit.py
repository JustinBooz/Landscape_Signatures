#!/usr/bin/env python3
"""Read-only illustrated record of prospective mask audit."""
import html,json
import numpy as np
import pandas as pd
import build_exterior_mask_v1 as M
BASE=M.OUT/'validation'
r=json.loads((BASE/'mask_validation.json').read_text())
s=pd.read_parquet(BASE/'selected.parquet').merge(pd.read_parquet(BASE/'cell_labels/photos.parquet')[['global_index','reason','whole_view']],on='global_index',validate='one_to_one')
bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
cards=[]
for row in s.sort_values(['whole_view','source','global_index']).itertuples():
    keep=[bool((int(bits[row.global_index])>>i)&1) for i in range(64)]
    if sum(keep)<8:keep=[False]*64
    masked=''.join(f'<i style="left:{(j%8)*12.5}%;top:{(j//8)*12.5}%"></i>' for j,k in enumerate(keep) if not k)
    img=f'images/{html.escape(row.image_uid)}.jpg'
    cards.append(f'<article><h3>{html.escape(row.source)} · {row.global_index}</h3><div class="pair"><img src="{img}"><div class="masked"><img src="{img}">{masked}</div></div><p>{sum(keep)}/64 retained · {html.escape(row.whole_view)}</p><p>{html.escape(row.reason)}</p></article>')
body='''<!doctype html><html><meta charset="utf-8"><title>Exterior mask v1 — prospective audit</title><style>body{font:16px system-ui;margin:32px;background:#f5f3ed;color:#17251e;max-width:1450px}h1{font-size:30px}header{max-width:950px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));gap:20px}article{background:white;padding:12px;border:1px solid #ccc}h3{font-size:15px}.pair{display:flex}.pair>img,.masked{width:50%}.masked{position:relative}.masked img{width:100%;display:block}.masked i{position:absolute;width:12.5%;height:12.5%;background:#17251e;opacity:.88}p{line-height:1.5}article p{font-size:13px;margin:6px 0}</style><header><h1>Exterior mask v1: provisional operational pass</h1><p>80 new photographs, ten per source. Photograph judgments were frozen before viewing mask results. Exterior retention 91.77%; confound removal 84.52%; retained known-cell confounds 0.88%. Confound-removal 95% interval: 62.26–100%. This panel is not a national prevalence estimate.</p><p>Left: exact reviewed photograph. Right: retained regions; dark squares are excluded from pooling. Roads, buildings, infrastructure and nature remain eligible. The indoor cake display is a documented failure. Only two wholly interior photographs occur in this prospective panel; earlier challenge panels remain separate regression evidence. Region tokens can retain context from excluded image parts.</p><p><a href="mask_validation.json">Machine-readable audit</a> · <a href="development_regressions/complete.json">Development regressions</a></p></header><main>'''+''.join(cards)+'</main></html>'
(BASE/'index.html').write_text(body)
print(BASE/'index.html')
