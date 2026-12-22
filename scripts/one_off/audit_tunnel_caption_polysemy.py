#!/usr/bin/env python3
"""Post-hoc measured-term inventory for ambiguous tunnel captions."""
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
EXT = GP / 'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/external_motif_transfer'
CAP = GP / 'outputs_v2_vitl_iso/caption_payload_correction_20260924'
PHOTO = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/residual_tunnel_atom_audit/photographs'
SPEC = ROOT / 'v2/tunnel_caption_polysemy_review_20260924.md'
OUT = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/tunnel_caption_polysemy'
PHRASES = ['natural tunnel effect', 'green tunnel', 'tree-lined tunnel',
           'tunnel-like effect', 'tunnel entrance', 'tunnel interior',
           'tunnel wall', 'road tunnel', 'highway tunnel', 'concrete tunnel',
           'underground tunnel', 'lit tunnel', 'tunnel exit',
           'agricultural tunnel']
PAT = {'broad_tunnel': re.compile(r'(?<![a-z])tunnels?(?![a-z])', re.I)}
PAT.update({s: re.compile(r'(?<![a-z])' + re.escape(s) + r'(?![a-z])', re.I) for s in PHRASES})


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    assert PAT['broad_tunnel'].search('green tunnels') and not PAT['broad_tunnel'].search('tunneling')
    er = json.loads((EXT / 'complete.json').read_text())
    cr = json.loads((CAP / 'complete.json').read_text())
    pr = json.loads((PHOTO / 'complete.json').read_text())
    panel_path = EXT / 'panel_scores.parquet'
    cap_path = CAP / 'caption_terms_cache.parquet'
    assert er['complete'] and pr['complete'] and sha(panel_path) == er['products']['panel_scores.parquet']
    assert sha(cap_path) == cr['product_sha256']
    panel = pd.read_parquet(panel_path, columns=['image_uid', 'source'])
    captions = pd.read_parquet(cap_path, columns=['image_uid', 'model', 'terms'])
    assert len(panel) == 20146 and panel.image_uid.is_unique and not captions.duplicated(['image_uid','model']).any()
    joined = captions.merge(panel, on='image_uid', how='inner', validate='many_to_one')
    rows = []
    overlap_rows = []
    for (model, source), group in joined.groupby(['model', 'source']):
        term_lists = [list(map(str, ts)) for ts in group.terms]
        nonempty = [bool(ts) for ts in term_lists]
        hits = {name: [any(pat.search(t) for t in ts) for ts in term_lists]
                for name, pat in PAT.items()}
        for name, pat in PAT.items():
            rows.append(dict(model=model, source=source, phrase=name,
                             captioned=int(sum(nonempty)), images=int(sum(hits[name])),
                             broad_tunnel_images=int(sum(hits['broad_tunnel']))))
        for i, first in enumerate(PHRASES):
            for second in PHRASES[i+1:]:
                overlap_rows.append(dict(model=model, source=source, first=first,
                                         second=second,
                                         images=int(sum(a and b for a,b in zip(hits[first],hits[second])))))
    out = pd.DataFrame(rows).sort_values(['model', 'source', 'phrase']).reset_index(drop=True)
    overlaps = pd.DataFrame(overlap_rows).sort_values(['model','source','first','second']).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / 'phrase_counts.parquet', index=False)
    overlaps.to_parquet(OUT / 'phrase_overlaps.parquet', index=False)
    receipt = dict(complete=True, panel_rows=len(panel), caption_records=len(joined),
                   phrases=list(PAT), photo_receipt_sha256=sha(PHOTO / 'complete.json'),
                   products={n:sha(OUT / n) for n in ['phrase_counts.parquet','phrase_overlaps.parquet']},
                   inputs={str(p):sha(p) for p in [EXT / 'complete.json', panel_path,
                           CAP / 'complete.json', cap_path, PHOTO / 'complete.json',
                           SPEC, Path(__file__)]},
                   scope='Post-hoc lexical composition; phrases overlap; not photo truth or a new mask.')
    (OUT / 'complete.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(out[(out.source == 'google') & out.phrase.isin(['broad_tunnel','natural tunnel effect','tunnel-like effect','tunnel entrance','tunnel interior'])][['model','phrase','images']].to_string(index=False))


if __name__ == '__main__':
    main()
