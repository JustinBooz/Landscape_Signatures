"""The registered engineering panel (design_receipt.json, panel rule), drawn from eligible reference rows only BEFORE any retrieval outcome:
seed 20261022; 3 rows per provider (15); the highest image-level cosine to the measured terms water / tree / building / street among a seeded
5,000-row sample (4); 2 captures with >= 4 rows, two rows each (4); 2 rows of undated campaigns (2); the reference rows nearest to 2 seeded
200 m export nodes flagged single_campaign_isolated or withheld (2); the 2 rows with the fewest retained cells in a seeded 5,000-row sample
(2) = 29 rows. Writes <workflow>/panel.json (rows, strata, rule, digest)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_visual_graph import index as IX
from biel_visual_graph.common import WF, EXPORT, save_json, now, digest

SEED = 20261022


def main():
    I = IX.Index(verify=False); R = I.refs; g = np.random.default_rng(SEED); rows = []
    def add(i, stratum):
        if int(i) not in [r['position'] for r in rows]: rows.append(dict(position=int(i), reference_id=R.observation_id.values[i], row=int(R.row.values[i]), provider=R.provider.values[i], capture=int(R.capture.values[i]), stratum=stratum))
    for p in sorted(R.provider.unique()):
        for i in g.choice(np.flatnonzero(R.provider.values == p), 3, replace=False): add(i, f'provider:{p}')
    voc = pd.read_parquet('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_terms/vocabulary.parquet', columns=['term']).term.tolist()
    Tm = np.load('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_terms/text_patch_matrix.npy').astype(np.float32); smp = np.sort(g.choice(I.n, 5000, replace=False))
    for term in ('water', 'tree', 'building', 'street'):
        v = Tm[voc.index(term)]; v = v / np.linalg.norm(v); s = I.content[smp] @ v; add(smp[int(np.argmax(s))], f'term:{term}')
    vc = R.capture.value_counts(); big = np.sort(vc[vc >= 4].index.values)
    for c in g.choice(big, 2, replace=False):
        for i in np.flatnonzero(R.capture.values == c)[:2]: add(i, f'repeated_capture:{int(c)}')
    und = np.flatnonzero(~R.campaign_date_known.values)
    for i in g.choice(und, 2, replace=False): add(i, 'undated_campaign')
    nd = np.load(EXPORT / 'nodes_r200.npz', allow_pickle=True); fl = nd['flag_names'][nd['flag']]; cand = np.flatnonzero((fl == 'single_campaign_isolated') | nd['withheld'])
    for j in g.choice(cand, 2, replace=False):
        c = nd['centres'][j]; d = np.hypot(R.camera_e.values - c[0], R.camera_n.values - c[1]); add(int(np.argmin(d)), f'weak_support_node:{int(j)}:{fl[j]}{":withheld" if nd["withheld"][j] else ""}')
    smp2 = np.sort(g.choice(I.n, 5000, replace=False)); low = smp2[np.argsort(I.retained[smp2], kind='stable')[:2]]
    for i in low: add(i, f'sparse_support:{int(I.retained[i])}_cells')
    out = dict(rule=__doc__.split('\n\n')[0], seed=SEED, rows=rows, n=len(rows), index_manifest_sha256=I.identity['manifest_sha256'], written=now()); out['digest'] = digest(rows)
    save_json(WF / 'panel.json', out); print(len(rows), 'panel rows'); [print(r['stratum'], r['reference_id'][:12], r['provider']) for r in rows]


if __name__ == '__main__': main()
